"""Tests for the sys.modules sanitation shim.

Uses a stand-in proxy rather than importing SpeechBrain, so this runs
without the `langid`/`diarize` extras and doesn't depend on which optional
integrations happen to be installed on the machine.
"""

from __future__ import annotations

import socket
import sys
import types

import pytest

from src.compat import (
    evict_unloadable_module_proxies,
    neutralize_speechbrain_lazy_dunders,
    prefer_ipv4,
    restore_address_resolution,
)


class PoisonedProxy(types.ModuleType):
    """Stands in for SpeechBrain's DeprecatedModuleRedirect: raises
    ImportError -- not AttributeError -- on any attribute access, so even
    `hasattr` propagates instead of returning False."""

    def __getattr__(self, attr):
        raise ImportError(f"Lazy import of {self.__name__}.{attr} failed")


def test_evicts_proxies_that_raise_on_attribute_access(monkeypatch):
    monkeypatch.setitem(sys.modules, "fake_pkg.poisoned", PoisonedProxy("fake_pkg.poisoned"))

    evicted = evict_unloadable_module_proxies()

    assert "fake_pkg.poisoned" in evicted
    assert "fake_pkg.poisoned" not in sys.modules


def test_a_module_table_walk_survives_afterwards(monkeypatch):
    import inspect

    monkeypatch.setitem(sys.modules, "fake_pkg.poisoned", PoisonedProxy("fake_pkg.poisoned"))

    # This is the exact pattern inspect.getmodule uses, and what pyannote's
    # import trips over when stage 6 ran first.
    def walk():
        return [n for n, m in sys.modules.copy().items() if inspect.ismodule(m) and hasattr(m, "__file__")]

    with pytest.raises(ImportError):
        walk()

    evict_unloadable_module_proxies()
    walk()  # no longer raises


def test_leaves_healthy_modules_alone():
    before = set(sys.modules)

    evicted = evict_unloadable_module_proxies()

    assert evicted == []
    assert set(sys.modules) == before


def test_is_a_no_op_when_nothing_is_poisoned():
    assert evict_unloadable_module_proxies() == []


class TestPreferIPv4:
    """DNS reordering for networks that advertise unroutable IPv6.

    Patched at the `socket.getaddrinfo` level, so these assert on the
    reordering itself rather than doing any real name resolution.
    """

    def teardown_method(self):
        restore_address_resolution()

    @staticmethod
    def _entry(family, addr):
        return (family, socket.SOCK_STREAM, 6, "", addr)

    def test_ipv4_results_are_moved_ahead_of_ipv6(self, monkeypatch):
        v6 = self._entry(socket.AF_INET6, ("2001:4860:4846:400::", 443, 0, 0))
        v4 = self._entry(socket.AF_INET, ("172.217.117.4", 443))
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [v6, v6, v4])

        prefer_ipv4()

        results = socket.getaddrinfo("sheets.googleapis.com", 443)
        assert results[0] is v4
        # IPv6 is reordered, not discarded -- a v4-only path that fails
        # should still be able to fall back.
        assert results.count(v6) == 2

    def test_ipv6_only_hosts_still_resolve(self, monkeypatch):
        v6 = self._entry(socket.AF_INET6, ("2001:db8::1", 443, 0, 0))
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [v6])

        prefer_ipv4()

        # Filtering rather than reordering would make this look like NXDOMAIN.
        assert socket.getaddrinfo("ipv6.example", 443) == [v6]

    def test_is_idempotent(self, monkeypatch):
        v4 = self._entry(socket.AF_INET, ("1.2.3.4", 443))
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [v4])

        assert prefer_ipv4() is True
        patched = socket.getaddrinfo
        assert prefer_ipv4() is True
        # A second call must not wrap the wrapper -- that would nest one
        # extra layer per stage in a full run.
        assert socket.getaddrinfo is patched

    def test_restore_puts_the_original_back(self, monkeypatch):
        original = lambda *a, **k: []  # noqa: E731
        monkeypatch.setattr(socket, "getaddrinfo", original)

        prefer_ipv4()
        assert socket.getaddrinfo is not original

        restore_address_resolution()
        assert socket.getaddrinfo is original


class TestNeutralizeLazyDunders:
    """The durable half of the SpeechBrain fix.

    `evict_unloadable_module_proxies` cleans sys.modules once; this patches
    the proxy *class*, so proxies created later -- when pyannote imports
    SpeechBrain itself -- are safe too. Uses a stand-in module rather than
    importing SpeechBrain, so it runs without the langid/diarize extras.
    """

    def _fake_speechbrain(self, monkeypatch):
        importutils = types.ModuleType("speechbrain.utils.importutils")

        class LazyModule:
            def __getattr__(self, attr):
                raise ImportError(f"Lazy import of {attr} failed")

        importutils.LazyModule = LazyModule
        utils = types.ModuleType("speechbrain.utils")
        utils.importutils = importutils
        pkg = types.ModuleType("speechbrain")
        pkg.utils = utils

        monkeypatch.setitem(sys.modules, "speechbrain", pkg)
        monkeypatch.setitem(sys.modules, "speechbrain.utils", utils)
        monkeypatch.setitem(sys.modules, "speechbrain.utils.importutils", importutils)
        return LazyModule

    def test_dunder_lookups_raise_attributeerror_so_hasattr_works(self, monkeypatch):
        cls = self._fake_speechbrain(monkeypatch)
        proxy = cls()

        with pytest.raises(ImportError):
            hasattr(proxy, "__file__")

        assert neutralize_speechbrain_lazy_dunders() is True
        assert hasattr(proxy, "__file__") is False

    def test_instances_created_after_the_patch_are_safe_too(self, monkeypatch):
        cls = self._fake_speechbrain(monkeypatch)
        neutralize_speechbrain_lazy_dunders()

        # This is the case eviction can't cover: pyannote re-imports
        # SpeechBrain, making brand-new proxies mid-run.
        assert hasattr(cls(), "__file__") is False

    def test_real_attribute_access_still_triggers_the_lazy_import(self, monkeypatch):
        cls = self._fake_speechbrain(monkeypatch)
        neutralize_speechbrain_lazy_dunders()

        # Only module machinery is answered with AttributeError; a genuine
        # use of the redirected module must still surface its real error.
        with pytest.raises(ImportError):
            cls().some_real_function

    def test_is_idempotent(self, monkeypatch):
        cls = self._fake_speechbrain(monkeypatch)

        assert neutralize_speechbrain_lazy_dunders() is True
        first = cls.__getattr__
        assert neutralize_speechbrain_lazy_dunders() is True
        # Re-wrapping each run would stack a closure per stage.
        assert cls.__getattr__ is first

    def test_returns_false_when_speechbrain_is_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "speechbrain.utils.importutils", None)
        assert neutralize_speechbrain_lazy_dunders() is False
