"""Cross-library compatibility shims.

Not pipeline logic -- workarounds for third-party packages misbehaving in
combination, kept in one place (with the reasoning) rather than smuggled
into a stage as an unexplained line.
"""

from __future__ import annotations

import logging
import socket
import sys
from typing import List

logger = logging.getLogger(__name__)

_original_getaddrinfo = None


def prefer_ipv4() -> bool:
    """Make `socket.getaddrinfo` return IPv4 addresses ahead of IPv6.

    Google's API hosts publish AAAA records, and DNS returns them first.
    On a network that advertises IPv6 (a router handing out a global
    address) but can't actually route it to Google -- common on consumer
    ISPs -- every connection burns the full IPv6 timeout before Python
    falls back to IPv4. Measured on one such link:

        default    status 200 in 95.4s
        IPv4 first status 200 in  0.7s

    95 seconds is far past the API client's own timeout, so in practice
    the stage doesn't get slow, it fails outright:

        [WinError 10060] A connection attempt failed because the connected
        party did not properly respond after a period of time

    -- which reads like an outage or a credentials problem rather than a
    routing one.

    This *reorders*, it doesn't restrict: if a host has no IPv4 address at
    all, the original result is returned untouched, so IPv6-only hosts
    still resolve. Idempotent, and returns whether the patch is now in
    place.

    The permanent fix is at the OS level (prefer IPv4 in the system's
    prefix policy, or disable IPv6 on the adapter) -- both need admin
    rights, which is why this exists as an in-process fallback. See the
    Troubleshooting section of README.md.
    """
    global _original_getaddrinfo
    if _original_getaddrinfo is not None:
        return True

    _original_getaddrinfo = socket.getaddrinfo

    def ipv4_first(host, port, family=0, *args, **kwargs):
        results = _original_getaddrinfo(host, port, family, *args, **kwargs)
        ipv4 = [r for r in results if r[0] == socket.AF_INET]
        # No IPv4 for this host -- hand back everything rather than
        # claiming the name doesn't resolve.
        return (ipv4 + [r for r in results if r[0] != socket.AF_INET]) if ipv4 else results

    socket.getaddrinfo = ipv4_first
    logger.info("preferring IPv4 for outbound connections (see src/compat.py)")
    return True


def restore_address_resolution() -> None:
    """Undo `prefer_ipv4`. Mainly for tests -- the patch is process-wide."""
    global _original_getaddrinfo
    if _original_getaddrinfo is not None:
        socket.getaddrinfo = _original_getaddrinfo
        _original_getaddrinfo = None


def neutralize_speechbrain_lazy_dunders() -> bool:
    """Stop SpeechBrain's lazy module proxies from exploding on `hasattr`.

    The companion to `evict_unloadable_module_proxies`, and the one that
    actually holds. Eviction is a one-shot clean of `sys.modules`, but
    pyannote-audio imports SpeechBrain *itself*, so the proxies come
    straight back -- and the crash then lands deeper, inside
    lightning's `inspect.stack()`, long after any pre-import cleanup:

        lightning/pytorch/utilities/model_helpers.py: inspect.stack()
          -> inspect.getmodule -> hasattr(module, "__file__")
            -> ImportError: Lazy import of ...k2_fsa failed

    Patching the proxy *class* fixes every instance, including ones
    created later by another library's import. A dunder lookup
    (`__file__`, `__spec__`, ...) is module-machinery probing, never a
    genuine use of the redirected module, so answering it with
    AttributeError -- what a normal module does for a missing attribute --
    is both correct and what `hasattr` expects. Real attribute access is
    untouched and still triggers the lazy import.

    Idempotent; returns whether the patch is in place (False when
    SpeechBrain isn't installed or its internals have moved).
    """
    try:
        from speechbrain.utils import importutils
    except Exception:
        return False

    patched_any = False
    for class_name in ("LazyModule", "DeprecatedModuleRedirect"):
        cls = getattr(importutils, class_name, None)
        if cls is None or getattr(cls, "_dunder_safe_patch", False):
            patched_any = patched_any or cls is not None
            continue

        original_getattr = cls.__getattr__

        def safe_getattr(self, attr, _original=original_getattr):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _original(self, attr)

        cls.__getattr__ = safe_getattr
        cls._dunder_safe_patch = True
        patched_any = True
        logger.debug("patched speechbrain %s to answer dunder lookups safely", class_name)

    return patched_any


def neutralize_keras_lazy_loader_recursion() -> bool:
    """Fix TensorFlow's KerasLazyLoader from causing infinite recursion after a failed import.
    
    In TF 2.16+, if TF_USE_LEGACY_KERAS=1 is set but tf_keras is missing, 
    KerasLazyLoader._initialize() raises an ImportError but leaves 
    _tfll_initialized=True. Any subsequent access to the module (e.g. on 
    a Streamlit rerun) triggers an infinite recursion in __getattr__ because 
    _tfll_keras_version was never set.
    """
    import sys
    patched = False
    for name in list(sys.modules.keys()):
        if name == "keras" or name.startswith("keras."):
            module = sys.modules.get(name)
            if module is not None and type(module).__name__ == "KerasLazyLoader":
                # If initialized is True but version is missing, it's corrupted.
                if getattr(module, "_tfll_initialized", False) and not hasattr(module, "_tfll_keras_version"):
                    module._tfll_initialized = False
                    patched = True
    if patched:
        logger.debug("reset corrupted KerasLazyLoader state to prevent recursion")
    return patched


def evict_unloadable_module_proxies() -> List[str]:
    """Drop `sys.modules` entries that raise on plain attribute access.

    SpeechBrain (1.x) parks lazy `DeprecatedModuleRedirect` proxies in
    `sys.modules` for its *optional* integrations -- k2, spacy, flair,
    huggingface_transformers, wordemb. Touching any attribute on one makes
    it try the real import, which raises ImportError when that optional
    package isn't installed. Crucially it raises ImportError, not
    AttributeError, so even `hasattr(mod, "__file__")` propagates instead
    of returning False.

    That turns any module-table walk into a crash. `inspect.getmodule`
    does exactly such a walk (`for _, m in sys.modules.copy().items(): if
    ismodule(m) and hasattr(m, "__file__")`), so once stage 6 has imported
    SpeechBrain, stage 7's `from pyannote.audio import Pipeline` dies in
    the same process with a baffling

        ImportError: Lazy import of LazyModule(target=speechbrain.integrations.k2_fsa) failed

    -- an error naming a package nobody asked for, from a stage that
    hasn't started. Both stages work fine alone; only the combination
    breaks, which is exactly the combination every full pipeline run does.

    Evicting the proxies is safe: they are deprecation redirects for
    integrations this pipeline doesn't use, and removing an entry from
    `sys.modules` only means a later genuine `import` of that name is
    re-attempted -- which would fail identically anyway, since the
    optional package still isn't installed.

    Returns the names evicted (empty when nothing is wrong), and is a
    cheap no-op when SpeechBrain was never imported.
    """
    evicted: List[str] = []
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        try:
            hasattr(module, "__file__")
        except Exception:
            # Any exception here means the entry is unsafe for anything
            # that enumerates sys.modules, whatever library put it there.
            del sys.modules[name]
            evicted.append(name)

    if evicted:
        logger.debug("evicted %d unloadable sys.modules propert(ies): %s", len(evicted), ", ".join(evicted))
    return evicted
