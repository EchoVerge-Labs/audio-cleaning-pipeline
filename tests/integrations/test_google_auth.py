"""Tests for the shared OAuth loader.

Mostly about failure messages: the `gdrive` packages are imported lazily,
so a half-finished `poetry install` surfaces as a ModuleNotFoundError for
some transitive dependency nobody asked for directly. These make sure that
becomes an instruction instead.
"""

from __future__ import annotations

import builtins
import json

import pytest

from src.integrations.google_auth import DEFAULT_SCOPES, GoogleAuthError, _granted_scopes, get_credentials


@pytest.fixture
def no_google(monkeypatch):
    """Simulate the broken install: google_auth_oauthlib's own import of
    requests_oauthlib fails, which is exactly what a partial install does."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith(("google_auth_oauthlib", "googleapiclient", "requests_oauthlib", "httplib2")):
            raise ModuleNotFoundError(f"No module named {name.split('.')[0]!r}", name=name.split(".")[0])
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_missing_dependency_names_the_fix(no_google, tmp_path):
    with pytest.raises(GoogleAuthError) as exc:
        get_credentials(tmp_path / "secret.json", tmp_path / "token.json", DEFAULT_SCOPES)

    message = str(exc.value)
    assert "poetry install -E gdrive" in message
    assert "pip check" in message
    # Names the module that's actually missing, so a *different* missing
    # dependency doesn't look like the same problem.
    assert "google_auth_oauthlib" in message


def test_missing_client_secret_is_reported_plainly(tmp_path):
    # Reached only once the lazy import succeeds, so this needs the real
    # `gdrive` extra -- skipped rather than failed on a machine that
    # deliberately doesn't have it (same convention as the model-backed
    # stage tests).
    pytest.importorskip("google_auth_oauthlib.flow")

    with pytest.raises(GoogleAuthError, match="client secret not found"):
        get_credentials(tmp_path / "nope.json", tmp_path / "token.json", DEFAULT_SCOPES)


class TestGrantedScopes:
    def test_reads_the_scopes_a_cached_token_was_minted_with(self, tmp_path):
        token = tmp_path / "token.json"
        token.write_text(json.dumps({"token": "x", "scopes": DEFAULT_SCOPES}), encoding="utf-8")
        assert _granted_scopes(token) == set(DEFAULT_SCOPES)

    @pytest.mark.parametrize("content", ["", "not json", "{}"])
    def test_unreadable_or_scopeless_token_grants_nothing(self, tmp_path, content):
        # An empty result forces re-consent, which is the safe direction:
        # better a browser prompt than an opaque 403 mid-run.
        token = tmp_path / "token.json"
        token.write_text(content, encoding="utf-8")
        assert _granted_scopes(token) == set()

    def test_a_narrower_cached_token_does_not_cover_the_request(self, tmp_path):
        token = tmp_path / "token.json"
        token.write_text(
            json.dumps({"scopes": ["https://www.googleapis.com/auth/drive.readonly"]}), encoding="utf-8"
        )
        assert not set(DEFAULT_SCOPES).issubset(_granted_scopes(token))
