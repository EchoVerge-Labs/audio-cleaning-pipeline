"""Tests for _load_hf_token: file-vs-env-var token resolution. Doesn't
import pyannote.audio (that only happens inside
PyannoteDiarizationBackend.__init__), so no `diarize` extra required."""

from __future__ import annotations

import json
from pathlib import Path

from src.stage7_speaker_diarization.diarization_backend import _load_hf_token


class TestLoadHfToken:
    def test_reads_token_from_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"token": "hf_from_file"}))

        assert _load_hf_token(token_path) == "hf_from_file"

    def test_file_takes_priority_over_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"token": "hf_from_file"}))

        assert _load_hf_token(token_path) == "hf_from_file"

    def test_falls_back_to_env_var_when_file_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        missing_path = tmp_path / "does_not_exist.json"

        assert _load_hf_token(missing_path) == "hf_from_env"

    def test_falls_back_to_env_var_when_file_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text("")

        assert _load_hf_token(token_path) == "hf_from_env"

    def test_falls_back_to_env_var_when_file_has_no_token_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"note": "forgot to fill this in"}))

        assert _load_hf_token(token_path) == "hf_from_env"

    def test_returns_none_when_neither_source_has_a_token(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        missing_path = tmp_path / "does_not_exist.json"

        assert _load_hf_token(missing_path) is None
