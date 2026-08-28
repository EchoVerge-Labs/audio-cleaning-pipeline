"""Tests for stage6_language_id: tag_from_scores's pure tagging/drop logic,
and process()'s manifest-tagging behavior using an in-memory fake language-id
backend (no SpeechBrain/torch required)."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import src.stage6_language_id.language_id as language_id
from src.stage6_language_id.language_id import DEFAULT_CONFIG, process, tag_from_scores

TARGET_LANGUAGES = {"si", "ta"}


class FakeLanguageIdBackend:
    def __init__(self, scores_by_path: Dict[str, List[Tuple[str, float]]]):
        self._scores_by_path = scores_by_path

    def classify(self, path, top_k):
        return list(self._scores_by_path[str(path)])[:top_k]


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage6_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage6_dropped.jsonl"),
        }
    )
    config.update(overrides)
    return config


def _write_manifest(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


class TestTagFromScores:
    def test_empty_scores(self):
        tags, reason = tag_from_scores([], TARGET_LANGUAGES, 0.5, 0.25)
        assert tags is None
        assert reason == "no_language_detected"

    def test_low_confidence_top_prediction(self):
        tags, reason = tag_from_scores([("si", 0.3)], TARGET_LANGUAGES, 0.5, 0.25)
        assert tags is None
        assert reason == "low_confidence"

    def test_off_target_top_language(self):
        tags, reason = tag_from_scores([("en", 0.9)], TARGET_LANGUAGES, 0.5, 0.25)
        assert tags is None
        assert reason == "off_target_language"

    def test_pure_target_language_no_code_mix(self):
        tags, reason = tag_from_scores([("si", 0.95), ("ta", 0.02)], TARGET_LANGUAGES, 0.5, 0.25)
        assert reason is None
        assert tags == {"matrix_language": "si", "code_mix": False, "embedded_languages": []}

    def test_code_mixed_clip_is_tagged_not_dropped(self):
        # Sinhala matrix with a strong English component -- must be kept and
        # tagged, never dropped, per CLAUDE.md's "never drop for code-mixing".
        scores = [("si", 0.6), ("en", 0.3), ("ta", 0.02)]
        tags, reason = tag_from_scores(scores, TARGET_LANGUAGES, 0.5, 0.25)
        assert reason is None
        assert tags == {"matrix_language": "si", "code_mix": True, "embedded_languages": ["en"]}

    def test_weak_secondary_language_not_counted_as_embedded(self):
        scores = [("ta", 0.8), ("en", 0.05)]  # 0.05 / 0.8 = 0.0625 < ratio
        tags, reason = tag_from_scores(scores, TARGET_LANGUAGES, 0.5, 0.25)
        assert reason is None
        assert tags == {"matrix_language": "ta", "code_mix": False, "embedded_languages": []}

    def test_multiple_embedded_languages(self):
        scores = [("si", 0.5), ("en", 0.2), ("ta", 0.15), ("hi", 0.01)]
        tags, reason = tag_from_scores(scores, TARGET_LANGUAGES, 0.5, 0.25)
        assert reason is None
        assert tags["code_mix"] is True
        assert tags["embedded_languages"] == ["en", "ta"]


class TestProcess:
    def test_keeps_and_tags_pure_target_language_clip(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(clip), "source_video_id": "abc123", "speech_ratio": 0.9}],
        )
        config = _config_for(tmp_path)
        backend = FakeLanguageIdBackend({str(clip): [("si", 0.95), ("en", 0.02)]})

        summary = process(manifest_path, config, dry_run=False, langid_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["source_video_id"] == "abc123"
        assert entry["speech_ratio"] == 0.9  # carried forward from stage5
        assert entry["matrix_language"] == "si"
        assert entry["code_mix"] is False
        assert entry["embedded_languages"] == []

    def test_keeps_code_mixed_clip_never_drops_for_mixing(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeLanguageIdBackend({str(clip): [("ta", 0.7), ("en", 0.3)]})

        summary = process(manifest_path, config, dry_run=False, langid_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        entry = _read_jsonl(Path(config["output_manifest_path"]))[0]
        assert entry["matrix_language"] == "ta"
        assert entry["code_mix"] is True
        assert entry["embedded_languages"] == ["en"]

    def test_drops_pure_off_target_language_clip(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeLanguageIdBackend({str(clip): [("en", 0.98)]})

        summary = process(manifest_path, config, dry_run=False, langid_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "off_target_language"
        assert dropped[0]["detected_language"] == "en"

    def test_drops_low_confidence_clip(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeLanguageIdBackend({str(clip): [("si", 0.3), ("ta", 0.2)]})

        summary = process(manifest_path, config, dry_run=False, langid_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "low_confidence"

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, langid_backend=FakeLanguageIdBackend({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_classification_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        class FailingBackend:
            def classify(self, path, top_k):
                raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, langid_backend=FailingBackend())

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "classification_failed"

    def test_custom_target_languages_and_thresholds(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path, target_languages=["ta"], min_confidence=0.9)
        backend = FakeLanguageIdBackend({str(clip): [("ta", 0.85)]})  # below custom min_confidence

        summary = process(manifest_path, config, dry_run=False, langid_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "low_confidence"

    def test_dry_run_still_writes_manifest_and_dropped_log(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeLanguageIdBackend({str(clip): [("si", 0.9)]})

        summary = process(manifest_path, config, dry_run=True, langid_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert Path(config["output_manifest_path"]).exists()

    def test_real_backend_workers_use_spawn_context(self, tmp_path, monkeypatch):
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [])
        config = _config_for(tmp_path)
        spawn_context = multiprocessing.get_context("spawn")
        captured = {}

        def fail_if_parent_loads_backend(*args, **kwargs):
            raise AssertionError("VoxLingua107 must be initialized in worker processes only")

        class FakeProcessPoolExecutor:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, *args, **kwargs):
                raise AssertionError("empty manifest should not submit work")

        monkeypatch.setattr(language_id, "VoxLingua107Backend", fail_if_parent_loads_backend)
        monkeypatch.setattr(language_id.multiprocessing, "get_context", lambda name: spawn_context)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", FakeProcessPoolExecutor)

        summary = process(manifest_path, config, dry_run=False, langid_backend=None)

        assert summary == {"passed": 0, "dropped": 0, "total": 0}
        assert captured["mp_context"] is spawn_context
        assert captured["initializer"] is language_id._init_worker
