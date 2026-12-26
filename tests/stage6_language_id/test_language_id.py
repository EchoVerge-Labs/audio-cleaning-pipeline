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
from src.stage6_language_id.language_id import (
    DEFAULT_CONFIG,
    expected_language_code,
    process,
    tag_from_scores,
    tag_with_expected,
)

TARGET_LANGUAGES = {"si", "ta"}


class FakeLanguageIdBackend:
    def __init__(self, scores_by_path: Dict[str, List[Tuple[str, float]]]):
        self._scores_by_path = scores_by_path

    def classify(self, path, top_k, include=None):
        scores = list(self._scores_by_path[str(path)])
        top = scores[:top_k]
        present = {lang for lang, _ in top}
        for lang, prob in scores[top_k:]:
            if include and lang in include and lang not in present:
                top.append((lang, prob))
        return top


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage6_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage6_dropped.jsonl"),
            "review_manifest_path": str(tmp_path / "manifests" / "stage6_review.jsonl"),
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


CONFUSABLE = DEFAULT_CONFIG["confusable_languages"]


def _tag(scores, expected):
    return tag_with_expected(
        scores,
        expected,
        TARGET_LANGUAGES,
        min_confidence=0.5,
        embedded_language_ratio=0.25,
        expected_min_prob=0.05,
        off_target_min_confidence=0.8,
        confusable=CONFUSABLE[expected],
    )


class TestTagWithExpected:
    def test_confident_expected_language(self):
        tags, reason = _tag([("si", 0.9), ("en", 0.3)], "si")
        assert reason is None
        assert tags["matrix_language"] == "si"
        assert tags["langid_status"] == "confident"
        assert tags["langid_review_reason"] is None
        assert tags["code_mix"] is True
        assert tags["embedded_languages"] == ["en"]

    def test_confusable_language_is_not_counted_as_embedded(self):
        tags, _ = _tag([("ta", 0.7), ("ml", 0.25)], "ta")
        assert tags["langid_status"] == "confident"
        assert tags["embedded_languages"] == []
        assert tags["code_mix"] is False

    def test_sinhala_detected_as_hindi_is_kept_for_review(self):
        # The real failure mode: VoxLingua107 reaching for Hindi on Sinhala.
        tags, reason = _tag([("hi", 0.65), ("si", 0.02)], "si")
        assert reason is None
        assert tags["matrix_language"] == "si"
        assert tags["langid_status"] == "review"
        assert tags["langid_review_reason"] == "confusable_language"
        assert tags["detected_language"] == "hi"

    def test_confident_malayalam_on_tamil_is_review_not_drop(self):
        tags, reason = _tag([("ml", 0.92), ("ta", 0.01)], "ta")
        assert reason is None
        assert tags["langid_review_reason"] == "confusable_language"

    def test_low_confidence_expected_language_is_kept_for_review(self):
        tags, reason = _tag([("si", 0.35), ("en", 0.2)], "si")
        assert reason is None
        assert tags["langid_status"] == "review"
        assert tags["langid_review_reason"] == "low_confidence"

    def test_other_language_wins_but_expected_holds_real_probability(self):
        # English-heavy Sinhala lesson: code-mixed, keep and flag.
        tags, reason = _tag([("en", 0.85), ("si", 0.1)], "si")
        assert reason is None
        assert tags["langid_review_reason"] == "expected_language_secondary"
        assert tags["expected_language_prob"] == 0.1
        assert tags["embedded_languages"] == ["en"]

    def test_other_target_language_is_flagged(self):
        tags, reason = _tag([("ta", 0.9), ("si", 0.05)], "si")
        assert reason is None
        assert tags["matrix_language"] == "si"
        assert tags["langid_review_reason"] == "other_target_language"

    def test_weak_off_target_is_kept_for_review(self):
        tags, reason = _tag([("en", 0.6), ("si", 0.02)], "si")
        assert reason is None
        assert tags["langid_review_reason"] == "weak_off_target"

    def test_low_confidence_off_target_is_kept_for_review(self):
        tags, reason = _tag([("fa", 0.21), ("si", 0.01)], "si")
        assert reason is None
        assert tags["langid_review_reason"] == "low_confidence"

    def test_strong_off_target_is_dropped(self):
        tags, reason = _tag([("en", 0.95), ("si", 0.01)], "si")
        assert tags is None
        assert reason == "off_target_language"

    def test_expected_language_outside_top_k_counts_as_zero(self):
        tags, reason = _tag([("en", 0.97), ("de", 0.01)], "ta")
        assert tags is None
        assert reason == "off_target_language"

    def test_empty_scores(self):
        assert _tag([], "si") == (None, "no_language_detected")


class TestExpectedLanguageCode:
    def test_maps_sheet_language_case_insensitively(self):
        assert expected_language_code({"language": "Sinhala"}, DEFAULT_CONFIG) == "si"
        assert expected_language_code({"language": "TAMIL"}, DEFAULT_CONFIG) == "ta"

    def test_missing_or_unknown_language_is_none(self):
        assert expected_language_code({}, DEFAULT_CONFIG) is None
        assert expected_language_code({"language": "Hindi"}, DEFAULT_CONFIG) is None

    def test_code_outside_target_languages_is_ignored(self):
        config = dict(DEFAULT_CONFIG, target_languages=["ta"])
        assert expected_language_code({"language": "Sinhala"}, config) is None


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

        assert summary == {"passed": 1, "dropped": 0, "total": 1, "review": 0}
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

        assert summary == {"passed": 1, "dropped": 0, "total": 1, "review": 0}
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

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "review": 0}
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

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "review": 0}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "low_confidence"

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, langid_backend=FakeLanguageIdBackend({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "review": 0}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_classification_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        class FailingBackend:
            def classify(self, path, top_k, include=None):
                raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, langid_backend=FailingBackend())

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "review": 0}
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

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "review": 0}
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

        assert summary == {"passed": 1, "dropped": 0, "total": 1, "review": 0}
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

        assert summary == {"passed": 0, "dropped": 0, "total": 0, "review": 0}
        assert captured["mp_context"] is spawn_context
        assert captured["initializer"] is language_id._init_worker


class TestProcessWithSheetLanguage:
    def _run(self, tmp_path, scores_by_name, language="Sinhala", **overrides):
        records, scores = [], {}
        for name, clip_scores in scores_by_name.items():
            clip = tmp_path / name
            clip.write_bytes(b"fake")
            records.append({"local_path": str(clip), "language": language, "genre": "education"})
            scores[str(clip)] = clip_scores
        manifest_path = tmp_path / "manifests" / "stage5_manifest.jsonl"
        _write_manifest(manifest_path, records)
        config = _config_for(tmp_path, **overrides)
        summary = process(manifest_path, config, dry_run=False, langid_backend=FakeLanguageIdBackend(scores))
        return summary, config

    def test_flags_ambiguous_clips_and_drops_only_strong_off_target(self, tmp_path):
        summary, config = self._run(
            tmp_path,
            {
                "confident.wav": [("si", 0.9)],
                "hindi.wav": [("hi", 0.65), ("si", 0.02)],
                "english.wav": [("en", 0.95), ("si", 0.01)],
            },
        )

        assert summary == {"passed": 2, "dropped": 1, "total": 3, "review": 1}
        kept = {Path(r["local_path"]).name: r for r in _read_jsonl(Path(config["output_manifest_path"]))}
        assert kept["confident.wav"]["langid_status"] == "confident"
        assert kept["hindi.wav"]["langid_status"] == "review"
        assert kept["hindi.wav"]["matrix_language"] == "si"

        review = _read_jsonl(Path(config["review_manifest_path"]))
        assert [Path(r["local_path"]).name for r in review] == ["hindi.wav"]

        (drop,) = _read_jsonl(Path(config["dropped_log_path"]))
        assert Path(drop["local_path"]).name == "english.wav"
        assert drop["reason"] == "off_target_language"
        assert drop["expected_language"] == "si"
        assert drop["expected_language_prob"] == 0.01

    def test_expected_language_probability_is_fetched_beyond_top_k(self, tmp_path):
        # si is 6th -- outside top_k=5 -- but still holds 0.06, so it's kept.
        scores = [("en", 0.8), ("de", 0.04), ("fr", 0.03), ("es", 0.03), ("it", 0.02), ("si", 0.06)]
        summary, config = self._run(tmp_path, {"clip.wav": scores})

        assert summary["passed"] == 1
        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert entry["langid_review_reason"] == "expected_language_secondary"

    def test_review_manifest_can_be_disabled(self, tmp_path):
        summary, config = self._run(
            tmp_path, {"clip.wav": [("hi", 0.65)]}, review_manifest_path=None
        )
        assert summary["review"] == 1
        assert not (tmp_path / "manifests" / "stage6_review.jsonl").exists()
