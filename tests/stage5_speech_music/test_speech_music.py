"""Tests for stage5_speech_music: classify_speech_ratio's pure duration-
reduction logic, and process()'s manifest-filtering behavior using an
in-memory fake segmenter backend (no inaSpeechSegmenter/TensorFlow
required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from src.stage5_speech_music.speech_music import (
    DEFAULT_CONFIG,
    _dominant_non_speech_reason,
    classify_speech_ratio,
    process,
)


class FakeSegmenterBackend:
    def __init__(self, spans_by_path: Dict[str, List[Tuple[str, float, float]]]):
        self._spans_by_path = spans_by_path

    def segment(self, path):
        return list(self._spans_by_path[str(path)])


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage5_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage5_dropped.jsonl"),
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


class TestClassifySpeechRatio:
    def test_empty_spans(self):
        ratio, durations = classify_speech_ratio([])
        assert ratio == 0.0
        assert durations == {}

    def test_all_speech(self):
        ratio, durations = classify_speech_ratio([("speech", 0.0, 10.0)])
        assert ratio == 1.0
        assert durations == {"speech": 10.0}

    def test_mixed_labels(self):
        spans = [("noEnergy", 0.0, 1.0), ("speech", 1.0, 6.0), ("music", 6.0, 10.0)]
        ratio, durations = classify_speech_ratio(spans)
        assert ratio == pytest.approx(5.0 / 10.0)
        assert durations == {"noEnergy": 1.0, "speech": 5.0, "music": 4.0}

    def test_gendered_speech_labels_still_count_as_speech(self):
        # detect_gender=True splits speech into male/female instead of a
        # single "speech" label -- both must still count toward speech_ratio.
        spans = [("male", 0.0, 4.0), ("female", 4.0, 6.0), ("noise", 6.0, 10.0)]
        ratio, _ = classify_speech_ratio(spans)
        assert ratio == pytest.approx(0.6)


class TestDominantNonSpeechReason:
    def test_music_dominant(self):
        assert _dominant_non_speech_reason({"speech": 1.0, "music": 8.0, "noise": 1.0}) == "music_only"

    def test_noise_dominant(self):
        assert _dominant_non_speech_reason({"speech": 1.0, "noise": 9.0}) == "noise_only"

    def test_no_energy_dominant(self):
        assert _dominant_non_speech_reason({"noEnergy": 9.0}) == "silence_only"

    def test_no_non_speech_labels_falls_back(self):
        assert _dominant_non_speech_reason({"speech": 5.0}) == "insufficient_speech"

    def test_empty_falls_back(self):
        assert _dominant_non_speech_reason({}) == "insufficient_speech"


class TestProcess:
    def test_keeps_clip_above_threshold_and_tags_speech_ratio(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(clip), "source_video_id": "abc123", "cut_reason": "end_of_region"}],
        )
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend({str(clip): [("speech", 0.0, 8.0), ("music", 8.0, 10.0)]})

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["source_video_id"] == "abc123"
        assert entry["cut_reason"] == "end_of_region"  # carried forward from stage4
        assert entry["speech_ratio"] == pytest.approx(0.8)

    def test_drops_music_only_clip(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend({str(clip): [("music", 0.0, 9.0), ("speech", 9.0, 10.0)]})

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "music_only"
        assert dropped[0]["speech_ratio"] == pytest.approx(0.1)
        assert dropped[0]["durations"] == {"music": 9.0, "speech": 1.0}

    def test_drops_noise_only_clip(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend({str(clip): [("noise", 0.0, 10.0)]})

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "noise_only"

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=FakeSegmenterBackend({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_segmentation_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        class FailingBackend:
            def segment(self, path):
                raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=FailingBackend())

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "segmentation_failed"

    def test_custom_min_speech_ratio_threshold(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path, min_speech_ratio=0.9)
        backend = FakeSegmenterBackend({str(clip): [("speech", 0.0, 8.0), ("music", 8.0, 10.0)]})  # 0.8 ratio

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}

    def test_dry_run_still_writes_manifest_and_dropped_log(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend({str(clip): [("speech", 0.0, 10.0)]})

        summary = process(manifest_path, config, dry_run=True, segmenter_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert Path(config["output_manifest_path"]).exists()
