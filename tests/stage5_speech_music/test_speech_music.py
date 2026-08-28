"""Tests for stage5_speech_music: classify_speech_ratio's pure duration-
reduction logic, and process()'s manifest-filtering behavior using an
in-memory fake segmenter backend (no inaSpeechSegmenter/TensorFlow
required)."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import src.stage5_speech_music.speech_music as speech_music
from src.stage5_speech_music.speech_music import (
    DEFAULT_CONFIG,
    _dominant_non_speech_reason,
    classify_speech_ratio,
    gender_durations,
    label_ratios,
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

    def test_real_backend_workers_use_spawn_context(self, tmp_path, monkeypatch):
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [])
        config = _config_for(tmp_path)
        spawn_context = multiprocessing.get_context("spawn")
        captured = {}

        def fail_if_parent_loads_backend(*args, **kwargs):
            raise AssertionError("inaSpeechSegmenter must be initialized in worker processes only")

        class FakeProcessPoolExecutor:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, *args, **kwargs):
                raise AssertionError("empty manifest should not submit work")

        monkeypatch.setattr(speech_music, "InaSpeechMusicBackend", fail_if_parent_loads_backend)
        monkeypatch.setattr(speech_music.multiprocessing, "get_context", lambda name: spawn_context)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", FakeProcessPoolExecutor)

        summary = process(manifest_path, config, dry_run=False, segmenter_backend=None)

        assert summary == {"passed": 0, "dropped": 0, "total": 0}
        assert captured["mp_context"] is spawn_context
        assert captured["initializer"] is speech_music._init_worker


class TestLabelRatios:
    def test_reports_each_label_against_the_analyzed_duration(self):
        durations = {"speech": 8.0, "music": 2.0}
        assert label_ratios(durations, {"music": "music_ratio", "noise": "noise_ratio"}) == {
            "music_ratio": 0.2,
            # Looked for and genuinely absent -- 0.0, not omitted.
            "noise_ratio": 0.0,
        }

    def test_empty_durations_report_nothing(self):
        assert label_ratios({}, {"music": "music_ratio"}) == {}


class TestGenderDurations:
    def test_reports_male_and_female_speaking_time(self):
        durations = {"male": 6.0, "female": 2.0, "music": 1.0}
        assert gender_durations(durations) == {"male_speech_s": 6.0, "female_speech_s": 2.0}

    def test_one_gender_present_still_reports_the_other_as_zero(self):
        # A real measurement: nobody female spoke in this clip.
        assert gender_durations({"male": 6.0}) == {"male_speech_s": 6.0, "female_speech_s": 0.0}

    def test_absent_entirely_when_detect_gender_was_off(self):
        # "speech" not "male"/"female" -- the run didn't measure gender, so
        # stage 10 must inherit rather than see a misleading 0.0.
        assert gender_durations({"speech": 8.0, "music": 2.0}) == {}


class TestProcessRecordsTheRestOfTheLabels:
    def test_music_and_noise_ratios_land_on_the_kept_record(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend(
            {str(clip): [("speech", 0.0, 7.0), ("music", 7.0, 9.0), ("noise", 9.0, 10.0)]}
        )

        process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert entry["speech_ratio"] == pytest.approx(0.7)
        assert entry["music_ratio"] == pytest.approx(0.2)
        assert entry["noise_ratio"] == pytest.approx(0.1)

    def test_gendered_spans_record_speaking_time_per_gender(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path, detect_gender=True)
        backend = FakeSegmenterBackend({str(clip): [("male", 0.0, 6.0), ("female", 6.0, 10.0)]})

        process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert entry["male_speech_s"] == pytest.approx(6.0)
        assert entry["female_speech_s"] == pytest.approx(4.0)
        # Gendered labels still count as speech, so the drop decision is
        # unaffected by whether detect_gender is on.
        assert entry["speech_ratio"] == pytest.approx(1.0)

    def test_ungendered_run_leaves_the_gender_fields_off_entirely(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage4_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeSegmenterBackend({str(clip): [("speech", 0.0, 10.0)]})

        process(manifest_path, config, dry_run=False, segmenter_backend=backend)

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert "male_speech_s" not in entry
        assert "female_speech_s" not in entry
