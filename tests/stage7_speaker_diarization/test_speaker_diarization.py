"""Tests for stage7_speaker_diarization: has_overlap's pure interval-overlap
logic, and process()'s tagging behavior using an in-memory fake diarization
backend (no pyannote-audio/torch required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from src.stage7_speaker_diarization.speaker_diarization import (
    DEFAULT_CONFIG,
    count_speakers,
    has_overlap,
    process,
)


class FakeDiarizationBackend:
    def __init__(self, spans_by_path: Dict[str, List[Tuple[float, float, str]]]):
        self._spans_by_path = spans_by_path

    def diarize(self, path):
        return list(self._spans_by_path[str(path)])


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage7_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage7_dropped.jsonl"),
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


class TestHasOverlap:
    def test_no_spans(self):
        assert has_overlap([]) is False

    def test_single_speaker_no_overlap(self):
        assert has_overlap([(0.0, 5.0, "SPEAKER_00")]) is False

    def test_sequential_turns_no_overlap(self):
        spans = [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01")]
        assert has_overlap(spans) is False

    def test_two_speakers_overlap(self):
        spans = [(0.0, 3.0, "SPEAKER_00"), (2.0, 5.0, "SPEAKER_01")]
        assert has_overlap(spans) is True

    def test_same_speaker_adjoining_spans_not_overlap(self):
        # Two turns from the *same* speaker that happen to touch/overlap
        # slightly (diarization jitter) must never count as "overlapping
        # speech" -- that requires two different speakers.
        spans = [(0.0, 3.0, "SPEAKER_00"), (2.9, 5.0, "SPEAKER_00")]
        assert has_overlap(spans) is False

    def test_overlap_below_min_duration_not_counted(self):
        # Overlap is only 0.1s, below the 0.3s threshold.
        spans = [(0.0, 3.0, "SPEAKER_00"), (2.9, 5.0, "SPEAKER_01")]
        assert has_overlap(spans, min_overlap_duration_s=0.3) is False

    def test_overlap_meeting_min_duration_is_counted(self):
        spans = [(0.0, 3.0, "SPEAKER_00"), (2.6, 5.0, "SPEAKER_01")]  # 0.4s overlap, clear of the 0.3s threshold
        assert has_overlap(spans, min_overlap_duration_s=0.3) is True

    def test_three_speakers_only_far_pair_overlaps(self):
        spans = [
            (0.0, 2.0, "SPEAKER_00"),
            (2.0, 4.0, "SPEAKER_01"),
            (1.0, 3.0, "SPEAKER_02"),
        ]
        assert has_overlap(spans) is True

    def test_unordered_input_spans(self):
        spans = [(2.0, 5.0, "SPEAKER_01"), (0.0, 3.0, "SPEAKER_00")]
        assert has_overlap(spans) is True


class TestProcess:
    def test_keeps_and_tags_clip_without_overlap(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(clip), "source_video_id": "abc123", "matrix_language": "si"}],
        )
        config = _config_for(tmp_path)
        backend = FakeDiarizationBackend({str(clip): [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01")]})

        summary = process(manifest_path, config, dry_run=False, diarization_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["source_video_id"] == "abc123"
        assert entry["matrix_language"] == "si"  # carried forward from stage6
        assert entry["overlap_flag"] is False

    def test_keeps_and_tags_overlapping_clip_never_drops(self, tmp_path):
        # Overlap must never cause a drop -- only ever a tag.
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeDiarizationBackend({str(clip): [(0.0, 3.0, "SPEAKER_00"), (2.0, 5.0, "SPEAKER_01")]})

        summary = process(manifest_path, config, dry_run=False, diarization_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        entry = _read_jsonl(Path(config["output_manifest_path"]))[0]
        assert entry["overlap_flag"] is True

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, diarization_backend=FakeDiarizationBackend({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_diarization_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        class FailingBackend:
            def diarize(self, path):
                raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, diarization_backend=FailingBackend())

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "diarization_failed"

    def test_custom_min_overlap_duration_threshold(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path, min_overlap_duration_s=1.0)
        # Only 0.5s of overlap -- below the custom 1.0s threshold.
        backend = FakeDiarizationBackend({str(clip): [(0.0, 3.0, "SPEAKER_00"), (2.5, 5.0, "SPEAKER_01")]})

        summary = process(manifest_path, config, dry_run=False, diarization_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        entry = _read_jsonl(Path(config["output_manifest_path"]))[0]
        assert entry["overlap_flag"] is False

    def test_dry_run_still_writes_manifest_and_dropped_log(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeDiarizationBackend({str(clip): [(0.0, 4.0, "SPEAKER_00")]})

        summary = process(manifest_path, config, dry_run=True, diarization_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert Path(config["output_manifest_path"]).exists()


class TestCountSpeakers:
    def test_counts_distinct_labels_not_turns(self):
        spans = [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01"), (4.0, 6.0, "SPEAKER_00")]
        assert count_speakers(spans) == 2

    def test_single_speaker(self):
        assert count_speakers([(0.0, 5.0, "SPEAKER_00")]) == 1

    def test_no_spans_is_zero(self):
        # A diarization that heard nobody; stage 10 reads 0 as "not
        # measured" and inherits the source row rather than guessing.
        assert count_speakers([]) == 0


class TestProcessTagsSpeakerCount:
    def test_speaker_count_lands_on_the_record(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage6_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeDiarizationBackend(
            {str(clip): [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01"), (4.0, 6.0, "SPEAKER_00")]}
        )

        process(manifest_path, config, dry_run=False, diarization_backend=backend)

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert entry["speaker_count"] == 2
        # Still a tag, never a filter -- same as overlap_flag.
        assert entry["overlap_flag"] is False
