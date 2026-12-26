"""Tests for stage4_vad_segment.process, using an in-memory fake VAD
backend (no torch/silero-vad required) and small synthetic wav files."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import List, Tuple

import concurrent.futures
import numpy as np
import pytest
import soundfile as sf

import src.stage4_vad_segment.vad_segment as vad_segment
from src.stage4_vad_segment.vad_segment import DEFAULT_CONFIG, process

SAMPLE_RATE = 16000


class FakeVadBackend:
    def __init__(self, spans: List[Tuple[float, float]]):
        self._spans = spans

    def get_speech_timestamps(self, audio, sample_rate):
        return list(self._spans)


def _tone_with_dip(
    total_s: float,
    sample_rate: int = SAMPLE_RATE,
    dip_center_s: float | None = None,
    dip_width_s: float = 0.4,
    loud_amp: float = 0.5,
    quiet_amp: float = 0.001,
    freq: float = 440.0,
) -> np.ndarray:
    t = np.linspace(0, total_s, int(sample_rate * total_s), endpoint=False)
    audio = (loud_amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if dip_center_s is not None:
        d0 = int((dip_center_s - dip_width_s / 2) * sample_rate)
        d1 = int((dip_center_s + dip_width_s / 2) * sample_rate)
        audio[d0:d1] = (quiet_amp * np.sin(2 * np.pi * freq * t[d0:d1])).astype(np.float32)
    return audio


@pytest.fixture
def audio_dir(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "stage3_out"
    audio_dir.mkdir()
    sf.write(str(audio_dir / "vid1.wav"), _tone_with_dip(12.0), SAMPLE_RATE)
    sf.write(str(audio_dir / "vid_long.wav"), _tone_with_dip(25.0, dip_center_s=20.0, dip_width_s=0.4), SAMPLE_RATE)
    sf.write(str(audio_dir / "vid_odd_sr.wav"), _tone_with_dip(2.0, sample_rate=22050), 22050)
    return audio_dir


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage4_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage4_dropped.jsonl"),
            "output_dir": str(tmp_path / "processed" / "stage4"),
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


class TestProcess:
    def test_writes_segment_clip_and_carries_forward_metadata(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(audio_dir / "vid1.wav"), "source_video_id": "abc123", "channel": "Test Channel"}],
        )
        config = _config_for(tmp_path)
        backend = FakeVadBackend([(1.0, 11.0)])

        summary = process(manifest_path, config, dry_run=False, vad_backend=backend)

        assert summary["passed"] == 1
        assert summary["dropped"] == 0
        assert summary["total_files"] == 1

        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["source_video_id"] == "abc123"
        assert entry["channel"] == "Test Channel"
        assert entry["segment_index"] == 0
        # vid1.wav is 12s; a single 1.0-11.0 span pads 0.125s each side into
        # the surrounding silence (there's 1s of room on both sides).
        assert entry["start_s"] == pytest.approx(0.875, abs=1e-3)
        assert entry["end_s"] == pytest.approx(11.125, abs=1e-3)
        assert entry["duration_s"] == pytest.approx(10.25, abs=1e-2)
        assert entry["cut_reason"] == "end_of_region"
        assert entry["short_flag"] is False
        assert Path(entry["local_path"]).exists()
        assert Path(entry["parent_local_path"]) == (audio_dir / "vid1.wav").resolve()

    def test_no_speech_detected_drops_file(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(audio_dir / "vid1.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, vad_backend=FakeVadBackend([]))

        assert summary == {"passed": 0, "dropped": 1, "total": 1, "total_files": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "no_speech_detected"

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, vad_backend=FakeVadBackend([(0.0, 5.0)]))

        assert summary["passed"] == 0
        assert summary["dropped"] == 1
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_unsupported_sample_rate_is_dropped(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(audio_dir / "vid_odd_sr.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, vad_backend=FakeVadBackend([(0.0, 1.0)]))

        assert summary["passed"] == 0
        assert summary["dropped"] == 1
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "unsupported_sample_rate"

    def test_standalone_short_span_logged_as_segment_too_short(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(audio_dir / "vid1.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, vad_backend=FakeVadBackend([(0.0, 0.3)]))

        assert summary["passed"] == 0
        assert summary["dropped"] == 1
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "segment_too_short"

    def test_max_duration_split_produces_two_sequential_clips(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(audio_dir / "vid_long.wav")}])
        config = _config_for(tmp_path)

        # Two spans with a pause straddling the 20s target_max_s boundary --
        # this should pack into two clips split at that pause, not one clip
        # per span-with-no-relation-to-target-length.
        backend = FakeVadBackend([(0.0, 19.8), (20.2, 25.0)])
        summary = process(manifest_path, config, dry_run=False, vad_backend=backend)

        assert summary["passed"] == 2
        assert summary["dropped"] == 0

        manifest = sorted(_read_jsonl(Path(config["output_manifest_path"])), key=lambda r: r["segment_index"])
        assert [r["segment_index"] for r in manifest] == [0, 1]
        assert manifest[0]["cut_reason"] == "max_duration"
        assert manifest[1]["cut_reason"] == "end_of_region"
        # No overlap across the cut -- each side pads into its own half of
        # the pause and stops there.
        assert manifest[0]["end_s"] < manifest[1]["start_s"]
        assert manifest[1]["end_s"] == pytest.approx(25.0, abs=1e-2)
        for r in manifest:
            assert Path(r["local_path"]).exists()
        assert Path(manifest[0]["local_path"]).name == "vid_long_000.wav"
        assert Path(manifest[1]["local_path"]).name == "vid_long_001.wav"

    def test_dry_run_does_not_write_clip_audio(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(audio_dir / "vid1.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=True, vad_backend=FakeVadBackend([(1.0, 11.0)]))

        assert summary["passed"] == 1
        assert not Path(config["output_dir"]).exists()

        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert not Path(manifest[0]["local_path"]).exists()

    def test_real_backend_workers_use_spawn_context(self, tmp_path, monkeypatch):
        manifest_path = tmp_path / "manifests" / "stage3_manifest.jsonl"
        _write_manifest(manifest_path, [])
        config = _config_for(tmp_path)
        spawn_context = multiprocessing.get_context("spawn")
        captured = {}

        def fail_if_parent_loads_silero(*args, **kwargs):
            raise AssertionError("Silero must be initialized in worker processes only")

        class FakeProcessPoolExecutor:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, *args, **kwargs):
                raise AssertionError("empty manifest should not submit work")

        monkeypatch.setattr(vad_segment, "SileroVadBackend", fail_if_parent_loads_silero)
        monkeypatch.setattr(vad_segment.multiprocessing, "get_context", lambda name: spawn_context)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", FakeProcessPoolExecutor)

        summary = process(manifest_path, config, dry_run=False, vad_backend=None)

        assert summary == {"passed": 0, "dropped": 0, "total": 0, "total_files": 0}
        assert captured["mp_context"] is spawn_context
        assert captured["initializer"] is vad_segment._init_worker
