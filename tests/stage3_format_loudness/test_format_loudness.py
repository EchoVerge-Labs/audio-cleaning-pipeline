"""Tests for stage3_format_loudness, using small synthetic wav files (no real audio)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.stage3_format_loudness.format_loudness import (
    DEFAULT_CONFIG,
    LoudnessError,
    _ffmpeg_convert,
    measure_and_normalize,
    process,
)

SAMPLE_RATE = 44100
TARGET_SAMPLE_RATE = 16000


def _sine(duration_s: float, sample_rate: int, freq: float = 440.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def audio_dir(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "raw"
    audio_dir.mkdir()

    # Moderate-amplitude stereo tone: normal passing case.
    mono = _sine(2.0, SAMPLE_RATE, amplitude=0.5)
    stereo = np.stack([mono, mono * 0.8], axis=1)
    sf.write(str(audio_dir / "valid.wav"), stereo, SAMPLE_RATE)

    # Corrupted/truncated file: ffmpeg can't decode it.
    good = audio_dir / "_tmp_good.wav"
    sf.write(str(good), mono, SAMPLE_RATE)
    (audio_dir / "corrupted.wav").write_bytes(good.read_bytes()[:20])
    good.unlink()

    return audio_dir


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage3_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage3_dropped.jsonl"),
            "output_dir": str(tmp_path / "processed" / "stage3"),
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


class TestFfmpegConvert:
    def test_resamples_and_downmixes(self, audio_dir, tmp_path):
        dst = tmp_path / "out.wav"
        _ffmpeg_convert(
            audio_dir / "valid.wav", dst, TARGET_SAMPLE_RATE, 1, DEFAULT_CONFIG["ffmpeg_binary"]
        )
        info = sf.info(str(dst))
        assert info.samplerate == TARGET_SAMPLE_RATE
        assert info.channels == 1

    def test_corrupted_file_raises(self, audio_dir, tmp_path):
        dst = tmp_path / "out.wav"
        with pytest.raises(LoudnessError) as exc_info:
            _ffmpeg_convert(
                audio_dir / "corrupted.wav", dst, TARGET_SAMPLE_RATE, 1, DEFAULT_CONFIG["ffmpeg_binary"]
            )
        assert exc_info.value.reason == "ffmpeg_conversion_failed"


class TestMeasureAndNormalize:
    def test_normalizes_to_target_lufs(self):
        data = _sine(2.0, TARGET_SAMPLE_RATE, amplitude=0.5)
        result = measure_and_normalize(data, TARGET_SAMPLE_RATE, target_lufs=-23.0, peak_ceiling=0.98)
        assert result.output_lufs == pytest.approx(-23.0, abs=0.1)
        assert result.gain_db == pytest.approx(-23.0 - result.input_lufs, abs=1e-6)

    def test_peak_ceiling_enforced(self):
        # Quiet signal + a loud target forces a large gain that would clip.
        data = _sine(2.0, TARGET_SAMPLE_RATE, amplitude=0.01)
        result = measure_and_normalize(data, TARGET_SAMPLE_RATE, target_lufs=0.0, peak_ceiling=0.98)
        assert np.max(np.abs(result.data)) <= 0.98 + 1e-6
        # Ceiling scaling means the achieved loudness undershoots the target.
        assert result.output_lufs < 0.0

    def test_silence_raises_loudness_unmeasurable(self):
        data = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
        with pytest.raises(LoudnessError) as exc_info:
            measure_and_normalize(data, TARGET_SAMPLE_RATE, target_lufs=-23.0, peak_ceiling=0.98)
        assert exc_info.value.reason == "loudness_unmeasurable"


class TestProcess:
    def test_normalizes_and_writes_outputs(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage2_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(audio_dir / "valid.wav"), "duration_s": 2.0, "sample_rate": SAMPLE_RATE, "channels": 2, "rms_energy": 0.3},
                {"local_path": str(audio_dir / "corrupted.wav"), "duration_s": 1.0, "sample_rate": SAMPLE_RATE, "channels": 1, "rms_energy": 0.3},
                {"local_path": str(audio_dir / "does_not_exist.wav"), "duration_s": 1.0, "sample_rate": SAMPLE_RATE, "channels": 1, "rms_energy": 0.3},
            ],
        )
        config = _config_for(tmp_path)
        summary = process(manifest_path, config, dry_run=False)

        assert summary == {"passed": 1, "dropped": 2, "total": 3}

        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["sample_rate"] == config["target_sample_rate"]
        assert entry["channels"] == config["target_channels"]
        assert entry["output_lufs"] == pytest.approx(config["target_lufs"], abs=0.1)
        assert Path(entry["local_path"]).exists()

        # Source file was never touched.
        assert (audio_dir / "valid.wav").exists()
        info = sf.info(str(audio_dir / "valid.wav"))
        assert info.samplerate == SAMPLE_RATE
        assert info.channels == 2

        dropped = {
            Path(r["local_path"]).name: r["reason"] for r in _read_jsonl(Path(config["dropped_log_path"]))
        }
        assert dropped == {
            "corrupted.wav": "ffmpeg_conversion_failed",
            "does_not_exist.wav": "missing_file",
        }

    def test_dry_run_does_not_write_output_files(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage2_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(audio_dir / "valid.wav"), "duration_s": 2.0, "sample_rate": SAMPLE_RATE, "channels": 2, "rms_energy": 0.3}],
        )
        config = _config_for(tmp_path)
        summary = process(manifest_path, config, dry_run=True)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert not Path(config["output_dir"]).exists()

        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(manifest) == 1
        assert not Path(manifest[0]["local_path"]).exists()

    def test_target_lufs_is_configurable(self, audio_dir, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage2_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(audio_dir / "valid.wav"), "duration_s": 2.0, "sample_rate": SAMPLE_RATE, "channels": 2, "rms_energy": 0.3}],
        )
        config = _config_for(tmp_path, target_lufs=-16.0)
        process(manifest_path, config, dry_run=False)

        manifest = _read_jsonl(Path(config["output_manifest_path"]))
        assert manifest[0]["output_lufs"] == pytest.approx(-16.0, abs=0.1)
