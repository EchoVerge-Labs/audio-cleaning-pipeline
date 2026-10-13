"""Tests for stage2_sanity, using small synthetic wav files (no real audio)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.stage2_sanity.sanity_check import (
    DEFAULT_CONFIG,
    SanityCheckError,
    analyze_audio,
    classify,
    process,
)

SAMPLE_RATE = 16000


def _sine(duration_s: float, freq: float = 440.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def audio_dir(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "raw"
    audio_dir.mkdir()

    # Valid short wav: loud enough sine tone, non-zero duration.
    sf.write(str(audio_dir / "valid.wav"), _sine(1.0), SAMPLE_RATE)

    # Zero-duration wav: valid header, zero frames.
    sf.write(str(audio_dir / "empty.wav"), np.zeros((0,), dtype=np.float32), SAMPLE_RATE)

    # Pure silence: valid duration, all-zero samples -> RMS 0.
    sf.write(str(audio_dir / "silent.wav"), np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

    # Corrupted/truncated: valid wav data chopped down to a handful of bytes,
    # so the header/data can't be fully decoded.
    good = audio_dir / "_tmp_good.wav"
    sf.write(str(good), _sine(1.0), SAMPLE_RATE)
    (audio_dir / "corrupted.wav").write_bytes(good.read_bytes()[:20])
    good.unlink()

    return audio_dir


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "manifest_path": str(tmp_path / "manifests" / "stage2_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage2_dropped.jsonl"),
            "quarantine_dir": str(tmp_path / "quarantine" / "stage2"),
        }
    )
    config.update(overrides)
    return config


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


class TestAnalyzeAndClassify:
    def test_valid_file_passes(self, audio_dir):
        metrics = analyze_audio(audio_dir / "valid.wav")
        assert metrics.duration_s == pytest.approx(1.0, abs=1e-3)
        assert metrics.sample_rate == SAMPLE_RATE
        assert metrics.channels == 1
        assert metrics.rms_energy > 0.1
        assert classify(metrics, silence_rms_threshold=0.001) is None

    def test_zero_duration_file(self, audio_dir):
        metrics = analyze_audio(audio_dir / "empty.wav")
        assert metrics.duration_s == 0
        assert classify(metrics, silence_rms_threshold=0.001) == "zero_duration"

    def test_silent_file(self, audio_dir):
        metrics = analyze_audio(audio_dir / "silent.wav")
        assert metrics.duration_s > 0
        assert metrics.rms_energy == pytest.approx(0.0, abs=1e-9)
        assert classify(metrics, silence_rms_threshold=0.001) == "dead_silent"

    def test_corrupted_file_raises(self, audio_dir):
        with pytest.raises(SanityCheckError) as exc_info:
            analyze_audio(audio_dir / "corrupted.wav")
        assert exc_info.value.reason == "corrupt"

    def test_missing_file_is_unreadable(self, tmp_path):
        with pytest.raises(SanityCheckError) as exc_info:
            analyze_audio(tmp_path / "does_not_exist.wav")
        assert exc_info.value.reason == "unreadable"


class TestProcess:
    def test_classifies_and_writes_outputs(self, audio_dir, tmp_path):
        config = _config_for(tmp_path)
        summary = process(audio_dir, config, dry_run=False)

        assert summary == {"passed": 1, "dropped": 3, "total": 4}

        manifest = _read_jsonl(Path(config["manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["local_path"].endswith("valid.wav")
        assert entry["sample_rate"] == SAMPLE_RATE
        assert entry["channels"] == 1
        assert entry["duration_s"] == pytest.approx(1.0, abs=1e-3)
        assert entry["rms_energy"] > 0.1

        dropped = {
            Path(r["local_path"]).name: r["reason"] for r in _read_jsonl(Path(config["dropped_log_path"]))
        }
        assert dropped == {
            "empty.wav": "zero_duration",
            "silent.wav": "dead_silent",
            "corrupted.wav": "corrupt",
        }

        quarantine_dir = Path(config["quarantine_dir"])
        quarantined_names = {p.name for p in quarantine_dir.iterdir()}
        assert quarantined_names == {"empty.wav", "silent.wav", "corrupted.wav"}

        # Passing file stays put; failing files were moved, not deleted.
        assert (audio_dir / "valid.wav").exists()
        assert not (audio_dir / "empty.wav").exists()
        assert not (audio_dir / "silent.wav").exists()
        assert not (audio_dir / "corrupted.wav").exists()

    def test_dry_run_does_not_move_files(self, audio_dir, tmp_path):
        config = _config_for(tmp_path)
        summary = process(audio_dir, config, dry_run=True)

        assert summary == {"passed": 1, "dropped": 3, "total": 4}

        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert {r["reason"] for r in dropped} == {"zero_duration", "dead_silent", "corrupt"}

        for name in ("valid.wav", "empty.wav", "silent.wav", "corrupted.wav"):
            assert (audio_dir / name).exists()
        assert not Path(config["quarantine_dir"]).exists()

    def test_silence_threshold_is_configurable(self, audio_dir, tmp_path):
        # A very high threshold should drop even the "valid" tone as dead_silent.
        config = _config_for(tmp_path, silence_rms_threshold=10.0)
        summary = process(audio_dir, config, dry_run=True)
        assert summary["passed"] == 0

        dropped = {
            Path(r["local_path"]).name: r["reason"] for r in _read_jsonl(Path(config["dropped_log_path"]))
        }
        assert dropped["valid.wav"] == "dead_silent"


class TestUpstreamMetadataJoin:
    """The join that keeps stage0/stage1 metadata alive past stage2's glob.

    Without it, language/genre (stage 10's upload target) and
    channel/source_video_id (stage 8's dedup grouping) die here, because
    this stage globs a directory rather than reading an upstream manifest.
    """

    def _upstream(self, tmp_path: Path, audio_dir: Path, **fields) -> str:
        record = {"local_path": str(audio_dir / "valid.wav"), **fields}
        path = tmp_path / "stage0_manifest.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return str(path)

    def test_fields_are_joined_onto_matching_files(self, audio_dir, tmp_path):
        upstream = self._upstream(
            tmp_path,
            audio_dir,
            language="Tamil",
            genre="news",
            channel="Some Channel",
            source_video_id="abc123",
            sheet_row=2,
        )
        config = _config_for(tmp_path, upstream_manifest_path=upstream)

        process(audio_dir, config, dry_run=True)

        (record,) = _read_jsonl(Path(config["manifest_path"]))
        assert record["language"] == "Tamil"
        assert record["genre"] == "news"
        assert record["channel"] == "Some Channel"
        assert record["sheet_row"] == 2

    def test_join_is_by_stem_so_a_differently_spelled_path_still_matches(self, audio_dir, tmp_path):
        # Stage 0/1 record the path they downloaded to; stage2 resolves its
        # own. Same file, two spellings -- the stem is what ties them.
        upstream_path = tmp_path / "stage0_manifest.jsonl"
        upstream_path.write_text(
            json.dumps({"local_path": "/some/other/prefix/valid.wav", "genre": "drama"}) + "\n",
            encoding="utf-8",
        )
        config = _config_for(tmp_path, upstream_manifest_path=str(upstream_path))

        process(audio_dir, config, dry_run=True)

        (record,) = _read_jsonl(Path(config["manifest_path"]))
        assert record["genre"] == "drama"

    def test_measured_fields_are_never_overridden_by_upstream(self, audio_dir, tmp_path):
        upstream = self._upstream(tmp_path, audio_dir, duration_s=999.0, sample_rate=1, channels=99)
        config = _config_for(tmp_path, upstream_manifest_path=upstream)

        process(audio_dir, config, dry_run=True)

        (record,) = _read_jsonl(Path(config["manifest_path"]))
        assert record["duration_s"] == pytest.approx(1.0)
        assert record["sample_rate"] == SAMPLE_RATE
        assert record["channels"] == 1

    def test_unset_upstream_leaves_behavior_unchanged(self, audio_dir, tmp_path):
        config = _config_for(tmp_path)  # upstream_manifest_path defaults to None

        process(audio_dir, config, dry_run=True)

        (record,) = _read_jsonl(Path(config["manifest_path"]))
        assert set(record) == {"local_path", "duration_s", "sample_rate", "channels", "rms_energy"}

    def test_a_missing_upstream_manifest_is_a_warning_not_a_crash(self, audio_dir, tmp_path):
        config = _config_for(tmp_path, upstream_manifest_path=str(tmp_path / "nope.jsonl"))

        summary = process(audio_dir, config, dry_run=True)

        assert summary["passed"] == 1

    def test_a_file_the_upstream_manifest_doesnt_list_is_dropped(self, audio_dir, tmp_path):
        # A leftover from an earlier download into the same dir (stage 0
        # rerun with tighter limits rewrites its manifest, not the dir).
        # Passed on, it would reach stage 6 with no language and stage 10
        # with no genre -- after stages 3-9 spent their compute on it.
        sf.write(str(audio_dir / "leftover.wav"), _sine(1.0), SAMPLE_RATE)
        upstream = self._upstream(tmp_path, audio_dir, language="Sinhala", genre="drama")
        config = _config_for(tmp_path, upstream_manifest_path=upstream)

        process(audio_dir, config, dry_run=False)

        (record,) = _read_jsonl(Path(config["manifest_path"]))
        assert Path(record["local_path"]).name == "valid.wav"
        dropped = {
            Path(r["local_path"]).name: r["reason"] for r in _read_jsonl(Path(config["dropped_log_path"]))
        }
        assert dropped["leftover.wav"] == "no_upstream_record"
        # Nothing wrong with the audio itself, so it isn't quarantined.
        assert (audio_dir / "leftover.wav").exists()

    def test_unmatched_files_pass_when_the_requirement_is_off(self, audio_dir, tmp_path):
        sf.write(str(audio_dir / "leftover.wav"), _sine(1.0), SAMPLE_RATE)
        upstream = self._upstream(tmp_path, audio_dir, genre="drama")
        config = _config_for(tmp_path, upstream_manifest_path=upstream, require_upstream_record=False)

        summary = process(audio_dir, config, dry_run=True)

        assert summary["passed"] == 2
