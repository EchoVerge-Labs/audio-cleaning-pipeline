"""Tests for process()'s tagging behavior using an in-memory fake quality
backend (no speechmos/onnxruntime required)."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
from pathlib import Path
from typing import Dict, Union

import src.stage9_quality_tag.quality_tag as quality_tag
from src.stage9_quality_tag.quality_tag import DEFAULT_CONFIG, process


class FakeQualityBackend:
    """Stands in for DNSMOS. Takes either a bare OVRL score per path (the
    common case, when a test only cares about `quality_score`) or the full
    `{"ovrl": ..., "bak": ...}` dict the real backend returns."""

    def __init__(self, score_by_path: Dict[str, Union[float, Dict[str, float]]]):
        self._score_by_path = score_by_path

    def score(self, path, sample_rate):
        scores = self._score_by_path[str(path)]
        return scores if isinstance(scores, dict) else {"ovrl": scores}


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage9_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage9_dropped.jsonl"),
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
    def test_keeps_and_tags_clip_with_quality_score(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [{"local_path": str(clip), "source_video_id": "abc123", "matrix_language": "si", "sample_rate": 16000}],
        )
        config = _config_for(tmp_path)
        backend = FakeQualityBackend({str(clip): 3.7})

        summary = process(manifest_path, config, dry_run=False, quality_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        entry = _read_jsonl(Path(config["output_manifest_path"]))[0]
        assert entry["source_video_id"] == "abc123"  # carried forward from stage8
        assert entry["matrix_language"] == "si"
        assert entry["quality_score"] == 3.7

    def test_low_quality_score_is_never_dropped(self, tmp_path):
        # Quality is a tag, never a filter -- see CLAUDE.md.
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeQualityBackend({str(clip): 1.1})

        summary = process(manifest_path, config, dry_run=False, quality_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        entry = _read_jsonl(Path(config["output_manifest_path"]))[0]
        assert entry["quality_score"] == 1.1

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, quality_backend=FakeQualityBackend({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_scoring_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        class FailingBackend:
            def score(self, path, sample_rate):
                raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, quality_backend=FailingBackend())

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "scoring_failed"

    def test_dry_run_still_writes_manifest_and_dropped_log(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeQualityBackend({str(clip): 4.2})

        summary = process(manifest_path, config, dry_run=True, quality_backend=backend)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert Path(config["output_manifest_path"]).exists()

    def test_real_backend_workers_use_spawn_context(self, tmp_path, monkeypatch):
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [])
        config = _config_for(tmp_path)
        spawn_context = multiprocessing.get_context("spawn")
        captured = {}

        def fail_if_parent_loads_backend(*args, **kwargs):
            raise AssertionError("DNSMOS must be initialized in worker processes only")

        class FakeProcessPoolExecutor:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, *args, **kwargs):
                raise AssertionError("empty manifest should not submit work")

        monkeypatch.setattr(quality_tag, "DNSMOSBackend", fail_if_parent_loads_backend)
        monkeypatch.setattr(quality_tag.multiprocessing, "get_context", lambda name: spawn_context)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", FakeProcessPoolExecutor)

        summary = process(manifest_path, config, dry_run=False, quality_backend=None)

        assert summary == {"passed": 0, "dropped": 0, "total": 0}
        assert captured["mp_context"] is spawn_context
        assert captured["initializer"] is quality_tag._init_worker


class TestDNSMOSDetailScores:
    def test_all_four_scores_are_recorded_not_just_ovrl(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)
        backend = FakeQualityBackend(
            {str(clip): {"ovrl": 3.71, "sig": 4.12, "bak": 4.44, "p808": 3.55}}
        )

        process(manifest_path, config, dry_run=False, quality_backend=backend)

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        # quality_score stays OVRL -- the field CLAUDE.md's schema names.
        assert entry["quality_score"] == 3.71
        # bak is the one stage 10 turns into acoustic_condition; scoring
        # is one model pass, so keeping it costs nothing.
        assert entry["dnsmos_bak"] == 4.44
        assert entry["dnsmos_sig"] == 4.12
        assert entry["dnsmos_p808"] == 3.55

    def test_a_backend_that_only_gives_ovrl_still_works(self, tmp_path):
        clip = tmp_path / "clip_000.wav"
        clip.write_bytes(b"fake")
        manifest_path = tmp_path / "manifests" / "stage8_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        process(manifest_path, config, dry_run=False, quality_backend=FakeQualityBackend({str(clip): 3.2}))

        (entry,) = _read_jsonl(Path(config["output_manifest_path"]))
        assert entry["quality_score"] == 3.2
        assert "dnsmos_bak" not in entry
