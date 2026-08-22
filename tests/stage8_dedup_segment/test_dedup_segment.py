"""Tests for process()'s dedup/grouping behavior using a fake fingerprint
function (no real audio/FFT required -- fingerprint.py is tested
separately in test_fingerprint.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.stage8_dedup_segment.dedup_segment import DEFAULT_CONFIG, process


class FakeFingerprintFn:
    def __init__(self, fingerprint_by_path: Dict[str, List[int]]):
        self._fingerprint_by_path = fingerprint_by_path

    def __call__(self, path):
        return list(self._fingerprint_by_path[str(path)])


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "output_manifest_path": str(tmp_path / "manifests" / "stage8_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage8_dropped.jsonl"),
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


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake")


class TestProcess:
    def test_identical_fingerprint_same_group_second_is_dropped(self, tmp_path):
        clip_a = tmp_path / "a.wav"
        clip_b = tmp_path / "b.wav"
        _touch(clip_a)
        _touch(clip_b)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(clip_a), "channel": "Some Channel"},
                {"local_path": str(clip_b), "channel": "Some Channel"},
            ],
        )
        config = _config_for(tmp_path)
        fingerprint_fn = FakeFingerprintFn({str(clip_a): [0b1111, 0b1111], str(clip_b): [0b1111, 0b1111]})

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=fingerprint_fn)

        assert summary == {"passed": 1, "dropped": 1, "total": 2}
        kept = _read_jsonl(Path(config["output_manifest_path"]))
        assert len(kept) == 1
        assert kept[0]["local_path"] == str(clip_a)
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "duplicate_segment"
        assert dropped[0]["duplicate_of"] == str(clip_a)

    def test_identical_fingerprint_different_group_both_kept(self, tmp_path):
        clip_a = tmp_path / "a.wav"
        clip_b = tmp_path / "b.wav"
        _touch(clip_a)
        _touch(clip_b)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(clip_a), "channel": "Channel A"},
                {"local_path": str(clip_b), "channel": "Channel B"},
            ],
        )
        config = _config_for(tmp_path)
        fingerprint_fn = FakeFingerprintFn({str(clip_a): [0b1111, 0b1111], str(clip_b): [0b1111, 0b1111]})

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=fingerprint_fn)

        assert summary == {"passed": 2, "dropped": 0, "total": 2}

    def test_group_by_field_none_compares_across_whole_corpus(self, tmp_path):
        clip_a = tmp_path / "a.wav"
        clip_b = tmp_path / "b.wav"
        _touch(clip_a)
        _touch(clip_b)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(clip_a), "channel": "Channel A"},
                {"local_path": str(clip_b), "channel": "Channel B"},
            ],
        )
        config = _config_for(tmp_path, group_by_field=None)
        fingerprint_fn = FakeFingerprintFn({str(clip_a): [0b1111, 0b1111], str(clip_b): [0b1111, 0b1111]})

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=fingerprint_fn)

        assert summary == {"passed": 1, "dropped": 1, "total": 2}

    def test_dissimilar_fingerprints_below_threshold_both_kept(self, tmp_path):
        clip_a = tmp_path / "a.wav"
        clip_b = tmp_path / "b.wav"
        _touch(clip_a)
        _touch(clip_b)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(clip_a), "channel": "Some Channel"},
                {"local_path": str(clip_b), "channel": "Some Channel"},
            ],
        )
        config = _config_for(tmp_path, similarity_threshold=0.95)
        # DEFAULT_CONFIG's num_bands=33 -> 32 bits/frame. 0xFFFF0000 has 16
        # of those 32 bits set, so similarity vs. an all-zero fingerprint
        # is 1 - 16/32 = 0.5, well below the 0.95 threshold.
        fingerprint_fn = FakeFingerprintFn({str(clip_a): [0xFFFF0000], str(clip_b): [0]})

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=fingerprint_fn)

        assert summary == {"passed": 2, "dropped": 0, "total": 2}

    def test_missing_file_is_dropped(self, tmp_path):
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(tmp_path / "does_not_exist.wav")}])
        config = _config_for(tmp_path)

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=FakeFingerprintFn({}))

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "missing_file"

    def test_fingerprinting_failure_is_dropped(self, tmp_path):
        clip = tmp_path / "a.wav"
        _touch(clip)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(manifest_path, [{"local_path": str(clip)}])
        config = _config_for(tmp_path)

        def failing_fn(path):
            raise RuntimeError("boom")

        summary = process(manifest_path, config, dry_run=False, fingerprint_fn=failing_fn)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "fingerprinting_failed"

    def test_dry_run_still_writes_manifest_and_dropped_log(self, tmp_path):
        clip_a = tmp_path / "a.wav"
        clip_b = tmp_path / "b.wav"
        _touch(clip_a)
        _touch(clip_b)
        manifest_path = tmp_path / "manifests" / "stage7_manifest.jsonl"
        _write_manifest(
            manifest_path,
            [
                {"local_path": str(clip_a), "channel": "Some Channel"},
                {"local_path": str(clip_b), "channel": "Some Channel"},
            ],
        )
        config = _config_for(tmp_path)
        fingerprint_fn = FakeFingerprintFn({str(clip_a): [0b1111], str(clip_b): [0b1111]})

        summary = process(manifest_path, config, dry_run=True, fingerprint_fn=fingerprint_fn)

        assert summary == {"passed": 1, "dropped": 1, "total": 2}
        assert Path(config["output_manifest_path"]).exists()
        assert Path(config["dropped_log_path"]).exists()
