"""Tests for the cleanup asset's pure file-selection logic.

The asset itself deletes audio, so the part worth pinning down is which
paths it decides to delete: only files belonging to videos stage 10
confirmed uploaded, and never a manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.orchestration.assets import _batch_files_to_remove, _published_video_ids


def _write(path: Path, records: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_published_ids_come_only_from_groups_that_passed(tmp_path):
    manifest = _write(
        tmp_path / "stage10.jsonl",
        [{"source_video_id": "aaa", "clips_uploaded": 3}, {"source_video_id": "bbb", "clips_uploaded": 1}],
    )
    assert _published_video_ids(manifest) == {"aaa", "bbb"}


def test_no_manifest_means_nothing_is_published(tmp_path):
    assert _published_video_ids(tmp_path / "missing.jsonl") == set()


def test_only_published_videos_files_are_selected(tmp_path):
    stage0 = _write(
        tmp_path / "stage0.jsonl",
        [
            {"source_video_id": "aaa", "local_path": "/raw/aaa.mp3"},
            {"source_video_id": "zzz", "local_path": "/raw/zzz.mp3"},
        ],
    )
    stage9 = _write(
        tmp_path / "stage9.jsonl",
        [
            {"source_video_id": "aaa", "local_path": "/clips/aaa_000.wav", "parent_local_path": "/norm/aaa.wav"},
            {"source_video_id": "aaa", "local_path": "/clips/aaa_001.wav", "parent_local_path": "/norm/aaa.wav"},
            # zzz was dropped by stage 10 -- redoing its work would cost a
            # download plus a full VAD/langid/diarization pass.
            {"source_video_id": "zzz", "local_path": "/clips/zzz_000.wav", "parent_local_path": "/norm/zzz.wav"},
        ],
    )

    paths = [str(p) for p in _batch_files_to_remove({"aaa"}, stage0, stage9)]

    assert not any("zzz" in p for p in paths)
    # All three generations of the published video's audio, and the shared
    # parent listed once rather than once per clip.
    assert len(paths) == 4
    assert sum(1 for p in paths if "norm" in p) == 1
