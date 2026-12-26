"""Tests for stage1_dedup_video.process, using an in-memory fake Drive client
(no real Google Drive access, no gdrive extra required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Set

import pytest

from src.stage1_dedup_video.dedup_video import DEFAULT_CONFIG, process
from src.stage1_dedup_video.drive_client import DriveError, DriveFile


class FakeDriveClient:
    def __init__(self, files: List[DriveFile], fail_ids: Optional[Set[str]] = None):
        self._files = files
        self._fail_ids = fail_ids or set()
        self.downloaded: dict[str, Path] = {}

    def list_audio_files(self, folder_id, extensions, recursive):
        exts = {e.lower() for e in extensions}
        return [f for f in self._files if Path(f.name).suffix.lower() in exts]

    def download_file(self, file_id: str, dest_path: Path) -> None:
        if file_id in self._fail_ids:
            raise DriveError(f"simulated failure for {file_id}")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"fake-audio-bytes")
        self.downloaded[file_id] = dest_path


def _config_for(tmp_path: Path, **overrides) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "drive_folder_url": "https://drive.google.com/drive/folders/abc123",
            "output_dir": str(tmp_path / "raw" / "stage1"),
            "manifest_path": str(tmp_path / "manifests" / "stage1_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "logs" / "stage1_dropped.jsonl"),
        }
    )
    config.update(overrides)
    return config


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


class TestProcess:
    def test_dedups_reuploads_and_downloads_survivor(self, tmp_path):
        files = [
            DriveFile(id="f1", name="2021-04-30_How-to-improve-your-business_Business-Advisor.mp3", size=100),
            # Same channel+title (punctuation/case differ), different upload date -> reupload.
            DriveFile(id="f2", name="2022-06-01_How-To-Improve-Your-Business!_Business-Advisor.mp3", size=100),
        ]
        client = FakeDriveClient(files)
        config = _config_for(tmp_path)

        summary = process(config, dry_run=False, drive_client=client)

        assert summary == {"passed": 1, "dropped": 1, "total": 2}
        assert list(client.downloaded.keys()) == ["f1"]

        manifest = _read_jsonl(Path(config["manifest_path"]))
        assert len(manifest) == 1
        entry = manifest[0]
        assert entry["drive_file_id"] == "f1"
        assert entry["channel"] == "Business Advisor"
        assert Path(entry["local_path"]).exists()
        assert Path(entry["local_path"]).read_bytes() == b"fake-audio-bytes"

        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert len(dropped) == 1
        assert dropped[0]["reason"] == "duplicate_video"
        assert dropped[0]["drive_file_id"] == "f2"
        assert dropped[0]["duplicate_of"] == files[0].name

    def test_unparseable_filename_is_dropped_and_not_downloaded(self, tmp_path):
        files = [DriveFile(id="f1", name="NoUnderscoresHere.mp3", size=10)]
        client = FakeDriveClient(files)
        config = _config_for(tmp_path)

        summary = process(config, dry_run=False, drive_client=client)

        assert summary == {"passed": 0, "dropped": 1, "total": 1}
        assert client.downloaded == {}

        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "unparseable_filename"

    def test_download_failure_falls_back_to_next_duplicate(self, tmp_path):
        files = [
            DriveFile(id="f1", name="2021-04-30_How-to-improve-your-business_Business-Advisor.mp3", size=100),
            DriveFile(id="f2", name="2022-06-01_How-to-improve-your-business_Business-Advisor.mp3", size=100),
        ]
        client = FakeDriveClient(files, fail_ids={"f1"})
        config = _config_for(tmp_path)

        summary = process(config, dry_run=False, drive_client=client)

        assert summary == {"passed": 1, "dropped": 1, "total": 2}

        manifest = _read_jsonl(Path(config["manifest_path"]))
        assert len(manifest) == 1
        assert manifest[0]["drive_file_id"] == "f2"

        dropped = _read_jsonl(Path(config["dropped_log_path"]))
        assert dropped[0]["reason"] == "download_failed"
        assert dropped[0]["drive_file_id"] == "f1"

    def test_dry_run_skips_download(self, tmp_path):
        files = [DriveFile(id="f1", name="2021-04-30_How-to-improve-your-business_Business-Advisor.mp3", size=100)]
        client = FakeDriveClient(files)
        config = _config_for(tmp_path)

        summary = process(config, dry_run=True, drive_client=client)

        assert summary == {"passed": 1, "dropped": 0, "total": 1}
        assert client.downloaded == {}
        assert not Path(config["output_dir"]).exists()

        manifest = _read_jsonl(Path(config["manifest_path"]))
        assert len(manifest) == 1
        assert not Path(manifest[0]["local_path"]).exists()

    def test_manifest_record_fields_and_default_license(self, tmp_path):
        files = [DriveFile(id="f1", name="2021-04-30_How-to-improve-your-business_Business-Advisor.mp3", size=100)]
        client = FakeDriveClient(files)
        config = _config_for(tmp_path, default_license="cc-by")

        process(config, dry_run=False, drive_client=client)

        entry = _read_jsonl(Path(config["manifest_path"]))[0]
        assert entry.keys() == {
            "local_path",
            "source_video_id",
            "channel",
            "title",
            "upload_date",
            "license",
            "drive_file_id",
        }
        # The Drive file id, not the channel+title hash -- that one can
        # collide for different videos and is only used to spot reuploads.
        assert entry["source_video_id"] == "f1"
        assert Path(entry["local_path"]).name == "f1.mp3"
        assert entry["title"] == "How to improve your business"
        assert entry["upload_date"] == "2021-04-30"
        assert entry["license"] == "cc-by"

    def test_extensions_filter_non_audio_files(self, tmp_path):
        files = [
            DriveFile(id="f1", name="2021-04-30_A-Title_A-Channel.mp3", size=100),
            DriveFile(id="f2", name="2021-04-30_A-Title_A-Channel.pdf", size=100),
        ]
        client = FakeDriveClient(files)
        config = _config_for(tmp_path)

        summary = process(config, dry_run=False, drive_client=client)

        assert summary["total"] == 1
        assert summary["passed"] == 1
