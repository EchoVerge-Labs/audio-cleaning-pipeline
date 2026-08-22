"""Tests for stage10_publish.process, against in-memory Sheets/Drive fakes.

The invariants worth protecting here are the ordering ones: a row is only
ticked once every clip for it is safely uploaded, and a rerun after a
partial failure resumes rather than duplicating.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.integrations.drive_store import DriveError
from src.stage10_publish.publish import DEFAULT_CONFIG, clip_folder_name, group_clips, process
from tests.fakes import FakeDriveStore, FakeSheetsClient

HEADERS = ["source_url", "language", "genre", "name_in_drive", "preprocess_check", "preprocess_drive_link"]

RAW_STEM = "2024-01-02_A-nice-title_Some-Channel"


@pytest.fixture
def drive():
    store = FakeDriveStore()
    preprocessed = store.add_folder("Pre Processed Data")
    for language in ("Sinhala", "Tamil"):
        language_folder = store.add_folder(language, preprocessed.id)
        for genre in ("news", "drama"):
            store.add_folder(genre, language_folder.id)
    return store


@pytest.fixture
def sheets():
    return FakeSheetsClient(
        {"YouTube-Tamil": [HEADERS, ["https://drive.google.com/file/d/x/view", "Tamil", "news", "", "", ""]]}
    )


def _clip(tmp_path: Path, name: str, **overrides) -> dict:
    path = tmp_path / "clips" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"clip-audio")
    record = {
        "local_path": str(path),
        "source_video_id": "abc1234567890def",
        "language": "Tamil",
        "genre": "news",
        "raw_stem": RAW_STEM,
        "sheet_tab": "YouTube-Tamil",
        "sheet_row": 2,
        "quality_score": 3.9,
    }
    record.update(overrides)
    return record


def _write_manifest(tmp_path: Path, records: list) -> Path:
    path = tmp_path / "stage9_manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _config(tmp_path: Path, **overrides):
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "spreadsheet_id": "sheet-id",
            "drive_root_folder_id": "root",
            "output_manifest_path": str(tmp_path / "stage10_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "stage10_dropped.jsonl"),
            "sidecar_dir": str(tmp_path / "sidecars"),
        }
    )
    config.update(overrides)
    return config


def _records(path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_uploads_clips_into_the_language_genre_folder_and_ticks_the_row(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav"), _clip(tmp_path, "abc_001.wav")]
    )
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary == {"passed": 1, "dropped": 0, "total": 1, "clips_uploaded": 2}

    (published,) = _records(config["output_manifest_path"])
    assert drive.path_of(published["drive_folder_id"]) == f"Pre Processed Data/Tamil/news/{RAW_STEM}"
    assert drive.names_in(published["drive_folder_id"]) == {"abc_000.wav", "abc_001.wav", "clips.jsonl"}

    (tab, row_number, updates) = sheets.updates[0]
    assert (tab, row_number) == ("YouTube-Tamil", 2)
    assert updates["preprocess_check"] is True
    assert updates["preprocess_drive_link"] == published["drive_folder_url"]
    assert published["sheet_updated"] is True


def test_uses_the_genre_folder_id_stage0_already_resolved(tmp_path, drive, sheets):
    genre_folder = drive.find_folder(
        "drama", drive.find_folder("Tamil", drive.find_folder("Pre Processed Data", "root").id).id
    )
    # Language/genre cells say "news", but stage0's resolved id says drama:
    # the id wins, because it's what stage0 actually validated against Drive.
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav", genre_folder_id=genre_folder.id)]
    )
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (published,) = _records(config["output_manifest_path"])
    assert drive.path_of(published["drive_folder_id"]) == f"Pre Processed Data/Tamil/drama/{RAW_STEM}"


def test_row_is_not_ticked_when_an_upload_fails(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path)

    def boom(local_path, name, parent_id):
        raise DriveError("simulated upload failure")

    drive.upload_file = boom

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 0
    assert summary["dropped"] == 1
    # The whole point: a half-published video stays visibly pending.
    assert sheets.updates == []
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "upload_failed"


def test_rerun_resumes_instead_of_duplicating(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav"), _clip(tmp_path, "abc_001.wav")]
    )
    config = _config(tmp_path)

    first = process(manifest, config, drive_store=drive, sheets_client=sheets)
    second = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert first["clips_uploaded"] == 2
    assert second["clips_uploaded"] == 0  # everything was already there
    (published,) = _records(config["output_manifest_path"])
    assert drive.names_in(published["drive_folder_id"]) == {"abc_000.wav", "abc_001.wav", "clips.jsonl"}


def test_clips_without_language_or_genre_are_dropped_not_guessed(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav", language="", genre="", sheet_tab="", sheet_row=None)]
    )
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 0
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "missing_sheet_metadata"
    assert drive.uploaded == []


def test_unknown_genre_does_not_create_a_stray_folder(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav", genre="sports")])
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["dropped"] == 1
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "unknown_genre"
    language_folder = drive.find_folder("Tamil", drive.find_folder("Pre Processed Data", "root").id)
    assert drive.names_in(language_folder.id) == {"news", "drama"}


def test_create_missing_genre_folders_opts_in(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav", genre="sports")])
    config = _config(tmp_path, create_missing_genre_folders=True)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 1
    language_folder = drive.find_folder("Tamil", drive.find_folder("Pre Processed Data", "root").id)
    assert "sports" in drive.names_in(language_folder.id)


def test_sidecar_carries_the_stage_tags_into_drive(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav", matrix_language="ta", code_mix=True)])
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (published,) = _records(config["output_manifest_path"])
    sidecar_id = next(
        item.id for item in drive.list_children(published["drive_folder_id"]) if item.name == "clips.jsonl"
    )
    (payload,) = [json.loads(line) for line in drive.contents[sidecar_id].decode().splitlines() if line.strip()]
    assert payload["matrix_language"] == "ta"
    assert payload["code_mix"] is True
    assert payload["quality_score"] == 3.9
    assert payload["clip_filename"] == "abc_000.wav"


def test_dry_run_touches_neither_drive_nor_the_sheet(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path)

    summary = process(manifest, config, dry_run=True, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 1
    assert drive.uploaded == []
    assert sheets.updates == []


def test_no_sheet_update_still_publishes(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path, update_sheet=False)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["clips_uploaded"] == 1
    assert sheets.updates == []
    (published,) = _records(config["output_manifest_path"])
    assert published["sheet_updated"] is False


def test_missing_clip_file_is_reported_not_silently_skipped(tmp_path, drive, sheets):
    record = _clip(tmp_path, "abc_000.wav")
    Path(record["local_path"]).unlink()
    manifest = _write_manifest(tmp_path, [record])
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["dropped"] == 1
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "missing_clip_file"
    assert sheets.updates == []


def test_clips_group_by_source_video(tmp_path):
    records = [
        _clip(tmp_path, "a_000.wav"),
        _clip(tmp_path, "a_001.wav"),
        _clip(tmp_path, "b_000.wav", source_video_id="99998888", sheet_row=3),
    ]
    groups = group_clips(records)
    assert len(groups) == 2
    assert [len(g.records) for g in groups.values()] == [2, 1]


def test_clip_folder_name_template():
    (group,) = group_clips([{"local_path": "x.wav", "source_video_id": "abcd", "raw_stem": "2024_T_C"}]).values()
    assert clip_folder_name(group, "{raw_stem}") == "2024_T_C"
    assert clip_folder_name(group, "{source_video_id}") == "abcd"
    # A template that would produce a path separator is sanitized, not
    # allowed to nest folders it didn't mean to.
    assert "/" not in clip_folder_name(group, "{raw_stem}/{source_video_id}")
