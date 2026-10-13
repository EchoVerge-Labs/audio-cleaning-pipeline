"""Tests for stage10_publish.process, against in-memory Sheets/Drive fakes.

The invariants worth protecting here are the ordering ones: a row is only
ticked once every clip for it is safely uploaded *and* every clip has its
row in the Pre-Processed tab, and a rerun after a partial failure resumes
rather than duplicating -- in Drive and in the sheet alike.

The headers below are the real spreadsheet's, trimmed to what stage 10
touches, including the asymmetry that matters: YouTube-Tamil still has a
`preprocess_drive_link` column and YouTube-Sinhala no longer does.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.integrations.drive_store import DriveError
from src.integrations.sheets_client import SheetsError
from src.stage10_publish.publish import DEFAULT_CONFIG, clip_folder_name, group_clips, process
from tests.fakes import FakeDriveStore, FakeSheetsClient

# A YouTube-* row: one per video, describing the source.
HEADERS = [
    "source_id",
    "source_url",
    "language",
    "title",
    "channel_name",
    "genre",
    "speaking_style",
    "speaker_count",
    "speaker_gender",
    "acoustic_condition",
    "code_switching",
    "uploaded_date",
    "name_in_drive",
    "preprocess_check",
    "preprocess_drive_link",
]
SOURCE_ROW = [
    "row-uuid-1",
    "https://drive.google.com/file/d/x/view",
    "Tamil",
    "A nice title",
    "Some Channel",
    "news",
    "spontaneous",
    "two",
    "male",
    "studio_clean",
    "tamil-english",
    "46134",
    f"2024-01-02_A-nice-title_Some-Channel.mp3",
    "Pending",
    "",
]

# A Pre-Processed-* row: one per clip. Mirrors the source schema minus
# channel_name and the preprocess bookkeeping, with duration collapsed.
CLIP_HEADERS = [
    "source_id",
    "source_url",
    "language",
    "title",
    "genre",
    "speaking_style",
    "speaker_count",
    "speaker_gender",
    "acoustic_condition",
    "code_switching",
    "duration_minutes",
    "uploaded_date",
    "name_in_drive",
    "size",
    "stored_date",
]

RAW_STEM = "2024-01-02_A-nice-title_Some-Channel"
# What the default template produces for the clips below: the readable
# stem plus the first 8 characters of their Drive-id source_video_id.
FOLDER_NAME = f"{RAW_STEM}_abc12345"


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
        {
            "YouTube-Tamil": [HEADERS, list(SOURCE_ROW)],
            # The real tabs ship with a mostly-blank placeholder row; it's
            # here because its empty key must not be mistaken for a clip
            # that was already written.
            "Pre-Processed-Tamil": [CLIP_HEADERS, ["", "", "Tamil", "", "news"] + [""] * 10],
            "Pre-Processed-Sinhala": [CLIP_HEADERS],
        }
    )


def _clip_rows(sheets, tab: str = "Pre-Processed-Tamil") -> list:
    """The rows this run appended to `tab`, as {header: value} dicts."""
    return [row for appended_tab, row in sheets.appends if appended_tab == tab]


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
        "duration_s": 12.0,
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

    assert summary == {
        "passed": 1,
        "dropped": 0,
        "total": 1,
        "clips_uploaded": 2,
        "clip_rows_written": 2,
    }

    (published,) = _records(config["output_manifest_path"])
    assert drive.path_of(published["drive_folder_id"]) == f"Pre Processed Data/Tamil/news/{FOLDER_NAME}"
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
    assert drive.path_of(published["drive_folder_id"]) == f"Pre Processed Data/Tamil/drama/{FOLDER_NAME}"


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
    assert clip_folder_name(group, "{raw_stem}_{short_id}") == "2024_T_C_abcd"
    # A template that would produce a path separator is sanitized, not
    # allowed to nest folders it didn't mean to.
    assert "/" not in clip_folder_name(group, "{raw_stem}/{source_video_id}")


def test_default_folder_name_keeps_same_titled_videos_apart():
    """Two episodes sharing a title must not share a folder: stage 10
    reuses a folder by name, so the second video's clips would land in the
    first video's folder."""
    template = DEFAULT_CONFIG["clip_folder_name_template"]
    groups = group_clips(
        [
            {"local_path": "a.wav", "source_video_id": "1aBcDeFgHiJk", "raw_stem": "2025-04-08_Press-Briefing_Ada-Derana"},
            {"local_path": "b.wav", "source_video_id": "2zYxWvUtSrQp", "raw_stem": "2025-04-08_Press-Briefing_Ada-Derana"},
        ]
    )
    names = {clip_folder_name(group, template) for group in groups.values()}
    assert len(names) == 2
    assert all(name.startswith("2025-04-08_Press-Briefing_Ada-Derana_") for name in names)


# -- the per-clip half of the writeback --------------------------------


def test_one_pre_processed_row_per_clip_inheriting_the_source_row(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav"), _clip(tmp_path, "abc_001.wav")]
    )
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    # One video row ticked, two clip rows -- the whole reason the two tabs
    # exist separately. The tab's blank placeholder row is left alone.
    assert summary["clip_rows_written"] == 2
    rows = _clip_rows(sheets)
    assert len(rows) == 2

    for row in rows:
        # Descriptions of the source, true of every clip cut from it.
        assert row["source_id"] == "row-uuid-1"
        assert row["title"] == "A nice title"
        assert row["genre"] == "news"
        assert row["speaking_style"] == "spontaneous"
        assert row["speaker_count"] == "two"
        assert row["speaker_gender"] == "male"
        assert row["uploaded_date"] == "46134"

    # Told apart by the clip filename, not by source_id.
    assert {row["name_in_drive"] for row in rows} == {"abc_000.wav", "abc_001.wav"}


def test_clip_row_carries_what_this_run_measured(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path,
        [_clip(tmp_path, "abc_000.wav", duration_s=12.0, matrix_language="ta", embedded_languages=[])],
    )
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (row,) = _clip_rows(sheets)
    # The clip's own Drive link, not the video's -- the video's is on the
    # YouTube-Tamil row and would be the wrong thing to repeat here.
    published = _records(config["output_manifest_path"])[0]
    clip_item = next(
        item for item in drive.list_children(published["drive_folder_id"]) if item.name == "abc_000.wav"
    )
    assert row["source_url"] == clip_item.web_view_link
    assert row["duration_minutes"] == 0.2  # 12s
    assert row["size"] == len(b"clip-audio")
    assert row["stored_date"]
    # Stage 6 found no embedded language, so the clip's own answer -- a
    # negative one, in the tab's own spelling -- wins over the source
    # row's "tamil-english".
    assert row["code_switching"] == "no_code_switching"


def test_clip_keeps_the_source_row_tags_when_stage6_did_not_run(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (row,) = _clip_rows(sheets)
    assert row["code_switching"] == "tamil-english"  # inherited, not blanked


def test_clip_rows_are_not_duplicated_on_rerun(tmp_path, drive, sheets):
    manifest = _write_manifest(
        tmp_path, [_clip(tmp_path, "abc_000.wav"), _clip(tmp_path, "abc_001.wav")]
    )
    config = _config(tmp_path)

    first = process(manifest, config, drive_store=drive, sheets_client=sheets)
    second = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert first["clip_rows_written"] == 2
    assert second["clip_rows_written"] == 0
    assert len(_clip_rows(sheets)) == 2


def test_row_is_not_ticked_when_the_clip_rows_fail_to_append(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path)

    def boom(table, rows):
        raise SheetsError("simulated append failure")

    sheets.append_rows = boom

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    # The clips are in Drive, so the group passed -- but the row stays
    # pending, because the corpus doesn't yet list its clips.
    assert summary["passed"] == 1
    assert sheets.updates == []
    (published,) = _records(config["output_manifest_path"])
    assert published["sheet_updated"] is False
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "sheet_update_failed"


def test_tick_works_on_a_tab_with_no_preprocess_drive_link_column(tmp_path, drive):
    # YouTube-Sinhala's shape: the column was removed once the per-clip
    # links moved to the Pre-Processed rows.
    headers = [h for h in HEADERS if h != "preprocess_drive_link"]
    row = [v for h, v in zip(HEADERS, SOURCE_ROW) if h != "preprocess_drive_link"]
    row[headers.index("language")] = "Sinhala"
    sheets = FakeSheetsClient(
        {"YouTube-Sinhala": [headers, row], "Pre-Processed-Sinhala": [CLIP_HEADERS]}
    )
    manifest = _write_manifest(
        tmp_path,
        [_clip(tmp_path, "abc_000.wav", language="Sinhala", sheet_tab="YouTube-Sinhala")],
    )
    config = _config(tmp_path)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 1
    (tab, row_number, updates) = sheets.updates[0]
    assert (tab, row_number) == ("YouTube-Sinhala", 2)
    assert updates == {"preprocess_check": DEFAULT_CONFIG["done_value"]}
    assert len(_clip_rows(sheets, "Pre-Processed-Sinhala")) == 1


def test_language_without_a_clip_tab_still_publishes_and_ticks(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path, clip_sheet_tabs={})

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    # A config gap is not a reason to withhold a finished upload.
    assert summary["clips_uploaded"] == 1
    assert summary["clip_rows_written"] == 0
    assert sheets.updates[0][0] == "YouTube-Tamil"
    assert sheets.appends == []


def test_update_clip_sheet_off_leaves_the_pre_processed_tab_alone(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path, update_clip_sheet=False)

    summary = process(manifest, config, drive_store=drive, sheets_client=sheets)

    assert summary["clip_rows_written"] == 0
    assert sheets.appends == []
    assert sheets.updates[0][2]["preprocess_check"] == DEFAULT_CONFIG["done_value"]


def test_stage5_7_9_measurements_reach_the_clip_row(tmp_path, drive, sheets):
    # A record shaped like one that came through the whole pipeline with
    # stage 5's gender/music, stage 7's speaker count and stage 9's DNSMOS
    # detail on it. None of this needs an LLM -- every value is already
    # computed by a model the pipeline runs anyway.
    manifest = _write_manifest(
        tmp_path,
        [
            _clip(
                tmp_path,
                "abc_000.wav",
                male_speech_s=1.0,
                female_speech_s=9.0,
                music_ratio=0.01,
                speaker_count=3,
                dnsmos_bak=4.3,
            )
        ],
    )
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (row,) = _clip_rows(sheets)
    assert row["speaker_gender"] == "female"
    assert row["speaker_count"] == "multiple"
    assert row["acoustic_condition"] == "studio_clean"


def test_a_run_without_those_stages_inherits_instead_of_blanking(tmp_path, drive, sheets):
    manifest = _write_manifest(tmp_path, [_clip(tmp_path, "abc_000.wav")])
    config = _config(tmp_path)

    process(manifest, config, drive_store=drive, sheets_client=sheets)

    (row,) = _clip_rows(sheets)
    # The source row's answers survive -- never overwritten with a blank.
    assert row["speaker_count"] == "two"
    assert row["speaker_gender"] == "male"
    assert row["speaking_style"] == "spontaneous"
