"""Tests for the pure row-building half of stage 10.

`publish.py`'s tests cover the ordering invariants end to end; these cover
the column mapping itself, which is where a quiet mistake would be worst:
a clip row that looks plausible but carries the wrong video's metadata is
much harder to notice than an upload that fails outright.
"""

from __future__ import annotations

from src.integrations.drive_store import DriveItem
from src.integrations.sheets_client import build_table, resolve_columns
from src.stage10_publish.clip_rows import (
    DEFAULT_CLIP_COLUMNS,
    DEFAULT_LANGUAGE_CODE_NAMES,
    build_clip_row,
    derive_code_switching,
    existing_row_keys,
    new_rows,
    resolve_clip_tab,
    row_keys,
)

SOURCE_HEADERS = ["source_id", "language", "title", "genre", "speaker_count", "code_switching", "uploaded_date"]
CLIP_HEADERS = SOURCE_HEADERS + ["source_url", "duration_minutes", "name_in_drive", "size", "stored_date"]


def _tables():
    source = build_table("YouTube-Tamil", [SOURCE_HEADERS, ["u-1", "Tamil", "A title", "news", "two", "tamil", "46134"]])
    clips = build_table("Pre-Processed-Tamil", [CLIP_HEADERS])
    return (
        source.rows[0],
        resolve_columns(clips, DEFAULT_CLIP_COLUMNS, ()),
        resolve_columns(source, DEFAULT_CLIP_COLUMNS, ()),
    )


def test_derive_code_switching_renders_stage6_tags_in_the_sheets_spelling():
    record = {"matrix_language": "si", "embedded_languages": ["en"]}
    assert derive_code_switching(record, DEFAULT_LANGUAGE_CODE_NAMES) == "sinhala-english"


def test_derive_code_switching_is_blank_when_stage6_did_not_tag():
    # Blank is the signal to keep the source row's answer rather than
    # overwrite it with a guess.
    assert derive_code_switching({}, DEFAULT_LANGUAGE_CODE_NAMES) == ""


def test_derive_code_switching_keeps_an_unmapped_code_rather_than_dropping_it():
    record = {"matrix_language": "ta", "embedded_languages": ["en", "zz"]}
    assert derive_code_switching(record, DEFAULT_LANGUAGE_CODE_NAMES) == "tamil-english-zz"


def test_derive_code_switching_does_not_repeat_the_matrix_language():
    record = {"matrix_language": "ta", "embedded_languages": ["ta", "en"]}
    assert derive_code_switching(record, DEFAULT_LANGUAGE_CODE_NAMES) == "tamil-english"


def test_build_clip_row_inherits_the_source_and_overrides_what_was_measured(tmp_path):
    parent_row, clip_resolved, parent_resolved = _tables()
    clip_path = tmp_path / "vid_000.wav"
    clip_path.write_bytes(b"1234567890")

    row = build_clip_row(
        record={"local_path": str(clip_path), "duration_s": 30.0, "matrix_language": "ta", "embedded_languages": ["en"]},
        parent_row=parent_row,
        clip_resolved=clip_resolved,
        parent_resolved=parent_resolved,
        drive_item=DriveItem(id="clip-id", name="vid_000.wav", web_view_link="https://drive/clip"),
        config={},
        stored_date="2026-08-22 10:00:00",
    )

    assert row["source_id"] == "u-1"  # the video's id, shared by its clips
    assert row["title"] == "A title"
    assert row["speaker_count"] == "two"  # not measurable, so inherited
    assert row["source_url"] == "https://drive/clip"  # the clip's, not the video's
    assert row["name_in_drive"] == "vid_000.wav"
    assert row["duration_minutes"] == 0.5
    assert row["size"] == 10
    assert row["stored_date"] == "2026-08-22 10:00:00"
    assert row["code_switching"] == "tamil-english"  # derived beats inherited


def test_build_clip_row_skips_columns_the_clip_tab_does_not_have(tmp_path):
    parent_row, _, parent_resolved = _tables()
    narrow = build_table("Pre-Processed-Tamil", [["name_in_drive", "duration_minutes"]])
    clip_resolved = resolve_columns(narrow, DEFAULT_CLIP_COLUMNS, ())

    row = build_clip_row(
        record={"local_path": str(tmp_path / "vid_000.wav"), "duration_s": 60.0},
        parent_row=parent_row,
        clip_resolved=clip_resolved,
        parent_resolved=parent_resolved,
        drive_item=None,
        config={},
    )

    # Adding columns to the corpus sheet is the user's call, not this
    # stage's -- so anything with no column is simply not written.
    assert row == {"name_in_drive": "vid_000.wav", "duration_minutes": 1.0}


def test_existing_row_keys_ignores_the_blank_placeholder_row():
    table = build_table("Pre-Processed-Tamil", [["name_in_drive"], [""], ["a_000.wav"]])
    # Treating the placeholder's empty key as "already written" would
    # swallow a real clip.
    assert existing_row_keys(table, "name_in_drive") == {"a_000.wav"}


def test_new_rows_filters_what_is_already_there_and_dedups_within_a_batch():
    seen = {"a_000.wav"}
    rows = [
        {"name_in_drive": "a_000.wav"},
        {"name_in_drive": "a_001.wav"},
        {"name_in_drive": "a_001.wav"},
    ]
    assert new_rows(rows, "name_in_drive", seen) == [{"name_in_drive": "a_001.wav"}]
    # Untouched: a key is written once the append succeeds, not once it's
    # queued, so a failed append doesn't make this run skip the retry.
    assert seen == {"a_000.wav"}
    assert row_keys(new_rows(rows, "name_in_drive", seen), "name_in_drive") == {"a_001.wav"}


def test_resolve_clip_tab_matches_a_language_leniently():
    tabs = {"sinhala": "Pre-Processed-Sinhala", "Tamil": "Pre-Processed-Tamil"}
    assert resolve_clip_tab("Sinhala", tabs) == "Pre-Processed-Sinhala"
    assert resolve_clip_tab("Tamil", tabs) == "Pre-Processed-Tamil"
    assert resolve_clip_tab("English", tabs) == ""
    assert resolve_clip_tab("", tabs) == ""
