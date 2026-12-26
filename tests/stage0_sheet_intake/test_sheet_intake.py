"""Tests for stage0_sheet_intake.process, against in-memory Sheets/Drive
fakes (no real Google access, no gdrive extra required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.integrations.sheets_client import SheetsError
from src.stage0_sheet_intake.sheet_intake import (
    DEFAULT_CONFIG,
    RowError,
    count_pending_rows,
    parse_row_selector,
    process,
    resolve_language,
)
from tests.fakes import FakeDriveStore, FakeSheetsClient

HEADERS = [
    "source_id",
    "source_url",
    "language",
    "title",
    "channel_name",
    "genre",
    "name_in_drive",
    "preprocess_check",
    "preprocess_drive_link",
]


def _row(url, language="Tamil", genre="news", name="2024-01-02_A-nice-title_Some-Channel.mp3", check=""):
    return ["", url, language, "", "", genre, name, check, ""]


@pytest.fixture
def drive():
    """A fake Drive holding Pre Processed Data/{Sinhala,Tamil}/{news,drama}
    plus one raw upload to download."""
    store = FakeDriveStore()
    preprocessed = store.add_folder("Pre Processed Data")
    for language in ("Sinhala", "Tamil"):
        language_folder = store.add_folder(language, preprocessed.id)
        for genre in ("news", "drama"):
            store.add_folder(genre, language_folder.id)
    store.raw = store.add_file("2024-01-02_A-nice-title_Some-Channel.mp3", store.root_id, b"raw-audio")
    return store


def _config(tmp_path: Path, **overrides):
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "spreadsheet_id": "sheet-id",
            "drive_root_folder_id": "root",
            "output_dir": str(tmp_path / "raw"),
            "manifest_path": str(tmp_path / "stage0_manifest.jsonl"),
            "dropped_log_path": str(tmp_path / "stage0_dropped.jsonl"),
        }
    )
    config.update(overrides)
    return config


def _records(path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_downloads_pending_rows_and_stamps_language_and_genre(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row(url)]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary == {"passed": 1, "dropped": 0, "total": 1}
    (record,) = _records(config["manifest_path"])
    assert record["language"] == "Tamil"
    assert record["genre"] == "news"
    assert record["sheet_tab"] == "YouTube-Tamil"
    assert record["sheet_row"] == 2
    assert record["title"] == "A nice title"
    assert record["channel"] == "Some Channel"
    # Named {source_video_id}.{ext}, exactly like stage1's downloads, so
    # stage2 can glob either front door's output the same way.
    assert Path(record["local_path"]).name == f"{record['source_video_id']}.mp3"
    assert Path(record["local_path"]).read_bytes() == b"raw-audio"


def test_skips_rows_already_marked_preprocessed(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient(
        {
            "YouTube-Tamil": [
                HEADERS,
                _row(url, check="TRUE"),
                _row(url, check="FALSE"),
            ]
        }
    )
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    assert summary["total"] == 1  # the ticked row never even reaches validation
    (record,) = _records(config["manifest_path"])
    assert record["sheet_row"] == 3


def test_max_rows_caps_the_run(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    second = drive.add_file("2024-03-04_Another-title_Other-Channel.mp3", drive.root_id, b"more-audio")
    sheets = FakeSheetsClient(
        {
            "YouTube-Tamil": [
                HEADERS,
                _row(url),
                _row(
                    f"https://drive.google.com/file/d/{second.id}/view",
                    name="2024-03-04_Another-title_Other-Channel.mp3",
                ),
            ]
        }
    )
    config = _config(tmp_path, max_rows=1)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    assert len(_records(config["manifest_path"])) == 1


def test_unknown_genre_is_dropped_before_download(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row(url, genre="sports")]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary == {"passed": 0, "dropped": 1, "total": 1}
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "unknown_genre"
    # Nothing downloaded: the point of validating first is that a bad
    # genre costs a folder listing, not a download plus a full clean.
    assert not any(Path(config["output_dir"]).glob("*")) if Path(config["output_dir"]).exists() else True


def test_genre_matching_ignores_case_and_punctuation(tmp_path, drive):
    language_folder = drive.find_folder("Tamil", drive.find_folder("Pre Processed Data", "root").id)
    drive.add_folder("Podcast or Discussion", language_folder.id)
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row(url, genre="podcast_or_discussion")]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1


def test_blank_language_falls_back_to_the_tab_name(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Sinhala": [HEADERS, _row(url, language="")]})
    config = _config(tmp_path, tab_language_hints={"sinhala": "Sinhala", "tamil": "Tamil"})

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    (record,) = _records(config["manifest_path"])
    assert record["language"] == "Sinhala"


def test_a_tab_with_no_language_column_takes_the_tab_name(tmp_path, drive):
    # The live YouTube-* tabs dropped the column: one tab per language
    # already says it. Every row must still get a language, not a drop.
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    headers = [h for h in HEADERS if h != "language"]
    row = [value for header, value in zip(HEADERS, _row(url)) if header != "language"]
    sheets = FakeSheetsClient({"YouTube-Tamil": [headers, row]})
    config = _config(tmp_path, tab_language_hints={"sinhala": "Sinhala", "tamil": "Tamil"})

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary == {"passed": 1, "dropped": 0, "total": 1}
    (record,) = _records(config["manifest_path"])
    assert record["language"] == "Tamil"


def test_unresolvable_language_is_dropped_not_guessed(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"Sheet1": [HEADERS, _row(url, language="")]})
    config = _config(tmp_path, tab_language_hints={})

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["dropped"] == 1
    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "missing_language"


def test_dry_run_validates_without_downloading(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row(url)]})
    config = _config(tmp_path)

    summary = process(config, dry_run=True, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    assert len(_records(config["manifest_path"])) == 1
    assert not Path(config["output_dir"]).exists()


def test_only_rows_narrows_to_one_row(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    second = drive.add_file("2024-03-04_Another-title_Other-Channel.mp3", drive.root_id, b"more")
    sheets = FakeSheetsClient(
        {
            "YouTube-Tamil": [
                HEADERS,
                _row(url),
                _row(
                    f"https://drive.google.com/file/d/{second.id}/view",
                    name="2024-03-04_Another-title_Other-Channel.mp3",
                ),
            ]
        }
    )
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive, only_rows={"*": {3}})

    assert summary["passed"] == 1
    (record,) = _records(config["manifest_path"])
    assert record["sheet_row"] == 3


def test_bad_source_url_is_dropped(tmp_path, drive):
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row("not a drive link at all")]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    (dropped,) = _records(config["dropped_log_path"])
    assert dropped["reason"] == "bad_source_url"
    assert summary["passed"] == 0


def test_headers_match_regardless_of_case_and_spacing(tmp_path, drive):
    headers = ["Source ID", "Source URL", "Language", "Title", "Channel Name", "Genre", "Name In Drive", "Preprocess Check", "Preprocess Drive Link"]
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [headers, _row(url)]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1


def test_resolve_language_rejects_an_unlisted_alias():
    with pytest.raises(RowError) as exc:
        resolve_language("Telugu", "Sheet1", DEFAULT_CONFIG)
    assert exc.value.reason == "unknown_language"


@pytest.mark.parametrize(
    "values, expected",
    [
        (["5"], {"*": {5}}),
        (["YouTube-Tamil!7"], {"YouTube-Tamil": {7}}),
        (["Tab A!2", "Tab A!3"], {"Tab A": {2, 3}}),
    ],
)
def test_parse_row_selector(values, expected):
    assert parse_row_selector(values) == expected


def test_unrelated_tabs_are_skipped_when_scanning_every_tab(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient(
        {
            "Notes": [["note", "author"], ["remember to check the audio", "me"]],
            "YouTube-Tamil": [HEADERS, _row(url)],
        }
    )
    config = _config(tmp_path)  # sheet_tabs empty -> scan everything

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1


def test_a_named_tab_missing_required_columns_is_an_error(tmp_path, drive):
    sheets = FakeSheetsClient({"Notes": [["note", "author"], ["hi", "me"]]})
    config = _config(tmp_path, sheet_tabs=["Notes"])

    # Naming a tab explicitly means it was meant to be processed, so a
    # missing preprocess_check is a misconfiguration, not a tab to skip.
    with pytest.raises(SheetsError, match="preprocess_check"):
        process(config, sheets_client=sheets, drive_store=drive)


def test_folder_name_falls_back_to_the_drive_filename_when_the_row_has_none(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    # No name_in_drive cell, so raw_stem has to come from Drive's own name.
    row = ["", url, "Tamil", "A nice title", "Some Channel", "news", "", "", ""]
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, row]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    (record,) = _records(config["manifest_path"])
    # raw_stem names the published folder, so it must be the readable
    # Drive filename, not the opaque source_video_id (a Drive file id).
    assert record["raw_stem"] == "2024-01-02_A-nice-title_Some-Channel"
    assert record["raw_stem"] != record["source_video_id"]


def test_count_pending_rows_counts_unticked_rows_without_downloading():
    """What the Dagster drain sensor asks the sheet each tick.

    The sheet is the work queue, so "is there anything left" has to mean
    exactly what process() means by it -- hence one shared definition.
    """
    sheets = FakeSheetsClient(
        {
            "YouTube-Tamil": [
                ["source_url", "language", "genre", "name_in_drive", "preprocess_check"],
                ["https://drive.google.com/file/d/a/view", "Tamil", "news", "a.mp3", ""],
                ["https://drive.google.com/file/d/b/view", "Tamil", "news", "b.mp3", "Pending"],
                ["https://drive.google.com/file/d/c/view", "Tamil", "news", "c.mp3", "Yes"],
            ]
        }
    )
    config = {**DEFAULT_CONFIG, "spreadsheet_id": "sheet-id", "sheet_tabs": ["YouTube-Tamil"]}

    # Blank and "Pending" both mean pending; only "Yes" is done.
    assert count_pending_rows(config, sheets_client=sheets) == 2


def test_source_video_id_is_the_drive_file_id(tmp_path, drive):
    url = f"https://drive.google.com/file/d/{drive.raw.id}/view"
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, _row(url)]})
    config = _config(tmp_path)

    process(config, sheets_client=sheets, drive_store=drive)

    (record,) = _records(config["manifest_path"])
    assert record["source_video_id"] == drive.raw.id
    assert Path(record["local_path"]).name == f"{drive.raw.id}.mp3"


def test_same_channel_non_latin_titles_do_not_collide(tmp_path, drive):
    """Regression: titles used to be ASCII-folded into the id, so every
    all-Sinhala title from one channel hashed to the same file and the
    downloads overwrote each other."""
    first = drive.add_file("2026-05-07_හදස-නතය_SUDAA-STUDIO.mp3", drive.root_id, b"video-one")
    second = drive.add_file("2026-05-07_දයසරග-රල_SUDAA-STUDIO.mp3", drive.root_id, b"video-two")
    rows = [
        ["", f"https://drive.google.com/file/d/{first.id}/view", "Sinhala", "හදිසි නීතිය", "SUDAA STUDIO", "news", first.name, "", ""],
        ["", f"https://drive.google.com/file/d/{second.id}/view", "Sinhala", "දයාසිරිගේ රිලා", "SUDAA STUDIO", "news", second.name, "", ""],
    ]
    sheets = FakeSheetsClient({"YouTube-Sinhala": [HEADERS, *rows]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary == {"passed": 2, "dropped": 0, "total": 2}
    records = {r["drive_file_id"]: r for r in _records(config["manifest_path"])}
    assert records[first.id]["source_video_id"] != records[second.id]["source_video_id"]
    assert Path(records[first.id]["local_path"]).read_bytes() == b"video-one"
    assert Path(records[second.id]["local_path"]).read_bytes() == b"video-two"


def test_row_with_only_non_latin_title_and_channel_is_kept(tmp_path, drive):
    """Regression: a row whose title and channel were both Sinhala/Tamil
    used to be dropped as missing_title_or_channel on every run."""
    raw = drive.add_file("செய்திகள்.mp3", drive.root_id, b"tamil-audio")
    row = ["", f"https://drive.google.com/file/d/{raw.id}/view", "Tamil", "கல்வி செய்திகள்", "சக்தி டிவி", "news", raw.name, "", ""]
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, row]})
    config = _config(tmp_path)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary == {"passed": 1, "dropped": 0, "total": 1}
    (record,) = _records(config["manifest_path"])
    assert record["source_video_id"] == raw.id
    assert record["title"] == "கல்வி செய்திகள்"


def test_dedup_by_source_video_id_still_collapses_same_title_reuploads(tmp_path, drive):
    first = drive.add_file("2024-01-02_A-nice-title_Some-Channel.mp3", drive.root_id, b"a")
    second = drive.add_file("2024-03-04_A-nice-title_Some-Channel.mp3", drive.root_id, b"b")
    rows = [_row(f"https://drive.google.com/file/d/{f.id}/view", name=f.name) for f in (first, second)]
    sheets = FakeSheetsClient({"YouTube-Tamil": [HEADERS, *rows]})
    config = _config(tmp_path, dedup_by_source_video_id=True, workers=1)

    summary = process(config, sheets_client=sheets, drive_store=drive)

    assert summary["passed"] == 1
    assert [d["reason"] for d in _records(config["dropped_log_path"])] == ["duplicate_video"]
