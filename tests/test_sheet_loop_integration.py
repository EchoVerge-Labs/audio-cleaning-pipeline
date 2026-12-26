"""End-to-end test of the sheet-driven loop for a single file.

Runs the real `process()` of stage 0, stage 2, and stage 10 in sequence
against in-memory Google fakes and one synthetic wav, and asserts the
claim the whole design rests on: the **language and genre read off a sheet
row survive every stage** and decide which Drive folder the clips land in,
even though stage 2 globs a directory and throws its input manifest away.

That's the join most likely to break silently. If it does, nothing fails
loudly -- clips just quietly stop having a language, and stage 10 drops
every group as `missing_sheet_metadata` at the very end of an expensive
run. Hence a test that spans the join rather than each side of it.

Stages 3-9 aren't in the loop here (they need ffmpeg, torch, TensorFlow,
and gated model downloads); they're covered by their own tests, and every
one of them carries records forward with `dict(record)`, so stage 2's
output shape is what stage 10 ultimately sees.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.stage0_sheet_intake.sheet_intake import DEFAULT_CONFIG as STAGE0_DEFAULTS
from src.stage0_sheet_intake.sheet_intake import process as run_stage0
from src.stage2_sanity.sanity_check import DEFAULT_CONFIG as STAGE2_DEFAULTS
from src.stage2_sanity.sanity_check import process as run_stage2
from src.stage10_publish.publish import DEFAULT_CONFIG as STAGE10_DEFAULTS
from src.stage10_publish.publish import process as run_stage10
from tests.fakes import FakeDriveStore, FakeSheetsClient

SAMPLE_RATE = 16000
RAW_NAME = "2024-05-06_Budget-debate-highlights_Lanka-News.mp3"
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
# The Pre-Processed-<Language> tab: one row per *clip*, mirroring the
# source schema. Stage 10 appends to it before it ticks the source row.
CLIP_HEADERS = [
    "source_id",
    "source_url",
    "language",
    "title",
    "genre",
    "code_switching",
    "duration_minutes",
    "name_in_drive",
    "size",
    "stored_date",
]
SOURCE_ID = "row-uuid-42"


def _wav_bytes(tmp_path: Path) -> bytes:
    """A second of audible tone -- loud enough to survive stage 2's
    dead-silence check, written as a wav so soundfile can decode it
    without the torchaudio fallback."""
    t = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    scratch = tmp_path / "_tone.wav"
    sf.write(str(scratch), tone, SAMPLE_RATE)
    data = scratch.read_bytes()
    scratch.unlink()
    return data


@pytest.fixture
def google(tmp_path):
    """A fake Drive with the real corpus layout, and a sheet with exactly
    one pending row: Tamil / news."""
    drive = FakeDriveStore()
    preprocessed = drive.add_folder("Pre Processed Data")
    for language in ("Sinhala", "Tamil"):
        language_folder = drive.add_folder(language, preprocessed.id)
        for genre in ("news", "drama", "interview", "vlog", "education"):
            drive.add_folder(genre, language_folder.id)

    # Stage 0 keys off the file extension, and stage 2 has to decode it,
    # so the raw upload is a real wav under an .mp3-free name.
    raw = drive.add_file(RAW_NAME.replace(".mp3", ".wav"), drive.root_id, _wav_bytes(tmp_path))

    sheets = FakeSheetsClient(
        {
            "Pre-Processed-Tamil": [CLIP_HEADERS],
            "YouTube-Tamil": [
                HEADERS,
                [
                    SOURCE_ID,
                    f"https://drive.google.com/file/d/{raw.id}/view?usp=drivesdk",
                    "Tamil",
                    "",
                    "",
                    "news",
                    RAW_NAME.replace(".mp3", ".wav"),
                    "",  # preprocess_check: blank == pending
                    "",
                ],
            ]
        }
    )
    return drive, sheets


def _read(path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_one_sheet_row_travels_all_the_way_to_a_published_drive_folder(tmp_path, google):
    drive, sheets = google
    run_dir = tmp_path / "run"

    # --- stage 0: sheet -> raw audio on disk -------------------------
    stage0_config = {
        **STAGE0_DEFAULTS,
        "spreadsheet_id": "sheet-id",
        "drive_root_folder_id": "root",
        "output_dir": str(run_dir / "raw" / "stage0"),
        "manifest_path": str(run_dir / "manifests" / "stage0_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage0_dropped.jsonl"),
        "max_rows": 1,
    }
    assert run_stage0(stage0_config, sheets_client=sheets, drive_store=drive)["passed"] == 1

    # --- stage 2: glob that directory, rejoining stage 0's metadata ---
    stage2_config = {
        **STAGE2_DEFAULTS,
        "manifest_path": str(run_dir / "manifests" / "stage2_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage2_dropped.jsonl"),
        "quarantine_dir": str(run_dir / "quarantine"),
        "upstream_manifest_path": stage0_config["manifest_path"],
    }
    assert run_stage2(Path(stage0_config["output_dir"]), stage2_config)["passed"] == 1

    (clip,) = _read(stage2_config["manifest_path"])
    # The join survived the glob -- this is the assertion the rest of the
    # pipeline's correctness hangs off.
    assert clip["language"] == "Tamil"
    assert clip["genre"] == "news"
    assert clip["sheet_tab"] == "YouTube-Tamil"
    assert clip["sheet_row"] == 2
    assert clip["duration_s"] == pytest.approx(1.0)  # stage 2 measured it, not stage 0

    # --- stages 3-9 would run here, each carrying `dict(record)` forward.
    # Stand in for stage 9's manifest with stage 2's, plus the tags those
    # stages add, so stage 10 sees the record shape it really gets.
    stage9_manifest = run_dir / "manifests" / "stage9_manifest.jsonl"
    stage9_manifest.write_text(
        json.dumps({**clip, "matrix_language": "ta", "code_mix": True, "quality_score": 3.7}) + "\n",
        encoding="utf-8",
    )

    # --- stage 10: publish + tick the row ----------------------------
    stage10_config = {
        **STAGE10_DEFAULTS,
        "spreadsheet_id": "sheet-id",
        "drive_root_folder_id": "root",
        "output_manifest_path": str(run_dir / "manifests" / "stage10_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage10_dropped.jsonl"),
        "sidecar_dir": str(run_dir / "sidecars"),
    }
    summary = run_stage10(stage9_manifest, stage10_config, drive_store=drive, sheets_client=sheets)

    assert summary["passed"] == 1
    assert summary["clips_uploaded"] == 1

    (published,) = _read(stage10_config["output_manifest_path"])
    assert (
        drive.path_of(published["drive_folder_id"])
        # Readable stem + the first 8 characters of the Drive id, so two
        # episodes sharing a title can't share a folder.
        == "Pre Processed Data/Tamil/news/2024-05-06_Budget-debate-highlights_Lanka-News_fileid00"
    )

    # --- and both halves of the sheet now reflect it -----------------
    row = sheets.read_table("YouTube-Tamil").rows[0]
    assert row.get("preprocess_check") == "True"
    assert row.get("preprocess_drive_link") == published["drive_folder_url"]

    # The clip's own row in the corpus tab: the source row's metadata
    # carried down (source_id came off the sheet and never entered a
    # manifest), plus what the run measured about this clip specifically.
    assert summary["clip_rows_written"] == 1
    (clip_row,) = sheets.read_table("Pre-Processed-Tamil").rows
    assert clip_row.get("source_id") == SOURCE_ID
    assert clip_row.get("language") == "Tamil"
    assert clip_row.get("genre") == "news"
    assert clip_row.get("name_in_drive") == Path(clip["local_path"]).name
    # A 1s clip, in minutes, at the 4-decimal resolution stage 10 writes.
    assert float(clip_row.get("duration_minutes")) == pytest.approx(1 / 60, abs=1e-4)
    # Stage 6 tagged it Tamil with nothing embedded -- rendered in the
    # sheet's own spelling, and tagged, never a reason to drop the clip.
    assert clip_row.get("code_switching") == "no_code_switching"
    uploaded_clip = next(
        item for item in drive.list_children(published["drive_folder_id"]) if item.name.endswith(".wav")
    )
    assert clip_row.get("source_url") == uploaded_clip.web_view_link


def test_a_second_run_finds_nothing_left_to_do(tmp_path, google):
    """Idempotence: once stage 10 ticks the row, stage 0 stops seeing it.

    Without this the loop would reprocess and re-upload the same video on
    every run, which is the failure mode a `preprocess_check` column
    exists to prevent.
    """
    drive, sheets = google
    run_dir = tmp_path / "run"
    stage0_config = {
        **STAGE0_DEFAULTS,
        "spreadsheet_id": "sheet-id",
        "drive_root_folder_id": "root",
        "output_dir": str(run_dir / "raw" / "stage0"),
        "manifest_path": str(run_dir / "manifests" / "stage0_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage0_dropped.jsonl"),
    }
    stage2_config = {
        **STAGE2_DEFAULTS,
        "manifest_path": str(run_dir / "manifests" / "stage2_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage2_dropped.jsonl"),
        "quarantine_dir": str(run_dir / "quarantine"),
        "upstream_manifest_path": stage0_config["manifest_path"],
    }
    stage10_config = {
        **STAGE10_DEFAULTS,
        "spreadsheet_id": "sheet-id",
        "drive_root_folder_id": "root",
        "output_manifest_path": str(run_dir / "manifests" / "stage10_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage10_dropped.jsonl"),
        "sidecar_dir": str(run_dir / "sidecars"),
    }

    run_stage0(stage0_config, sheets_client=sheets, drive_store=drive)
    run_stage2(Path(stage0_config["output_dir"]), stage2_config)
    stage9_manifest = run_dir / "manifests" / "stage9_manifest.jsonl"
    stage9_manifest.write_text(
        "".join(json.dumps(r) + "\n" for r in _read(stage2_config["manifest_path"])), encoding="utf-8"
    )
    run_stage10(stage9_manifest, stage10_config, drive_store=drive, sheets_client=sheets)

    second = run_stage0(stage0_config, sheets_client=sheets, drive_store=drive)

    assert second == {"passed": 0, "dropped": 0, "total": 0}
