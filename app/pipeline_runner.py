"""Pipeline orchestration for the Streamlit frontend.

Wires together whichever stages have an implementation (currently 0-10)
against a run-scoped set of config overrides, so each frontend run gets
its own manifests/logs/output under data/runs/<run_id>/ instead of
clobbering the shared paths the CLI configs point at. Kept free of any
Streamlit imports so it can be unit-tested and reused headlessly.

Three input kinds, differing only in how audio gets in and whether the
tracking sheet is part of the loop:

- "sheet": stage 0 reads the spreadsheet for rows whose preprocess_check
  is unset and downloads those, then 2-9 clean them, then stage 10
  uploads the clips to Pre Processed Data/<Language>/<Genre>/ and ticks
  each row. The only kind that runs stage 10, because it's the only one
  where a clip's language and genre are known.
- "drive": stage 1 dedups and downloads a whole Drive folder; 2-9 clean
  it. No sheet, so no stage 10.
- "zip": a plain zip of audio straight into stage 2. No stage 1 (its
  dedup keys off scraped Drive filenames) and no stage 10.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.stage0_sheet_intake.sheet_intake import load_config as load_stage0_config
from src.stage0_sheet_intake.sheet_intake import process as run_stage0
from src.stage1_dedup_video.dedup_video import load_config as load_stage1_config
from src.stage1_dedup_video.dedup_video import process as run_stage1
from src.stage2_sanity.sanity_check import load_config as load_stage2_config
from src.stage2_sanity.sanity_check import process as run_stage2
from src.stage3_format_loudness.format_loudness import load_config as load_stage3_config
from src.stage3_format_loudness.format_loudness import process as run_stage3
from src.stage4_vad_segment.vad_segment import load_config as load_stage4_config
from src.stage4_vad_segment.vad_segment import process as run_stage4
from src.stage5_speech_music.speech_music import load_config as load_stage5_config
from src.stage5_speech_music.speech_music import process as run_stage5
from src.stage6_language_id.language_id import load_config as load_stage6_config
from src.stage6_language_id.language_id import process as run_stage6
from src.stage7_speaker_diarization.speaker_diarization import load_config as load_stage7_config
from src.stage7_speaker_diarization.speaker_diarization import process as run_stage7
from src.stage8_dedup_segment.dedup_segment import load_config as load_stage8_config
from src.stage8_dedup_segment.dedup_segment import process as run_stage8
from src.stage9_quality_tag.quality_tag import load_config as load_stage9_config
from src.stage9_quality_tag.quality_tag import process as run_stage9
from src.stage10_publish.publish import load_config as load_stage10_config
from src.stage10_publish.publish import process as run_stage10

STAGE0_CONFIG_PATH = Path("configs/stage0.yaml")
STAGE1_CONFIG_PATH = Path("configs/stage1.yaml")
STAGE2_CONFIG_PATH = Path("configs/stage2.yaml")
STAGE3_CONFIG_PATH = Path("configs/stage3.yaml")
STAGE4_CONFIG_PATH = Path("configs/stage4.yaml")
STAGE5_CONFIG_PATH = Path("configs/stage5.yaml")
STAGE6_CONFIG_PATH = Path("configs/stage6.yaml")
STAGE7_CONFIG_PATH = Path("configs/stage7.yaml")
STAGE8_CONFIG_PATH = Path("configs/stage8.yaml")
STAGE9_CONFIG_PATH = Path("configs/stage9.yaml")
STAGE10_CONFIG_PATH = Path("configs/stage10.yaml")


@dataclass
class StageInfo:
    number: int
    key: str
    name: str
    description: str
    implemented: bool = True
    # Input kinds this stage runs for. Stage 0 needs the sheet, stage 1
    # needs a Drive folder, stage 10 needs the language/genre that only a
    # sheet run carries; the rest run for everything.
    input_kinds: tuple = ("sheet", "drive", "zip")


# The stages from CLAUDE.md in pipeline order, plus the two that bracket
# them for sheet-driven runs: stage 0 (sheet intake) ahead of stage 1, and
# stage 10 (publish + sheet writeback) after stage 9. CLAUDE.md's stage 10
# is the manual spot-check -- that human review still belongs before this
# runs; stage 10 here is the promotion half of it, not a replacement.
STAGES: list[StageInfo] = [
    StageInfo(
        0,
        "stage0",
        "Sheet intake",
        "Read the tracking sheet for rows with preprocess_check unset and download those raw files, "
        "stamping each one's language and genre onto the manifest.",
        input_kinds=("sheet",),
    ),
    StageInfo(
        1,
        "stage1",
        "Video-level dedup",
        "Collapse reuploads via id/title/channel before any audio processing.",
        input_kinds=("drive",),
    ),
    StageInfo(2, "stage2", "Sanity + corruption check", "Drop corrupt or dead-silent files."),
    StageInfo(3, "stage3", "Format + loudness", "Normalize to a consistent LUFS target ahead of VAD."),
    StageInfo(4, "stage4", "VAD + segmentation", "Pack Silero VAD spans into 10-20s multi-sentence clips, cutting at pauses, never mid-word."),
    StageInfo(
        5, "stage5", "Speech vs music/noise", "Drop music/noise-only segments via inaSpeechSegmenter."
    ),
    StageInfo(
        6,
        "stage6",
        "Language tagging",
        "Tag matrix_language/code_mix/embedded_languages with VoxLingua107; drops only genuinely "
        "off-target language, never for code-mixing.",
    ),
    StageInfo(
        7, "stage7", "Speaker diarization", "Flag overlapping speech with pyannote-audio (tag, don't drop)."
    ),
    StageInfo(
        8, "stage8", "Segment-level dedup", "Catch repeated intros/jingles via a spectral fingerprint, grouped by channel."
    ),
    StageInfo(9, "stage9", "Quality tag", "Tag DNSMOS quality_score via speechmos (tag, don't drop)."),
    StageInfo(
        10,
        "stage10",
        "Publish + sheet writeback",
        "Upload each video's clips to Pre Processed Data/<Language>/<Genre>/, then tick preprocess_check "
        "and write the folder link back to the sheet row. Run the manual spot-check before this.",
        input_kinds=("sheet",),
    ),
]

STAGE_BY_KEY: Dict[str, StageInfo] = {s.key: s for s in STAGES}

INPUT_KINDS = ("sheet", "drive", "zip")


def stages_for(input_kind: str) -> List[StageInfo]:
    """The implemented stages that actually run for this input kind, in order."""
    return [s for s in STAGES if s.implemented and input_kind in s.input_kinds]


class PipelineError(Exception):
    """Raised when a stage fails; `.stage_key` identifies which one."""

    def __init__(self, stage_key: str, message: str):
        super().__init__(message)
        self.stage_key = stage_key


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract `zip_path` into `dest_dir`, rejecting any entry that would
    resolve outside it (zip-slip / path traversal via `../` or absolute
    paths in the archive)."""
    dest_dir = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if member_path != dest_dir and dest_dir not in member_path.parents:
                raise ValueError(f"unsafe path in zip archive: {member.filename!r}")
        zf.extractall(dest_dir)


def extract_uploaded_zip(zip_path: Path, run_dir: Path) -> Path:
    """Extract an uploaded zip of audio into run_dir/raw/uploaded/, returning that dir."""
    dest_dir = run_dir / "raw" / "uploaded"
    dest_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(Path(zip_path), dest_dir)
    return dest_dir


UPLOAD_ZIP_FILENAME = "upload.zip"


def uploaded_zip_path(run_dir: Path) -> Path:
    """Canonical location a zip upload is saved to under a run dir, so a
    standalone stage2 rerun can find it again without the caller having to
    thread the original zip_path through."""
    return Path(run_dir) / UPLOAD_ZIP_FILENAME


def build_stage_configs(
    run_dir: Path,
    drive_folder_url: str = "",
    input_kind: str = "drive",
    spreadsheet_id: str = "",
    sheet_tabs: Optional[List[str]] = None,
    max_rows: Optional[int] = None,
    allowed_genres: Optional[List[str]] = None,
    genre_max_rows: Optional[Dict[str, int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load each implemented stage's YAML config (respecting any tuned
    thresholds) and redirect its manifest/log/output paths under `run_dir`
    so concurrent frontend runs never collide."""
    run_dir = Path(run_dir)

    stage0_config = load_stage0_config(STAGE0_CONFIG_PATH)
    stage0_overrides: Dict[str, Any] = {
        "output_dir": str(run_dir / "raw" / "stage0"),
        "manifest_path": str(run_dir / "manifests" / "stage0_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage0_dropped.jsonl"),
        "max_rows": max_rows,
    }
    # Only override the sheet identity when the caller actually supplied
    # one -- an empty box in the UI should fall back to configs/stage0.yaml
    # rather than blanking out a configured spreadsheet id.
    if spreadsheet_id:
        stage0_overrides["spreadsheet_id"] = spreadsheet_id
    if sheet_tabs:
        stage0_overrides["sheet_tabs"] = list(sheet_tabs)
    # None means "all genres" -- only pass when the caller narrowed the list.
    if allowed_genres is not None:
        stage0_overrides["allowed_genres"] = list(allowed_genres)
    # Per-genre row caps -- only set when the UI supplied them.
    if genre_max_rows is not None:
        stage0_overrides["genre_max_rows"] = dict(genre_max_rows)
    stage0_config.update(stage0_overrides)

    stage1_config = load_stage1_config(STAGE1_CONFIG_PATH)
    stage1_config.update(
        {
            "drive_folder_url": drive_folder_url,
            "output_dir": str(run_dir / "raw" / "stage1"),
            "manifest_path": str(run_dir / "manifests" / "stage1_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage1_dropped.jsonl"),
        }
    )

    stage2_config = load_stage2_config(STAGE2_CONFIG_PATH)
    stage2_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage2_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage2_dropped.jsonl"),
            "quarantine_dir": str(run_dir / "quarantine" / "stage2"),
            # Rejoin the metadata stage2's glob would otherwise drop:
            # source_video_id/channel for stage 8's grouping, and
            # language/genre for stage 10's upload target. A zip upload
            # has no upstream manifest, so it stays None there.
            "upstream_manifest_path": _upstream_manifest_for(input_kind, stage0_config, stage1_config),
        }
    )

    stage3_config = load_stage3_config(STAGE3_CONFIG_PATH)
    stage3_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage2_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage3_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage3_dropped.jsonl"),
            "output_dir": str(run_dir / "processed" / "stage3"),
        }
    )

    stage4_config = load_stage4_config(STAGE4_CONFIG_PATH)
    stage4_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage3_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage4_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage4_dropped.jsonl"),
            "output_dir": str(run_dir / "processed" / "stage4"),
        }
    )

    stage5_config = load_stage5_config(STAGE5_CONFIG_PATH)
    stage5_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage4_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage5_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage5_dropped.jsonl"),
        }
    )

    stage6_config = load_stage6_config(STAGE6_CONFIG_PATH)
    stage6_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage5_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage6_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage6_dropped.jsonl"),
            "review_manifest_path": str(run_dir / "manifests" / "stage6_review.jsonl"),
        }
    )

    stage7_config = load_stage7_config(STAGE7_CONFIG_PATH)
    stage7_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage6_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage7_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage7_dropped.jsonl"),
        }
    )

    stage8_config = load_stage8_config(STAGE8_CONFIG_PATH)
    stage8_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage7_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage8_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage8_dropped.jsonl"),
        }
    )

    stage9_config = load_stage9_config(STAGE9_CONFIG_PATH)
    stage9_config.update(
        {
            "manifest_path": str(run_dir / "manifests" / "stage8_manifest.jsonl"),
            "output_manifest_path": str(run_dir / "manifests" / "stage9_manifest.jsonl"),
            "dropped_log_path": str(run_dir / "logs" / "stage9_dropped.jsonl"),
        }
    )

    stage10_config = load_stage10_config(STAGE10_CONFIG_PATH)
    stage10_overrides: Dict[str, Any] = {
        "manifest_path": str(run_dir / "manifests" / "stage9_manifest.jsonl"),
        "output_manifest_path": str(run_dir / "manifests" / "stage10_manifest.jsonl"),
        "dropped_log_path": str(run_dir / "logs" / "stage10_dropped.jsonl"),
        "sidecar_dir": str(run_dir / "processed" / "stage10_sidecars"),
    }
    if spreadsheet_id:
        stage10_overrides["spreadsheet_id"] = spreadsheet_id
    stage10_config.update(stage10_overrides)

    return {
        "stage0": stage0_config,
        "stage1": stage1_config,
        "stage2": stage2_config,
        "stage3": stage3_config,
        "stage4": stage4_config,
        "stage5": stage5_config,
        "stage6": stage6_config,
        "stage7": stage7_config,
        "stage8": stage8_config,
        "stage9": stage9_config,
        "stage10": stage10_config,
    }


def _upstream_manifest_for(
    input_kind: str, stage0_config: Dict[str, Any], stage1_config: Dict[str, Any]
) -> Optional[str]:
    """Which stage's manifest stage2 should rejoin metadata from."""
    if input_kind == "sheet":
        return stage0_config["manifest_path"]
    if input_kind == "drive":
        return stage1_config["manifest_path"]
    return None  # zip: nothing upstream to join to


def _audio_dir_for(input_kind: str, run_dir: Path, configs: Dict[str, Dict[str, Any]]) -> Path:
    """The directory stage2 globs, per input kind."""
    if input_kind == "sheet":
        return Path(configs["stage0"]["output_dir"])
    if input_kind == "drive":
        return Path(configs["stage1"]["output_dir"])
    return Path(run_dir) / "raw" / "uploaded"


def run_single_stage(
    stage_key: str,
    run_dir: Path,
    configs: Dict[str, Dict[str, Any]],
    input_kind: str,
    dry_run: bool = False,
    zip_path: Optional[Path] = None,
    only_rows: Optional[Dict[str, set]] = None,
) -> Dict[str, int]:
    """Run exactly one stage against a `configs` dict already produced by
    `build_stage_configs(run_dir, ...)`, reusing whatever upstream
    manifest/audio that stage's input is already sitting on disk (from an
    earlier full or partial run) instead of re-running earlier stages.

    This is what backs the frontend's per-stage "rerun" buttons: tuning
    e.g. stage4's config shouldn't require redoing a Drive download or
    stages 1-3 every time. For stage2 under `input_kind == "zip"`, the
    audio is re-extracted from `zip_path` (defaulting to
    `uploaded_zip_path(run_dir)`, where the frontend saves the upload) if
    `run_dir/raw/uploaded` isn't already there.

    Raises PipelineError(stage_key, ...) on failure, same as run_pipeline.
    """
    run_dir = Path(run_dir)
    try:
        if stage_key == "stage0":
            if input_kind != "sheet":
                raise ValueError("stage0 only runs for tracking-sheet input")
            summary = run_stage0(configs["stage0"], dry_run=dry_run, only_rows=only_rows)
        elif stage_key == "stage1":
            if input_kind != "drive":
                raise ValueError("stage1 only runs for Drive-folder input")
            summary = run_stage1(configs["stage1"], dry_run=dry_run)
        elif stage_key == "stage2":
            audio_dir = _audio_dir_for(input_kind, run_dir, configs)
            if input_kind == "zip" and not audio_dir.exists():
                source_zip = Path(zip_path) if zip_path is not None else uploaded_zip_path(run_dir)
                if not source_zip.exists():
                    raise ValueError(f"no uploaded zip found at {source_zip} to extract for stage2")
                audio_dir = extract_uploaded_zip(source_zip, run_dir)
            summary = run_stage2(audio_dir, configs["stage2"], dry_run=dry_run)
        elif stage_key == "stage3":
            summary = run_stage3(Path(configs["stage2"]["manifest_path"]), configs["stage3"], dry_run=dry_run)
        elif stage_key == "stage4":
            summary = run_stage4(Path(configs["stage3"]["output_manifest_path"]), configs["stage4"], dry_run=dry_run)
        elif stage_key == "stage5":
            summary = run_stage5(Path(configs["stage4"]["output_manifest_path"]), configs["stage5"], dry_run=dry_run)
        elif stage_key == "stage6":
            summary = run_stage6(Path(configs["stage5"]["output_manifest_path"]), configs["stage6"], dry_run=dry_run)
        elif stage_key == "stage7":
            summary = run_stage7(Path(configs["stage6"]["output_manifest_path"]), configs["stage7"], dry_run=dry_run)
        elif stage_key == "stage8":
            summary = run_stage8(Path(configs["stage7"]["output_manifest_path"]), configs["stage8"], dry_run=dry_run)
        elif stage_key == "stage9":
            summary = run_stage9(Path(configs["stage8"]["output_manifest_path"]), configs["stage9"], dry_run=dry_run)
        elif stage_key == "stage10":
            if input_kind != "sheet":
                raise ValueError(
                    "stage10 only runs for tracking-sheet input -- a drive or zip run's clips carry no "
                    "language/genre, so there's no folder to publish them to"
                )
            summary = run_stage10(
                Path(configs["stage9"]["output_manifest_path"]), configs["stage10"], dry_run=dry_run
            )
        else:
            raise ValueError(f"stage {stage_key!r} has no runner implemented")
    except Exception as exc:
        raise PipelineError(stage_key, str(exc)) from exc
    return summary


def stage_rerun_ready(
    stage_key: str,
    run_dir: Path,
    configs: Dict[str, Dict[str, Any]],
    input_kind: str,
) -> bool:
    """Whether `stage_key` can be rerun standalone right now -- i.e.
    whether its required upstream input already exists on disk, so
    `run_single_stage` won't need (and can't get) an earlier stage's
    output. Used to enable/disable each stage's "rerun" button in the UI."""
    run_dir = Path(run_dir)
    stage = STAGE_BY_KEY.get(stage_key)
    if stage is None or not stage.implemented or input_kind not in stage.input_kinds:
        return False
    if stage_key in ("stage0", "stage1"):
        return True  # both pull their own input from Google, nothing needed on disk
    if stage_key == "stage2":
        if input_kind == "zip":
            return (run_dir / "raw" / "uploaded").is_dir() or uploaded_zip_path(run_dir).exists()
        audio_dir = _audio_dir_for(input_kind, run_dir, configs)
        return audio_dir.is_dir() and any(audio_dir.iterdir())
    if stage_key == "stage3":
        return Path(configs["stage2"]["manifest_path"]).exists()
    if stage_key == "stage4":
        return Path(configs["stage3"]["output_manifest_path"]).exists()
    if stage_key == "stage5":
        return Path(configs["stage4"]["output_manifest_path"]).exists()
    if stage_key == "stage6":
        return Path(configs["stage5"]["output_manifest_path"]).exists()
    if stage_key == "stage7":
        return Path(configs["stage6"]["output_manifest_path"]).exists()
    if stage_key == "stage8":
        return Path(configs["stage7"]["output_manifest_path"]).exists()
    if stage_key == "stage9":
        return Path(configs["stage8"]["output_manifest_path"]).exists()
    if stage_key == "stage10":
        return Path(configs["stage9"]["output_manifest_path"]).exists()
    return False


def run_pipeline(
    run_dir: Path,
    input_kind: str,
    drive_folder_url: str = "",
    zip_path: Optional[Path] = None,
    dry_run: bool = False,
    spreadsheet_id: str = "",
    sheet_tabs: Optional[List[str]] = None,
    max_rows: Optional[int] = None,
    only_rows: Optional[Dict[str, set]] = None,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
    start_stage_key: Optional[str] = None,
    on_stage_start: Optional[Callable[[str], None]] = None,
    on_stage_done: Optional[Callable[[str, Dict[str, int]], None]] = None,
    on_stage_skipped: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Dict[str, int]]:
    """Run every stage that applies to `input_kind`, in order, against a
    run-scoped set of configs, calling the on_stage_* hooks so a UI can
    reflect per-stage progress. Stops at the first failing stage, raising
    PipelineError with the failing stage's key.

    Which stages those are comes from each StageInfo's `input_kinds`, so
    a "sheet" run is 0 -> 2..9 -> 10, a "drive" run is 1 -> 2..9, and a
    "zip" run is 2..9. Stages that exist but don't apply are reported
    through `on_stage_skipped` rather than silently omitted, so the UI can
    still show them greyed out with a reason.

    `only_rows` narrows a sheet run to specific rows ({tab: {row numbers}});
    `max_rows` caps how many rows stage 0 takes. Either one, or
    `max_rows=1`, gives you a single-file test run.

    `start_stage_key` resumes from a specific stage and then continues
    through the remaining applicable stages. Earlier stages are left as-is
    because their outputs are expected to already exist on disk.
    """
    if input_kind not in INPUT_KINDS:
        raise ValueError(f"unknown input_kind: {input_kind!r}")
    if input_kind == "zip" and zip_path is None and start_stage_key is None:
        raise ValueError("zip_path is required when input_kind == 'zip'")
    if start_stage_key is not None:
        start_stage = STAGE_BY_KEY.get(start_stage_key)
        if start_stage is None or not start_stage.implemented:
            raise ValueError(f"stage {start_stage_key!r} has no runner implemented")
        if input_kind not in start_stage.input_kinds:
            raise ValueError(f"stage {start_stage_key!r} does not apply to {input_kind} input")

    run_dir = Path(run_dir)
    if configs is None:
        configs = build_stage_configs(
            run_dir,
            drive_folder_url,
            input_kind=input_kind,
            spreadsheet_id=spreadsheet_id,
            sheet_tabs=sheet_tabs,
            max_rows=max_rows,
        )
    results: Dict[str, Dict[str, int]] = {}
    reached_start_stage = start_stage_key is None

    for stage in STAGES:
        if not stage.implemented:
            continue
        if not reached_start_stage:
            if stage.key == start_stage_key:
                reached_start_stage = True
            else:
                continue
        if input_kind not in stage.input_kinds:
            if on_stage_skipped:
                on_stage_skipped(stage.key, _skip_reason(stage, input_kind))
            continue

        if on_stage_start:
            on_stage_start(stage.key)
        summary = run_single_stage(
            stage.key,
            run_dir,
            configs,
            input_kind,
            dry_run=dry_run,
            zip_path=zip_path,
            only_rows=only_rows,
        )
        results[stage.key] = summary
        if on_stage_done:
            on_stage_done(stage.key, summary)

    return results


_SKIP_REASONS = {
    ("stage0", "drive"): "skipped: a Drive-folder run doesn't read the tracking sheet",
    ("stage0", "zip"): "skipped: a zip upload doesn't read the tracking sheet",
    ("stage1", "sheet"): "skipped: the sheet already names each file, so there's no folder to dedup",
    ("stage1", "zip"): "skipped: zip upload doesn't go through Drive-filename dedup",
    ("stage10", "drive"): "skipped: a Drive-folder run's clips carry no language/genre to publish under",
    ("stage10", "zip"): "skipped: a zip run's clips carry no language/genre to publish under",
}


def _skip_reason(stage: StageInfo, input_kind: str) -> str:
    return _SKIP_REASONS.get(
        (stage.key, input_kind), f"skipped: doesn't apply to {input_kind} input"
    )
