"""Pipeline orchestration for the Streamlit frontend.

Wires together whichever stages have an implementation (currently 1-9)
against a run-scoped set of config overrides, so each frontend run gets
its own manifests/logs/output under data/runs/<run_id>/ instead of
clobbering the shared paths the CLI configs point at. Kept free of any
Streamlit imports so it can be unit-tested and reused headlessly.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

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

STAGE1_CONFIG_PATH = Path("configs/stage1.yaml")
STAGE2_CONFIG_PATH = Path("configs/stage2.yaml")
STAGE3_CONFIG_PATH = Path("configs/stage3.yaml")
STAGE4_CONFIG_PATH = Path("configs/stage4.yaml")
STAGE5_CONFIG_PATH = Path("configs/stage5.yaml")
STAGE6_CONFIG_PATH = Path("configs/stage6.yaml")
STAGE7_CONFIG_PATH = Path("configs/stage7.yaml")
STAGE8_CONFIG_PATH = Path("configs/stage8.yaml")
STAGE9_CONFIG_PATH = Path("configs/stage9.yaml")


@dataclass
class StageInfo:
    number: int
    key: str
    name: str
    description: str
    implemented: bool = True


# All 10 stages from CLAUDE.md, in pipeline order. 1-9 have a runner wired
# up below; 10 (manual spot-check) is a human review step that isn't
# automated at all.
STAGES: list[StageInfo] = [
    StageInfo(1, "stage1", "Video-level dedup", "Collapse reuploads via id/title/channel before any audio processing."),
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
        10, "stage10", "Manual spot-check", "~20 random clips per source, human review before promotion.", implemented=False
    ),
]

STAGE_BY_KEY: Dict[str, StageInfo] = {s.key: s for s in STAGES}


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


def build_stage_configs(run_dir: Path, drive_folder_url: str = "") -> Dict[str, Dict[str, Any]]:
    """Load each implemented stage's YAML config (respecting any tuned
    thresholds) and redirect its manifest/log/output paths under `run_dir`
    so concurrent frontend runs never collide."""
    run_dir = Path(run_dir)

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

    return {
        "stage1": stage1_config,
        "stage2": stage2_config,
        "stage3": stage3_config,
        "stage4": stage4_config,
        "stage5": stage5_config,
        "stage6": stage6_config,
        "stage7": stage7_config,
        "stage8": stage8_config,
        "stage9": stage9_config,
    }


def run_single_stage(
    stage_key: str,
    run_dir: Path,
    configs: Dict[str, Dict[str, Any]],
    input_kind: str,
    dry_run: bool = False,
    zip_path: Optional[Path] = None,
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
        if stage_key == "stage1":
            if input_kind != "drive":
                raise ValueError("stage1 only runs for Drive-folder input")
            summary = run_stage1(configs["stage1"], dry_run=dry_run)
        elif stage_key == "stage2":
            if input_kind == "drive":
                audio_dir = Path(configs["stage1"]["output_dir"])
            else:
                audio_dir = run_dir / "raw" / "uploaded"
                if not audio_dir.exists():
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
    if stage_key == "stage1":
        return input_kind == "drive"
    if stage_key == "stage2":
        if input_kind == "drive":
            audio_dir = Path(configs["stage1"]["output_dir"])
            return audio_dir.is_dir() and any(audio_dir.iterdir())
        return (run_dir / "raw" / "uploaded").is_dir() or uploaded_zip_path(run_dir).exists()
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
    return False


def run_pipeline(
    run_dir: Path,
    input_kind: str,
    drive_folder_url: str = "",
    zip_path: Optional[Path] = None,
    dry_run: bool = False,
    on_stage_start: Optional[Callable[[str], None]] = None,
    on_stage_done: Optional[Callable[[str, Dict[str, int]], None]] = None,
    on_stage_skipped: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Dict[str, int]]:
    """Run stage1 (if input_kind == "drive") -> stage2 -> stage3 -> stage4 ->
    stage5 -> stage6 -> stage7 -> stage8 -> stage9 against a run-scoped set
    of configs, calling the on_stage_* hooks so a UI can reflect per-stage
    progress. Stops at the first failing stage, raising PipelineError with
    the failing stage's key.
    """
    if input_kind not in ("drive", "zip"):
        raise ValueError(f"unknown input_kind: {input_kind!r}")

    run_dir = Path(run_dir)
    configs = build_stage_configs(run_dir, drive_folder_url)
    results: Dict[str, Dict[str, int]] = {}

    if input_kind == "drive":
        if on_stage_start:
            on_stage_start("stage1")
        summary = run_single_stage("stage1", run_dir, configs, input_kind, dry_run=dry_run)
        results["stage1"] = summary
        if on_stage_done:
            on_stage_done("stage1", summary)
    else:
        if on_stage_skipped:
            on_stage_skipped("stage1", "skipped: zip upload doesn't go through Drive-filename dedup")
        if zip_path is None:
            raise ValueError("zip_path is required when input_kind == 'zip'")

    if on_stage_start:
        on_stage_start("stage2")
    summary = run_single_stage("stage2", run_dir, configs, input_kind, dry_run=dry_run, zip_path=zip_path)
    results["stage2"] = summary
    if on_stage_done:
        on_stage_done("stage2", summary)

    if on_stage_start:
        on_stage_start("stage3")
    summary = run_single_stage("stage3", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage3"] = summary
    if on_stage_done:
        on_stage_done("stage3", summary)

    if on_stage_start:
        on_stage_start("stage4")
    summary = run_single_stage("stage4", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage4"] = summary
    if on_stage_done:
        on_stage_done("stage4", summary)

    if on_stage_start:
        on_stage_start("stage5")
    summary = run_single_stage("stage5", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage5"] = summary
    if on_stage_done:
        on_stage_done("stage5", summary)

    if on_stage_start:
        on_stage_start("stage6")
    summary = run_single_stage("stage6", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage6"] = summary
    if on_stage_done:
        on_stage_done("stage6", summary)

    if on_stage_start:
        on_stage_start("stage7")
    summary = run_single_stage("stage7", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage7"] = summary
    if on_stage_done:
        on_stage_done("stage7", summary)

    if on_stage_start:
        on_stage_start("stage8")
    summary = run_single_stage("stage8", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage8"] = summary
    if on_stage_done:
        on_stage_done("stage8", summary)

    if on_stage_start:
        on_stage_start("stage9")
    summary = run_single_stage("stage9", run_dir, configs, input_kind, dry_run=dry_run)
    results["stage9"] = summary
    if on_stage_done:
        on_stage_done("stage9", summary)

    return results
