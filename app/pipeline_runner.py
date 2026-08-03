"""Pipeline orchestration for the Streamlit frontend.

Wires together whichever stages have an implementation (currently 1-3)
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

STAGE1_CONFIG_PATH = Path("configs/stage1.yaml")
STAGE2_CONFIG_PATH = Path("configs/stage2.yaml")
STAGE3_CONFIG_PATH = Path("configs/stage3.yaml")
STAGE4_CONFIG_PATH = Path("configs/stage4.yaml")


@dataclass
class StageInfo:
    number: int
    key: str
    name: str
    description: str
    implemented: bool = True


# All 10 stages from CLAUDE.md, in pipeline order. Only 1-4 have a runner
# wired up below; 5-9 are shown in the UI as not-yet-implemented, and 10
# (manual spot-check) is a human review step that isn't automated at all.
STAGES: list[StageInfo] = [
    StageInfo(1, "stage1", "Video-level dedup", "Collapse reuploads via id/title/channel before any audio processing."),
    StageInfo(2, "stage2", "Sanity + corruption check", "Drop corrupt or dead-silent files."),
    StageInfo(3, "stage3", "Format + loudness", "Normalize to a consistent LUFS target ahead of VAD."),
    StageInfo(4, "stage4", "VAD + segmentation", "Pack Silero VAD spans into 10-20s multi-sentence clips, cutting at pauses, never mid-word."),
    StageInfo(
        5, "stage5", "Speech vs music/noise", "Drop music/noise-only segments via inaSpeechSegmenter.", implemented=False
    ),
    StageInfo(
        6,
        "stage6",
        "Language tagging",
        "Tag matrix_language/code_mix with VoxLingua107 (never drops for code-mixing).",
        implemented=False,
    ),
    StageInfo(
        7, "stage7", "Speaker diarization", "Flag overlapping speech with pyannote-audio (tag, don't drop).", implemented=False
    ),
    StageInfo(
        8, "stage8", "Segment-level dedup", "Catch repeated intros/jingles via chromaprint/embeddings.", implemented=False
    ),
    StageInfo(9, "stage9", "Quality tag", "Tag DNSMOS/Brouhaha quality_score (tag, don't drop).", implemented=False),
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

    return {"stage1": stage1_config, "stage2": stage2_config, "stage3": stage3_config, "stage4": stage4_config}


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
    """Run stage1 (if input_kind == "drive") -> stage2 -> stage3 -> stage4
    against a run-scoped set of configs, calling the on_stage_* hooks so a
    UI can reflect per-stage progress. Stops at the first failing stage,
    raising PipelineError with the failing stage's key.
    """
    if input_kind not in ("drive", "zip"):
        raise ValueError(f"unknown input_kind: {input_kind!r}")

    run_dir = Path(run_dir)
    configs = build_stage_configs(run_dir, drive_folder_url)
    results: Dict[str, Dict[str, int]] = {}

    if input_kind == "drive":
        if on_stage_start:
            on_stage_start("stage1")
        try:
            summary = run_stage1(configs["stage1"], dry_run=dry_run)
        except Exception as exc:
            raise PipelineError("stage1", str(exc)) from exc
        results["stage1"] = summary
        if on_stage_done:
            on_stage_done("stage1", summary)
        stage2_audio_dir: Optional[Path] = Path(configs["stage1"]["output_dir"])
    else:
        if on_stage_skipped:
            on_stage_skipped("stage1", "skipped: zip upload doesn't go through Drive-filename dedup")
        if zip_path is None:
            raise ValueError("zip_path is required when input_kind == 'zip'")
        stage2_audio_dir = None  # extracted inside the stage2 try block below, so a bad zip fails as stage2

    if on_stage_start:
        on_stage_start("stage2")
    try:
        if stage2_audio_dir is None:
            stage2_audio_dir = extract_uploaded_zip(Path(zip_path), run_dir)
        summary = run_stage2(stage2_audio_dir, configs["stage2"], dry_run=dry_run)
    except Exception as exc:
        raise PipelineError("stage2", str(exc)) from exc
    results["stage2"] = summary
    if on_stage_done:
        on_stage_done("stage2", summary)

    if on_stage_start:
        on_stage_start("stage3")
    try:
        summary = run_stage3(Path(configs["stage2"]["manifest_path"]), configs["stage3"], dry_run=dry_run)
    except Exception as exc:
        raise PipelineError("stage3", str(exc)) from exc
    results["stage3"] = summary
    if on_stage_done:
        on_stage_done("stage3", summary)

    if on_stage_start:
        on_stage_start("stage4")
    try:
        summary = run_stage4(Path(configs["stage3"]["output_manifest_path"]), configs["stage4"], dry_run=dry_run)
    except Exception as exc:
        raise PipelineError("stage4", str(exc)) from exc
    results["stage4"] = summary
    if on_stage_done:
        on_stage_done("stage4", summary)

    return results
