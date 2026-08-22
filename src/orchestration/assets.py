"""Dagster software-defined assets for stages 0-10.

Each asset does nothing but load that stage's own configs/stageN.yaml and
call its existing load_config()/process() -- the exact same functions the
standalone `python -m src.stageN` entrypoint and the Streamlit frontend
(app/pipeline_runner.py) already call. Dagster only adds asset-dependency
ordering, run history, and observability on top of that; no stage's logic,
config schema, or "tag don't drop" behavior changes.

Stage 0 (sheet intake) and stage 1 (Drive-folder dedup) are two front
doors to the same stage 2, so they're *not* chained to each other: stage 2
depends on both, and materializing a subset picks which door a run comes
through (`--select "stage0_sheet_intake+"` for the sheet-driven path,
`--select "stage1_video_dedup+"` for the Drive-folder one). Stage 10
publishes to Drive and writes back to the tracking sheet, so it only makes
sense downstream of stage 0 -- materializing it after a stage 1 run logs
every group as `missing_sheet_metadata` rather than guessing a target
folder. CLAUDE.md's stage 10 manual spot-check is still a human step that
belongs before it.

Each asset re-derives its input path from the *upstream* stage's own
config rather than hardcoding a path, so editing a config's output
location doesn't silently desync the graph -- same principle
build_stage_configs() in app/pipeline_runner.py follows for the frontend.
"""

# No `from __future__ import annotations` here: dagster's op-context
# validation inspects the `context` parameter's real annotation object and
# rejects a stringified (PEP 563 postponed) one, even when it's the
# correct class.
from pathlib import Path
from typing import Dict

from dagster import AssetExecutionContext, MaterializeResult, MetadataValue, asset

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

CONFIG_DIR = Path("configs")
GROUP_NAME = "audio_cleaning_pipeline"


def _result(context: AssetExecutionContext, stage_key: str, summary: Dict[str, int]) -> MaterializeResult:
    context.log.info(f"{stage_key} summary: {summary}")
    return MaterializeResult(metadata={k: MetadataValue.int(v) for k, v in summary.items()})


@asset(group_name=GROUP_NAME, description="Sheet intake: download the raw audio for every tracking-sheet row whose preprocess_check is unset, stamping each one's language and genre onto the manifest.")
def stage0_sheet_intake(context: AssetExecutionContext) -> MaterializeResult:
    config = load_stage0_config(CONFIG_DIR / "stage0.yaml")
    summary = run_stage0(config)
    return _result(context, "stage0", summary)


@asset(group_name=GROUP_NAME, description="Video-level dedup: collapse reuploads via id/title/channel hash before any per-file audio processing.")
def stage1_video_dedup(context: AssetExecutionContext) -> MaterializeResult:
    config = load_stage1_config(CONFIG_DIR / "stage1.yaml")
    summary = run_stage1(config)
    return _result(context, "stage1", summary)


@asset(deps=[stage0_sheet_intake, stage1_video_dedup], group_name=GROUP_NAME, description="Sanity + corruption check: drop corrupt or dead-silent files.")
def stage2_sanity_check(context: AssetExecutionContext) -> MaterializeResult:
    """Glob whichever front door's output directory this run actually used.

    Stage 0 and stage 1 are alternative entry points, and materializing
    one doesn't materialize the other, so the directory to glob is chosen
    by what's on disk rather than by which asset is upstream. Stage 2's
    `upstream_manifest_path` is pointed at the matching manifest so the
    metadata that stage's glob would otherwise drop (source_video_id,
    channel, and stage 0's language/genre) survives to stages 8-10.
    """
    stage0_config = load_stage0_config(CONFIG_DIR / "stage0.yaml")
    stage1_config = load_stage1_config(CONFIG_DIR / "stage1.yaml")
    config = load_stage2_config(CONFIG_DIR / "stage2.yaml")

    audio_dir, upstream_manifest = _resolve_stage2_input(stage0_config, stage1_config)
    context.log.info(f"stage2 globbing {audio_dir} (upstream manifest: {upstream_manifest})")
    config["upstream_manifest_path"] = str(upstream_manifest) if upstream_manifest else None

    summary = run_stage2(audio_dir, config)
    return _result(context, "stage2", summary)


def _resolve_stage2_input(stage0_config: Dict, stage1_config: Dict) -> tuple:
    """(audio_dir, upstream_manifest_path) for whichever front door ran.

    Prefers stage 0 when its manifest exists, since a sheet-driven run is
    the only one whose output stage 10 can publish; falls back to stage 1.
    """
    stage0_manifest = Path(stage0_config["manifest_path"])
    stage0_dir = Path(stage0_config["output_dir"])
    if stage0_manifest.exists() and stage0_dir.is_dir() and any(stage0_dir.iterdir()):
        return stage0_dir, stage0_manifest

    stage1_manifest = Path(stage1_config["manifest_path"])
    return Path(stage1_config["output_dir"]), stage1_manifest if stage1_manifest.exists() else None


@asset(deps=[stage2_sanity_check], group_name=GROUP_NAME, description="Format + loudness: normalize to a consistent LUFS target ahead of VAD.")
def stage3_format_loudness(context: AssetExecutionContext) -> MaterializeResult:
    stage2_config = load_stage2_config(CONFIG_DIR / "stage2.yaml")
    config = load_stage3_config(CONFIG_DIR / "stage3.yaml")
    input_manifest = Path(stage2_config["manifest_path"])
    summary = run_stage3(input_manifest, config)
    return _result(context, "stage3", summary)


@asset(deps=[stage3_format_loudness], group_name=GROUP_NAME, description="VAD + segmentation: bound clips to 1-20s via Silero VAD, sub-splitting at pauses, never mid-word.")
def stage4_vad_segment(context: AssetExecutionContext) -> MaterializeResult:
    stage3_config = load_stage3_config(CONFIG_DIR / "stage3.yaml")
    config = load_stage4_config(CONFIG_DIR / "stage4.yaml")
    input_manifest = Path(stage3_config["output_manifest_path"])
    summary = run_stage4(input_manifest, config)
    return _result(context, "stage4", summary)


@asset(deps=[stage4_vad_segment], group_name=GROUP_NAME, description="Speech vs music/noise: drop music/noise-only segments via inaSpeechSegmenter before language ID.")
def stage5_speech_music(context: AssetExecutionContext) -> MaterializeResult:
    stage4_config = load_stage4_config(CONFIG_DIR / "stage4.yaml")
    config = load_stage5_config(CONFIG_DIR / "stage5.yaml")
    input_manifest = Path(stage4_config["output_manifest_path"])
    summary = run_stage5(input_manifest, config)
    return _result(context, "stage5", summary)


@asset(deps=[stage5_speech_music], group_name=GROUP_NAME, description="Language tagging (VoxLingua107): tags matrix_language/code_mix/embedded_languages; only drops genuinely off-target language, never code-mixed Sinhala/Tamil.")
def stage6_language_tagging(context: AssetExecutionContext) -> MaterializeResult:
    stage5_config = load_stage5_config(CONFIG_DIR / "stage5.yaml")
    config = load_stage6_config(CONFIG_DIR / "stage6.yaml")
    input_manifest = Path(stage5_config["output_manifest_path"])
    summary = run_stage6(input_manifest, config)
    return _result(context, "stage6", summary)


@asset(deps=[stage6_language_tagging], group_name=GROUP_NAME, description="Speaker diarization (pyannote-audio): tags overlap_flag; overlap is metadata, never a reason to drop.")
def stage7_speaker_diarization(context: AssetExecutionContext) -> MaterializeResult:
    stage6_config = load_stage6_config(CONFIG_DIR / "stage6.yaml")
    config = load_stage7_config(CONFIG_DIR / "stage7.yaml")
    input_manifest = Path(stage6_config["output_manifest_path"])
    summary = run_stage7(input_manifest, config)
    return _result(context, "stage7", summary)


@asset(deps=[stage7_speaker_diarization], group_name=GROUP_NAME, description="Segment-level dedup: catch repeated intros/jingles via a spectral fingerprint, grouped by channel.")
def stage8_segment_dedup(context: AssetExecutionContext) -> MaterializeResult:
    stage7_config = load_stage7_config(CONFIG_DIR / "stage7.yaml")
    config = load_stage8_config(CONFIG_DIR / "stage8.yaml")
    input_manifest = Path(stage7_config["output_manifest_path"])
    summary = run_stage8(input_manifest, config)
    return _result(context, "stage8", summary)


@asset(deps=[stage8_segment_dedup], group_name=GROUP_NAME, description="Quality tag (DNSMOS): tags quality_score; never a filter, downstream training decides how to use it.")
def stage9_quality_tag(context: AssetExecutionContext) -> MaterializeResult:
    stage8_config = load_stage8_config(CONFIG_DIR / "stage8.yaml")
    config = load_stage9_config(CONFIG_DIR / "stage9.yaml")
    input_manifest = Path(stage8_config["output_manifest_path"])
    summary = run_stage9(input_manifest, config)
    return _result(context, "stage9", summary)


@asset(deps=[stage9_quality_tag], group_name=GROUP_NAME, description="Publish + sheet writeback: upload each video's clips to Pre Processed Data/<Language>/<Genre>/, then tick preprocess_check and write the folder link back to its sheet row. Only meaningful downstream of stage 0; run the manual spot-check first.")
def stage10_publish(context: AssetExecutionContext) -> MaterializeResult:
    stage9_config = load_stage9_config(CONFIG_DIR / "stage9.yaml")
    config = load_stage10_config(CONFIG_DIR / "stage10.yaml")
    input_manifest = Path(stage9_config["output_manifest_path"])
    summary = run_stage10(input_manifest, config)
    return _result(context, "stage10", summary)
