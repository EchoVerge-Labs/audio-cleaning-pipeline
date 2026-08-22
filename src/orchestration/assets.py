"""Dagster software-defined assets for stages 1-9.

Each asset does nothing but load that stage's own configs/stageN.yaml and
call its existing load_config()/process() -- the exact same functions the
standalone `python -m src.stageN` entrypoint and the Streamlit frontend
(app/pipeline_runner.py) already call. Dagster only adds asset-dependency
ordering, run history, and observability on top of that; no stage's logic,
config schema, or "tag don't drop" behavior changes. Stage 10 (manual
spot-check) is a human review step with no code to wrap.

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

CONFIG_DIR = Path("configs")
GROUP_NAME = "audio_cleaning_pipeline"


def _result(context: AssetExecutionContext, stage_key: str, summary: Dict[str, int]) -> MaterializeResult:
    context.log.info(f"{stage_key} summary: {summary}")
    return MaterializeResult(metadata={k: MetadataValue.int(v) for k, v in summary.items()})


@asset(group_name=GROUP_NAME, description="Video-level dedup: collapse reuploads via id/title/channel hash before any per-file audio processing.")
def stage1_video_dedup(context: AssetExecutionContext) -> MaterializeResult:
    config = load_stage1_config(CONFIG_DIR / "stage1.yaml")
    summary = run_stage1(config)
    return _result(context, "stage1", summary)


@asset(deps=[stage1_video_dedup], group_name=GROUP_NAME, description="Sanity + corruption check: drop corrupt or dead-silent files.")
def stage2_sanity_check(context: AssetExecutionContext) -> MaterializeResult:
    stage1_config = load_stage1_config(CONFIG_DIR / "stage1.yaml")
    config = load_stage2_config(CONFIG_DIR / "stage2.yaml")
    audio_dir = Path(stage1_config["output_dir"])
    summary = run_stage2(audio_dir, config)
    return _result(context, "stage2", summary)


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
