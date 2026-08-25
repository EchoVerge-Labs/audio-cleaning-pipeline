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

Running the whole sheet
-----------------------
One Dagster run is one **batch**, not one video and not the whole sheet.
`stage0_sheet_intake` takes the first `batch_size` pending rows and no
more, and the run cleans and publishes exactly those.

Draining the backlog is then a matter of running the job repeatedly, which
`drain_sheet_sensor` (see definitions.py) does. That works because **the
sheet is the queue**: stage 10 ticks `preprocess_check` only after a
video's clips are safely in Drive, so the next batch naturally picks up
where the last one stopped, and a batch that dies halfway leaves its rows
unticked to be retried rather than half-recorded as done. No partition
bookkeeping, and no state that can disagree with the sheet.

Batch size is a trade-off, not a preference: every ML stage reloads its
model per run (TensorFlow, SpeechBrain, pyannote, ONNX -- together a
minute or two), so tiny batches spend most of their time loading models,
while huge batches hold more raw audio on disk at once and lose more work
when one dies. A few dozen rows is the useful range.
"""

# No `from __future__ import annotations` here: dagster's op-context
# validation inspects the `context` parameter's real annotation object and
# rejects a stringified (PEP 563 postponed) one, even when it's the
# correct class.
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from dagster import (
    AssetExecutionContext,
    Config,
    MaterializeResult,
    MetadataValue,
    RetryPolicy,
    asset,
)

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

# Stages that reach the network (Drive, Google Sheets, model downloads) or
# load a large model, both of which fail transiently in ways a retry
# genuinely fixes. Deliberately not applied to the pure-CPU stages: there,
# a failure is a bug or a bad file, and retrying just hides it.
NETWORK_RETRY = RetryPolicy(max_retries=3, delay=30)


class BatchConfig(Config):
    """How many pending sheet rows one Dagster run takes.

    None means "every pending row", which is almost never what you want
    against a live sheet -- the backlog is thousands of rows and hundreds
    of gigabytes of intermediate audio. Set it in the launchpad, or leave
    the default and let the sensor run batch after batch.
    """

    batch_size: Optional[int] = 25


class CleanupConfig(Config):
    """Whether to delete a published batch's local audio after stage 10.

    Off by default, for two reasons. The obvious one is that deleting
    audio is irreversible. The subtler one is that CLAUDE.md puts a
    **manual spot-check** before promotion -- roughly 20 clips per source,
    reviewed by a person -- and the local clips are what you review. Turn
    this on only once you've decided the loop runs unattended, and know
    that you're trading the spot-check for disk space.

    Only files belonging to groups stage 10 actually published are
    removed; anything it dropped is left alone, since that work would
    otherwise have to be redone.
    """

    enabled: bool = False


def _result(context: AssetExecutionContext, stage_key: str, summary: Dict[str, int]) -> MaterializeResult:
    context.log.info(f"{stage_key} summary: {summary}")
    return MaterializeResult(metadata={k: MetadataValue.int(v) for k, v in summary.items()})


@asset(
    group_name=GROUP_NAME,
    retry_policy=NETWORK_RETRY,
    description=(
        "Sheet intake: download the raw audio for the next `batch_size` tracking-sheet rows whose "
        "preprocess_check is unset, stamping each one's language and genre onto the manifest."
    ),
)
def stage0_sheet_intake(context: AssetExecutionContext, config: BatchConfig) -> MaterializeResult:
    """Take one batch off the front of the queue.

    `batch_size` overrides `max_rows` from configs/stage0.yaml, so the same
    config file serves a one-row CLI test and a 25-row Dagster batch
    without either having to edit it. Rows are only ever *taken* here --
    they're marked done by stage 10, at the far end of the run.
    """
    stage0_config = load_stage0_config(CONFIG_DIR / "stage0.yaml")
    if config.batch_size is not None:
        stage0_config["max_rows"] = config.batch_size
    context.log.info(f"stage0 taking up to {stage0_config['max_rows']} pending row(s)")

    summary = run_stage0(stage0_config)
    return _result(context, "stage0", summary)


@asset(group_name=GROUP_NAME, retry_policy=NETWORK_RETRY, description="Video-level dedup: collapse reuploads via id/title/channel hash before any per-file audio processing.")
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


@asset(deps=[stage9_quality_tag], group_name=GROUP_NAME, retry_policy=NETWORK_RETRY, description="Publish + sheet writeback: upload each video's clips to Pre Processed Data/<Language>/<Genre>/, then tick preprocess_check and write the folder link back to its sheet row. Only meaningful downstream of stage 0; run the manual spot-check first.")
def stage10_publish(context: AssetExecutionContext) -> MaterializeResult:
    stage9_config = load_stage9_config(CONFIG_DIR / "stage9.yaml")
    config = load_stage10_config(CONFIG_DIR / "stage10.yaml")
    input_manifest = Path(stage9_config["output_manifest_path"])
    summary = run_stage10(input_manifest, config)
    return _result(context, "stage10", summary)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _published_video_ids(stage10_manifest: Path) -> Set[str]:
    """Videos stage 10 got all the way into Drive.

    Its manifest only gets a row per group that passed, so every row here
    is a video whose clips are safely uploaded -- which is exactly the set
    whose local audio is now redundant. A group stage 10 dropped is absent,
    and its files survive.
    """
    return {str(r.get("source_video_id") or "") for r in _read_jsonl(stage10_manifest)} - {""}


def _batch_files_to_remove(published: Set[str], stage0_manifest: Path, stage9_manifest: Path) -> List[Path]:
    """Every local audio file belonging to a published video.

    Three generations of the same audio: stage 0's raw download, stage 3's
    normalized copy (each clip's `parent_local_path`), and stage 4's clips.
    All three are reproducible from Drive and the sheet; the manifests and
    dropped-logs are not, and are never touched.
    """
    paths: List[Path] = []
    for record in _read_jsonl(stage0_manifest):
        if str(record.get("source_video_id") or "") in published and record.get("local_path"):
            paths.append(Path(record["local_path"]))

    for record in _read_jsonl(stage9_manifest):
        if str(record.get("source_video_id") or "") not in published:
            continue
        for key in ("local_path", "parent_local_path"):
            if record.get(key):
                paths.append(Path(record[key]))

    # dict.fromkeys: de-duplicate (every clip names the same parent) while
    # keeping a stable order for the log.
    return list(dict.fromkeys(paths))


@asset(
    deps=[stage10_publish],
    group_name=GROUP_NAME,
    description=(
        "Delete the local audio of every video stage 10 published, so a long drain doesn't fill the "
        "disk. Off by default -- CLAUDE.md's manual spot-check reviews these very files."
    ),
)
def cleanup_published_batch(context: AssetExecutionContext, config: CleanupConfig) -> MaterializeResult:
    """Free the disk a published batch is still holding.

    Two thousand hours of source audio becomes roughly a quarter-terabyte
    three times over (raw download, normalized copy, clips), so an
    unattended drain that never deletes anything stops on a full disk long
    before it stops on an empty sheet.

    Deletes only what stage 10 confirmed uploaded. Manifests and
    dropped-logs stay: they're the audit trail, they're small, and unlike
    the audio they can't be re-fetched.
    """
    if not config.enabled:
        context.log.info(
            "cleanup disabled -- local clips kept for the manual spot-check. "
            "Set enabled: true once the loop runs unattended."
        )
        return MaterializeResult(metadata={"removed_files": MetadataValue.int(0), "enabled": MetadataValue.bool(False)})

    stage0_config = load_stage0_config(CONFIG_DIR / "stage0.yaml")
    stage9_config = load_stage9_config(CONFIG_DIR / "stage9.yaml")
    stage10_config = load_stage10_config(CONFIG_DIR / "stage10.yaml")

    published = _published_video_ids(Path(stage10_config["output_manifest_path"]))
    if not published:
        context.log.warning("stage 10 published nothing this batch -- leaving every local file alone")
        return MaterializeResult(metadata={"removed_files": MetadataValue.int(0)})

    removed = 0
    freed_bytes = 0
    for path in _batch_files_to_remove(
        published, Path(stage0_config["manifest_path"]), Path(stage9_config["output_manifest_path"])
    ):
        try:
            if path.is_file():
                freed_bytes += path.stat().st_size
                path.unlink()
                removed += 1
        except OSError as exc:
            # A file already gone, or held open by something else, is not
            # worth failing a batch that otherwise published cleanly.
            context.log.warning(f"couldn't remove {path}: {exc}")

    # The sidecars staged for upload are this stage's own scratch, and are
    # regenerated per run rather than being anyone's audit trail.
    sidecar_dir = Path(stage10_config["sidecar_dir"])
    if sidecar_dir.is_dir():
        shutil.rmtree(sidecar_dir, ignore_errors=True)

    context.log.info(f"removed {removed} file(s), freeing {freed_bytes / 1e9:.2f} GB")
    return MaterializeResult(
        metadata={
            "removed_files": MetadataValue.int(removed),
            "freed_gb": MetadataValue.float(round(freed_bytes / 1e9, 3)),
            "videos_published": MetadataValue.int(len(published)),
        }
    )
