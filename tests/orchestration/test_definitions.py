"""Tests for the Dagster asset graph: correct stage0-10 asset keys, the two
front doors into stage 2, and dependency ordering. Doesn't materialize
anything (that needs real configs + audio), just checks the graph Dagster
builds from src/orchestration/assets.py."""

from __future__ import annotations

from dagster import AssetKey

from src.orchestration.definitions import defs

# Stage 2 onwards is one linear chain regardless of which front door fed it.
EXPECTED_CHAIN = [
    "stage2_sanity_check",
    "stage3_format_loudness",
    "stage4_vad_segment",
    "stage5_speech_music",
    "stage6_language_tagging",
    "stage7_speaker_diarization",
    "stage8_segment_dedup",
    "stage9_quality_tag",
    "stage10_publish",
]

# The two alternative entry points. Neither depends on the other -- picking
# one is what selects the sheet-driven or Drive-folder path.
ENTRY_POINTS = ["stage0_sheet_intake", "stage1_video_dedup"]

# Not a stage: frees a published batch's local audio so a long unattended
# drain doesn't stop on a full disk. Sheet-driven runs only.
CLEANUP = "cleanup_published_batch"

ALL_ASSETS = set(ENTRY_POINTS) | set(EXPECTED_CHAIN) | {CLEANUP}


def test_all_stage_assets_are_registered():
    asset_graph = defs.resolve_asset_graph()
    keys = {key.to_user_string() for key in asset_graph.get_all_asset_keys()}
    assert keys == ALL_ASSETS


def test_assets_are_chained_in_pipeline_order():
    asset_graph = defs.resolve_asset_graph()
    for upstream_name, downstream_name in zip(EXPECTED_CHAIN, EXPECTED_CHAIN[1:]):
        node = asset_graph.get(AssetKey(downstream_name))
        assert node.parent_keys == {AssetKey(upstream_name)}


def test_entry_points_have_no_upstream_dependency():
    asset_graph = defs.resolve_asset_graph()
    for name in ENTRY_POINTS:
        assert asset_graph.get(AssetKey(name)).parent_keys == set()


def test_stage2_sits_downstream_of_both_front_doors():
    asset_graph = defs.resolve_asset_graph()
    node = asset_graph.get(AssetKey("stage2_sanity_check"))
    assert node.parent_keys == {AssetKey(name) for name in ENTRY_POINTS}


def _executable(job_name: str) -> set:
    """Assets a job actually materializes.

    Not `get_all_asset_keys()`: because stage 2 has both front doors as
    parents, each job's graph *contains* the other entry point as a
    non-executable stub. Only the executable set says what runs.
    """
    job = defs.resolve_job_def(job_name)
    return {key.to_user_string() for key in job.asset_layer.executable_asset_keys}


def test_sheet_job_runs_the_full_loop_including_publish():
    assert _executable("sheet_pipeline_job") == {"stage0_sheet_intake", CLEANUP} | set(EXPECTED_CHAIN)


def test_drive_job_stops_before_publish():
    # A Drive-folder run's clips carry no language/genre, so stage10 has no
    # target folder -- it must not be part of that job.
    keys = _executable("drive_folder_pipeline_job")
    assert "stage10_publish" not in keys
    assert keys == {"stage1_video_dedup"} | (set(EXPECTED_CHAIN) - {"stage10_publish"})


def test_neither_job_runs_the_other_front_door():
    assert "stage1_video_dedup" not in _executable("sheet_pipeline_job")
    assert "stage0_sheet_intake" not in _executable("drive_folder_pipeline_job")


# -- batching, cleanup, and the drain sensor ---------------------------


def test_cleanup_runs_in_the_sheet_job_but_never_the_drive_job():
    asset_graph = defs.resolve_asset_graph()
    jobs = {job.name: {k.to_user_string() for k in job.selection.resolve(asset_graph)} for job in defs.jobs}

    assert "cleanup_published_batch" in jobs["sheet_pipeline_job"]
    # It's downstream of stage 10, so subtracting stage 10 alone would
    # leave a cleanup deleting clips against a stale stage10 manifest.
    assert "cleanup_published_batch" not in jobs["drive_folder_pipeline_job"]
    assert "stage10_publish" not in jobs["drive_folder_pipeline_job"]


def test_the_drain_sensor_is_registered_and_ships_stopped():
    from dagster import DefaultSensorStatus

    (drain,) = [s for s in defs.sensors if s.name == "drain_sheet_sensor"]
    assert drain.job.name == "sheet_pipeline_job"
    # An unattended loop that publishes to Drive and edits the tracking
    # sheet must never start itself just because `dagster dev` is running.
    assert drain.default_status == DefaultSensorStatus.STOPPED


def test_stage0_takes_a_batch_size():
    from src.orchestration.assets import BatchConfig

    # The knob that stops one run trying to swallow the whole backlog.
    assert BatchConfig().batch_size == 25
    assert BatchConfig(batch_size=None).batch_size is None


def test_cleanup_is_off_by_default():
    from src.orchestration.assets import CleanupConfig

    # CLAUDE.md's manual spot-check reviews the very files this deletes.
    assert CleanupConfig().enabled is False
