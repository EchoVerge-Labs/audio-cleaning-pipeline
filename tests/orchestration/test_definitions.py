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

ALL_ASSETS = set(ENTRY_POINTS) | set(EXPECTED_CHAIN)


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
    assert _executable("sheet_pipeline_job") == {"stage0_sheet_intake"} | set(EXPECTED_CHAIN)


def test_drive_job_stops_before_publish():
    # A Drive-folder run's clips carry no language/genre, so stage10 has no
    # target folder -- it must not be part of that job.
    keys = _executable("drive_folder_pipeline_job")
    assert "stage10_publish" not in keys
    assert keys == {"stage1_video_dedup"} | (set(EXPECTED_CHAIN) - {"stage10_publish"})


def test_neither_job_runs_the_other_front_door():
    assert "stage1_video_dedup" not in _executable("sheet_pipeline_job")
    assert "stage0_sheet_intake" not in _executable("drive_folder_pipeline_job")
