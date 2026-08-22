"""Tests for the Dagster asset graph: correct stage1-9 asset keys and
dependency ordering. Doesn't materialize anything (that needs real configs
+ audio), just checks the graph Dagster builds from src/orchestration/assets.py."""

from __future__ import annotations

from dagster import AssetKey

from src.orchestration.definitions import defs

EXPECTED_CHAIN = [
    "stage1_video_dedup",
    "stage2_sanity_check",
    "stage3_format_loudness",
    "stage4_vad_segment",
    "stage5_speech_music",
    "stage6_language_tagging",
    "stage7_speaker_diarization",
    "stage8_segment_dedup",
    "stage9_quality_tag",
]


def test_all_seven_stage_assets_are_registered():
    asset_graph = defs.resolve_asset_graph()
    keys = {key.to_user_string() for key in asset_graph.get_all_asset_keys()}
    assert keys == set(EXPECTED_CHAIN)


def test_assets_are_chained_in_pipeline_order():
    asset_graph = defs.resolve_asset_graph()
    for upstream_name, downstream_name in zip(EXPECTED_CHAIN, EXPECTED_CHAIN[1:]):
        node = asset_graph.get(AssetKey(downstream_name))
        assert node.parent_keys == {AssetKey(upstream_name)}


def test_first_stage_has_no_upstream_dependency():
    asset_graph = defs.resolve_asset_graph()
    node = asset_graph.get(AssetKey(EXPECTED_CHAIN[0]))
    assert node.parent_keys == set()


def test_pipeline_job_covers_all_assets():
    job = defs.resolve_job_def("audio_cleaning_pipeline_job")
    keys = {key.to_user_string() for key in job.asset_layer.asset_graph.get_all_asset_keys()}
    assert keys == set(EXPECTED_CHAIN)
