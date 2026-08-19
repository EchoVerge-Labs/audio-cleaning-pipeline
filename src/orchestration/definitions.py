"""Dagster entry point. Run `dagster dev` from the repo root (pyproject.toml's
[tool.dagster] points here) to get the UI, or `dagster asset materialize -m
src.orchestration.definitions --select "*"` to run the full stage1-7 graph
headlessly.
"""

from dagster import Definitions, define_asset_job, load_assets_from_modules

from src.orchestration import assets

all_assets = load_assets_from_modules([assets])

audio_cleaning_pipeline_job = define_asset_job(
    name="audio_cleaning_pipeline_job",
    selection="*",
    description="Runs stages 1-7 in order against the configs/*.yaml paths, same as the CLI/Streamlit entrypoints.",
)

defs = Definitions(assets=all_assets, jobs=[audio_cleaning_pipeline_job])
