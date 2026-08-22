"""Dagster entry point. Run `dagster dev` from the repo root (pyproject.toml's
[tool.dagster] points here) to get the UI, or `dagster asset materialize -m
src.orchestration.definitions --select "*"` to run the graph headlessly.

Stage 0 (sheet intake) and stage 1 (Drive-folder dedup) are alternative
front doors to the same stage 2, so `--select "*"` would run both. The two
jobs below pick one each instead: `sheet_pipeline_job` is the full
sheet-driven loop (0 -> 2..9 -> 10, publishing back to Drive and the
tracking sheet), and `drive_folder_pipeline_job` is the original
Drive-folder path (1 -> 2..9, no publish).
"""

from dagster import AssetSelection, Definitions, define_asset_job, load_assets_from_modules

from src.orchestration import assets

all_assets = load_assets_from_modules([assets])

sheet_pipeline_job = define_asset_job(
    name="sheet_pipeline_job",
    # `.downstream()` rather than a `"stage0_sheet_intake+"` selection
    # string: the `+` suffix reaches one level only, which would run
    # stage 2 and stop.
    selection=AssetSelection.assets(assets.stage0_sheet_intake).downstream(),
    description=(
        "Sheet-driven loop: read the tracking sheet for unprocessed rows, clean them through stages "
        "2-9, then upload the clips to Pre Processed Data/<Language>/<Genre>/ and tick each row."
    ),
)

drive_folder_pipeline_job = define_asset_job(
    name="drive_folder_pipeline_job",
    # Stage 10 is excluded rather than merely unselected: a Drive-folder
    # run's clips carry no language/genre, so publishing them has no
    # target folder to aim at. Built with the AssetSelection API rather
    # than a selection string, which has no subtraction syntax.
    selection=AssetSelection.assets(assets.stage1_video_dedup).downstream()
    - AssetSelection.assets(assets.stage10_publish),
    description="Original Drive-folder path: stages 1-9 against the configs/*.yaml paths, no sheet writeback.",
)

defs = Definitions(assets=all_assets, jobs=[sheet_pipeline_job, drive_folder_pipeline_job])
