"""Dagster entry point. Run `dagster dev` from the repo root (pyproject.toml's
[tool.dagster] points here) to get the UI, or `dagster asset materialize -m
src.orchestration.definitions --select "*"` to run the graph headlessly.

Stage 0 (sheet intake) and stage 1 (Drive-folder dedup) are alternative
front doors to the same stage 2, so `--select "*"` would run both. The two
jobs below pick one each instead: `sheet_pipeline_job` is the full
sheet-driven loop (0 -> 2..9 -> 10, publishing back to Drive and the
tracking sheet), and `drive_folder_pipeline_job` is the original
Drive-folder path (1 -> 2..9, no publish).

One run of `sheet_pipeline_job` is one **batch** of sheet rows, not the
whole sheet (see assets.py). `drain_sheet_sensor` turns that into a way to
work through the whole backlog: while rows are still pending and no batch
is already running, it launches the next one. It ships **stopped** --
start it from the UI's Automation tab when you actually want the machine
grinding through thousands of videos unattended.

The one-batch-at-a-time rule matters and is enforced twice: the sensor
won't launch while a run is in flight, and `max_concurrent_runs` in
dagster.yaml stops anything else from doing so either. Two concurrent
batches would fight over the same configs/*.yaml manifest paths and over
one machine's memory, and would take the same rows off a queue whose
"taken" marker isn't written until the very end.
"""

from dagster import (
    AssetSelection,
    DagsterRunStatus,
    DefaultSensorStatus,
    Definitions,
    RunRequest,
    RunsFilter,
    SensorEvaluationContext,
    SkipReason,
    define_asset_job,
    load_assets_from_modules,
    sensor,
)

from src.orchestration import assets
from src.stage0_sheet_intake.sheet_intake import count_pending_rows
from src.stage0_sheet_intake.sheet_intake import load_config as load_stage0_config

all_assets = load_assets_from_modules([assets])

# Statuses that mean "a batch is already using the machine". CANCELING is
# included: its stage may still be mid-write to a shared manifest path.
ACTIVE_RUN_STATUSES = [
    DagsterRunStatus.QUEUED,
    DagsterRunStatus.NOT_STARTED,
    DagsterRunStatus.STARTING,
    DagsterRunStatus.STARTED,
    DagsterRunStatus.CANCELING,
]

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
    #
    # Cleanup goes with it. It's downstream of stage 10, so subtracting
    # stage 10 alone would leave a cleanup that deletes clips against a
    # stale stage10 manifest from some earlier sheet run -- exactly the
    # kind of quiet data loss the whole selection is meant to prevent.
    selection=AssetSelection.assets(assets.stage1_video_dedup).downstream()
    - AssetSelection.assets(assets.stage10_publish)
    - AssetSelection.assets(assets.cleanup_published_batch),
    description="Original Drive-folder path: stages 1-9 against the configs/*.yaml paths, no sheet writeback.",
)

@sensor(
    job=sheet_pipeline_job,
    # Batches take tens of minutes; a tighter interval would just be
    # spreadsheet reads that answer the same question.
    minimum_interval_seconds=600,
    # Stopped until someone turns it on. An unattended loop that publishes
    # to Drive and edits the tracking sheet should never start itself
    # because `dagster dev` happened to be running.
    default_status=DefaultSensorStatus.STOPPED,
    description="While the tracking sheet has pending rows and no batch is running, launch the next batch.",
)
def drain_sheet_sensor(context: SensorEvaluationContext):
    """Keep `sheet_pipeline_job` running until the sheet is empty.

    Deliberately has no cursor and no memory of which rows it has seen:
    the sheet *is* the state. A row is pending until stage 10 ticks it, so
    a batch that crashed leaves its rows pending and the next tick picks
    them straight back up -- and a row a human unticks by hand gets
    reprocessed, which is what unticking it is for.
    """
    active = context.instance.get_run_records(
        filters=RunsFilter(job_names=[sheet_pipeline_job.name], statuses=ACTIVE_RUN_STATUSES),
        limit=1,
    )
    if active:
        return SkipReason("a batch is still running -- one at a time, they share the manifest paths")

    try:
        pending = count_pending_rows(load_stage0_config(assets.CONFIG_DIR / "stage0.yaml"))
    except Exception as exc:
        # Never raise out of a sensor tick: a flaky sheet read or an
        # expired token would otherwise take the sensor itself down, and
        # the loop would need restarting by hand once it's fixed.
        return SkipReason(f"couldn't read the tracking sheet ({exc}) -- will try again next tick")

    if not pending:
        return SkipReason("no pending rows left in the tracking sheet")

    context.log.info(f"{pending} row(s) pending -- launching the next batch")
    # No run_key: every tick that finds work should launch a *new* batch,
    # not be deduplicated against the last one.
    return RunRequest(tags={"pending_rows": str(pending)})


defs = Definitions(
    assets=all_assets,
    jobs=[sheet_pipeline_job, drive_folder_pipeline_job],
    sensors=[drain_sheet_sensor],
)
