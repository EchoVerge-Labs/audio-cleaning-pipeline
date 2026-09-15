"""Separate Dagster jobs for import/review and explicitly approved publishing.

Run: dagster dev -m src.orchestration.worldspeech
The existing YouTube assets, sensor and cleanup graph are unchanged.
"""

from pathlib import Path

from dagster import Config, Definitions, OpExecutionContext, job, op

from src.worldspeech.config import load_config
from src.worldspeech.pipeline import publish_approved, run_pipeline


class ImportConfig(Config):
    config_path: str = "configs/worldspeech.yaml"
    language_config: str = "si_lk"
    run_dir: str = ""
    resume: bool = False
    restart_from: str | None = None


class PublishConfig(Config):
    run_dir: str
    approved: bool = False
    rejected_ids: list[str] = []


@op
def import_worldspeech(context: OpExecutionContext, config: ImportConfig):
    settings = load_config(Path(config.config_path))
    settings["dataset"]["language_config"] = config.language_config
    summary = run_pipeline(
        settings,
        Path(config.run_dir) if config.run_dir else None,
        resume=config.resume,
        restart_from=config.restart_from,
        progress=lambda stage, values: context.log.info(f"{stage}: {values}"),
    )
    context.add_output_metadata({"run_dir": summary["run_dir"], "manifest": summary["manifest"]})
    return summary


@op
def publish_worldspeech(context: OpExecutionContext, config: PublishConfig):
    summary = publish_approved(
        Path(config.run_dir), approved=config.approved, rejected_ids=config.rejected_ids
    )
    if summary["dropped"]:
        raise RuntimeError(f"WorldSpeech publishing incomplete: {summary}")
    return summary


@job
def worldspeech_import_job():
    import_worldspeech()


@job
def worldspeech_publish_job():
    publish_worldspeech()


defs = Definitions(jobs=[worldspeech_import_job, worldspeech_publish_job])
