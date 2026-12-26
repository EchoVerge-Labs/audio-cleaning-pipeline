"""WorldSpeech -> shared 3/5/6/7/8 -> explicit review -> Stage 10.

Never calls sheet intake, video dedup, VAD, duration packing, or DNSMOS.
Run directories are immutable inputs to the publishing action.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import shutil
import sqlite3
import tempfile
import uuid
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

import soundfile as sf
import yaml

from src.stage3_format_loudness import format_loudness as stage3
from src.stage5_speech_music import speech_music as stage5
from src.stage6_language_id import language_id as stage6
from src.stage7_speaker_diarization import speaker_diarization as stage7
from src.stage7_speaker_diarization.diarization_backend import DiarizationBackend
from src.stage10_publish import publish as stage10

from . import dedup, intake
from .checkpoints import RecordCache, atomic_text
from .config import load_config, validate_config
from .io import log_drop, read_manifest, reset_stage_drops, statistics, write_manifest
from .workers import predictions

STAGES = ("intake", "format", "speech", "language", "diarization", "dedup")


def enabled_stages(config):
    optional = {
        "speech": config["speech_validation"],
        "language": config["language_tagging"],
        "diarization": config.get("diarization", False),
        "dedup": config["dedup"]["enabled"],
    }
    return [stage for stage in STAGES if stage in ("intake", "format") or optional.get(stage)]


def _reset_from_stage(config, run_dir, stage):
    """Invalidate a suffix under the run lock; replay safely after interruption."""
    stages = enabled_stages(config)
    if stage not in stages:
        raise ValueError(f"Restart stage {stage!r} is unknown or disabled in this run")
    state_path = run_dir / "run_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed": {}}
    for earlier in stages[:stages.index(stage)]:
        manifest = run_dir / "manifests" / f"{earlier}.jsonl"
        if (not manifest.is_file() or
                hashlib.sha256(manifest.read_bytes()).hexdigest() != state["completed"].get(earlier)):
            raise ValueError(f"Cannot restart: saved {earlier} stage is incomplete or changed")
        for record in read_manifest(manifest):
            if not Path(record["local_path"]).is_file():
                raise FileNotFoundError(f"Saved {earlier} audio is missing: {record['local_path']}")
    affected = STAGES[STAGES.index(stage):]
    # Persist intent before invalidation so ordinary Resume can finish a reset.
    pending = run_dir / "restart_pending.json"
    atomic_text(pending, json.dumps({"stage": stage}))
    (run_dir / "summary.json").unlink(missing_ok=True)
    (run_dir / "manifests" / "review.jsonl").unlink(missing_ok=True)
    drops = dict(zip(STAGES, ("worldspeech_intake", stage3.STAGE_NAME,
                             stage5.STAGE_NAME, stage6.STAGE_NAME,
                             stage7.STAGE_NAME, "stage8_dedup_segment")))
    for name in affected:
        for suffix in (".jsonl", ".pending.jsonl"):
            (run_dir / "manifests" / f"{name}{suffix}").unlink(missing_ok=True)
        state["completed"].pop(name, None)
        reset_stage_drops(config, run_dir, drops[name])
    if "diarization" in affected:
        (run_dir / "diarization_dropped.jsonl").unlink(missing_ok=True)
    reset_stage_drops(config, run_dir, "worldspeech_review")
    database = run_dir / "checkpoints.sqlite3"
    if database.exists():
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.executemany("DELETE FROM results WHERE stage=?",
                                   [("dedup_fingerprint" if name == "dedup" else name,)
                                    for name in affected])
    atomic_text(state_path, json.dumps({"completed": state["completed"]}, indent=2))
    pending.unlink()


def stage_configs(config, run_dir):
    format_config = stage3.load_config(Path(config["stages"]["format_config"]))
    format_config.update(
        target_sample_rate=config["audio"]["sample_rate"],
        target_channels=config["audio"]["channels"],
        output_format="wav",
    )
    diarization_config = stage7.load_config(Path(config["stages"]["diarization_config"]))
    diarization_config.update(
        output_manifest_path=str(run_dir / "manifests" / "diarization.jsonl"),
        dropped_log_path=str(run_dir / "diarization_dropped.jsonl"),
    )
    publish_config = stage10.load_config(Path(config["stages"]["publish_config"]))
    publish_config.update(
        output_manifest_path=str(run_dir / "manifests" / "published.jsonl"),
        sidecar_dir=str(run_dir / "sidecars"),
    )
    return format_config, diarization_config, publish_config


def normalize(manifest, config, run_dir, settings, progress=None):
    output = run_dir / "audio"
    output.mkdir(parents=True, exist_ok=True)
    cache = RecordCache(run_dir, "format", settings)

    def convert(record):
        with tempfile.TemporaryDirectory() as directory:
            converted = Path(directory) / "converted.wav"
            stage3._ffmpeg_convert(
                Path(record["local_path"]),
                converted,
                settings["target_sample_rate"],
                settings["target_channels"],
                settings["ffmpeg_binary"],
            )
            data, rate = sf.read(converted, dtype="float32")
            result = stage3.measure_and_normalize(
                data, rate, settings["target_lufs"], settings["peak_ceiling"]
            )
        destination = output / Path(record["local_path"]).name
        temporary = destination.with_suffix(".pending.wav")
        sf.write(
            temporary, result.data, result.sample_rate, format="WAV", subtype="PCM_16"
        )
        temporary.replace(destination)
        return {
            **record,
            "local_path": str(destination.resolve()),
            "duration_s": len(result.data) / result.sample_rate,
            "sample_rate": result.sample_rate,
            "channels": settings["target_channels"],
            "pcm_bits": config["audio"]["pcm_bits"],
            "input_lufs": float(result.input_lufs),
            "output_lufs": float(result.output_lufs),
            "gain_db": float(result.gain_db),
            "audio_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }

    kept = []
    for index, record in enumerate(read_manifest(manifest), start=1):
        if progress:
            progress(
                "format",
                {
                    "record": index,
                    "source_dataset_id": record["source_dataset_id"],
                    "state": "running",
                },
            )
        try:
            kept.append(cache.call(record, lambda record=record: convert(record)))
        except (stage3.LoudnessError, OSError, ValueError, RuntimeError) as exc:
            log_drop(
                config,
                run_dir,
                record,
                stage3.STAGE_NAME,
                getattr(exc, "reason", "normalization_failed"),
                detail=str(exc),
            )
        if progress:
            progress("format", {"records": len(kept)})
    return write_manifest(run_dir / "manifests" / "format.jsonl", kept)


def validate_speech(manifest, config, run_dir, backend=None, progress=None):
    records = read_manifest(manifest)
    if not records:
        return write_manifest(run_dir / "manifests" / "speech.jsonl", [])
    settings = stage5.load_config(Path(config["stages"]["speech_config"]))
    # Gender classification is optional metadata and doubles the model work;
    # WorldSpeech defaults to speech validation only unless explicitly enabled.
    detect_gender = config.get("speech", {}).get("detect_gender", False)
    cache = RecordCache(run_dir, "speech", {**settings, "detect_gender": detect_gender})

    settings = {**settings, "detect_gender": detect_gender}
    kept = []
    for record, spans in predictions(
        records, "speech", settings, cache, backend, progress
    ):
        ratio, durations = stage5.classify_speech_ratio(spans)
        rejected = (
            ratio <= 0
            if config["speech"]["reject_zero_speech_only"]
            else ratio < settings["min_speech_ratio"]
        )
        if rejected:
            log_drop(
                config,
                run_dir,
                record,
                stage5.STAGE_NAME,
                stage5._dominant_non_speech_reason(durations),
                speech_ratio=ratio,
            )
            continue
        kept.append(
            {
                **record,
                "speech_ratio": ratio,
                **stage5.label_ratios(durations, {"music": "music_ratio", "noise": "noise_ratio"}),
                **stage5.gender_durations(durations),
            }
        )
    return write_manifest(run_dir / "manifests" / "speech.jsonl", kept)


def tag_language(manifest, config, run_dir, backend=None, progress=None):
    records = read_manifest(manifest)
    if not records:
        return write_manifest(run_dir / "manifests" / "language.jsonl", [])
    settings = stage6.load_config(Path(config["stages"]["language_config"]))
    # Predictions cached before the expected language was always scored may lack
    # it, so they must not be reused.
    cache = RecordCache(run_dir, "language", {**settings, "scores_include_expected": True})

    kept = []
    for record, scores in predictions(
        records, "language", settings, cache, backend, progress
    ):
        # The dataset states each clip's language, so it is the prior, exactly as
        # the sheet's language is for YouTube clips: ambiguous clips are kept and
        # flagged, only clear evidence of another language drops one.
        expected = record["expected_matrix_language"]
        tags, reason = stage6.tag_with_expected(
            scores,
            expected,
            set(settings["target_languages"]),
            settings["min_confidence"],
            settings["embedded_language_ratio"],
            settings["expected_language_min_prob"],
            settings["off_target_min_confidence"],
            (settings.get("confusable_languages") or {}).get(expected, []),
        )
        review_reason = tags["langid_review_reason"] if tags else reason
        uncertain = review_reason in ("low_confidence", "no_language_detected")
        if reason == "off_target_language" or (uncertain and not config["language"]["keep_uncertain"]):
            log_drop(config, run_dir, record, stage6.STAGE_NAME, review_reason, language_scores=scores)
            continue
        out = {**record, **(tags or {}), "language_scores": scores}
        if review_reason:
            out["language_review_reason"] = review_reason
        if tags:
            out["language_matches_source"] = tags["detected_language"] == expected
        kept.append(out)
    return write_manifest(run_dir / "manifests" / "language.jsonl", kept)


def diarize(manifest, config, run_dir, settings, backend=None, progress=None):
    """Add speaker count and overlap metadata when diarization is enabled."""
    output = Path(settings["output_manifest_path"])
    cache = RecordCache(run_dir, "diarization", settings)
    records = {record["local_path"]: record for record in read_manifest(manifest)}
    record_numbers = {path: index for index, path in enumerate(records, start=1)}
    details = {"phase": "starting", "device": "not loaded", "model_load_s": 0.0}
    totals = {"backend_s": 0.0, "audio_s": 0.0, "inferred_clips": 0}

    def report(stage, values):
        if progress:
            started = perf_counter()
            progress(stage, {**values, "diarization_details": dict(details)})
            details["previous_progress_s"] = perf_counter() - started

    def infer(path):
        nonlocal backend
        if backend is None:
            from src.stage7_speaker_diarization.diarization_backend import (
                PyannoteDiarizationBackend,
            )

            details["phase"] = "loading_model"
            report("diarization", {"record": record_numbers[str(path)] - 1, "state": "running"})
            started = perf_counter()
            backend = PyannoteDiarizationBackend(
                model_source=settings["model_source"],
                hf_token_path=Path(settings["hf_token_path"]),
                device=settings.get("device", "auto"),
            )
            details["model_load_s"] = perf_counter() - started
        details.update(getattr(backend, "runtime_details", {}))
        details["phase"] = "inference"
        if totals["inferred_clips"] == 0:
            report("diarization", {"record": record_numbers[str(path)] - 1, "state": "running"})
        started = perf_counter()
        try:
            return backend.diarize(path)
        finally:
            details["backend_s"] = perf_counter() - started

    class CachedDiarization:
        def diarize(self, path):
            details.update(
                cache_hit=True, backend_s=0.0, audio_load_s=None, inference_s=None,
                audio_duration_s=records[str(path)].get("duration_s") or 0,
            )
            started = perf_counter()
            operation_s = 0.0

            def timed_infer():
                nonlocal operation_s
                details["cache_hit"] = False
                before = perf_counter()
                try:
                    return infer(path)
                finally:
                    operation_s = perf_counter() - before

            result = cache.call(records[str(path)], timed_infer)
            details["cache_s"] = max(0.0, perf_counter() - started - operation_s)
            details["phase"] = "cached" if details["cache_hit"] else "complete"
            if not details["cache_hit"]:
                details.update(getattr(backend, "last_timing", {}))
                totals["backend_s"] += details["backend_s"]
                totals["audio_s"] += details.get("audio_duration_s", records[str(path)].get("duration_s", 0))
                totals["inferred_clips"] += 1
            if totals["backend_s"] > 0:
                details["audio_seconds_per_second"] = totals["audio_s"] / totals["backend_s"]
                details["inference_clips_per_second"] = totals["inferred_clips"] / totals["backend_s"]
            return result

    settings = {
        **settings,
        "output_manifest_path": str(output.with_suffix(".pending.jsonl")),
    }
    result = stage7.process(
        manifest, settings, diarization_backend=CachedDiarization(), progress=report
    )
    Path(settings["output_manifest_path"]).replace(output)
    if progress:
        progress("diarization", {**result, "state": "done"})
    return output


def resolve_run_dir(
    run_id: str | Path, working_dir: str | Path = "data/worldspeech/runs"
) -> Path:
    """A single name is a run ID; paths refer to explicit run directories."""
    path = Path(run_id)
    if isinstance(run_id, str) and len(path.parts) == 1 and not path.is_absolute():
        path = Path(working_dir) / path
    path = path.resolve()
    if not (path / "config.yaml").is_file():
        raise ValueError(f"No saved WorldSpeech run at {path}")
    return path


def resume_pipeline(
    run_id: str | Path, *, working_dir="data/worldspeech/runs", **kwargs
):
    """Continue a run using its original configuration and durable results."""
    run_dir = resolve_run_dir(run_id, working_dir)
    return run_pipeline({}, run_dir, resume=True, **kwargs)


def run_pipeline(
    config: dict[str, Any],
    run_dir: Path | None = None,
    *,
    rows=None,
    speech_backend=None,
    langid_backend=None,
    diarization_backend: DiarizationBackend | None = None,
    drive_store=None,
    progress=None,
    resume: bool = False,
    restart_from: str | None = None,
) -> dict[str, Any]:
    from filelock import FileLock, Timeout

    if restart_from is not None:
        resume = True
    if resume and run_dir is None:
        raise ValueError("Resuming requires an existing run directory")
    run_dir = Path(run_dir or Path(config["paths"]["working_dir"]) / uuid.uuid4().hex[:12]).resolve()
    if not resume:
        validate_config(config)
        run_dir.mkdir(parents=True, exist_ok=False)
    elif not (run_dir / "config.yaml").is_file():
        raise ValueError(f"No saved WorldSpeech run at {run_dir}")
    lock = FileLock(str(run_dir / ".run.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError(
            f"WorldSpeech run {run_dir.name} is already running"
        ) from exc
    try:
        return _run_pipeline(
            config,
            run_dir,
            rows,
            speech_backend,
            langid_backend,
            diarization_backend,
            drive_store,
            progress,
            resume,
            restart_from,
        )
    finally:
        lock.release()


def _run_pipeline(
    config,
    run_dir,
    rows,
    speech_backend,
    langid_backend,
    diarization_backend,
    drive_store,
    progress,
    resume,
    restart_from,
):
    if resume:
        config = load_config(run_dir / "config.yaml")
        pending = run_dir / "restart_pending.json"
        if pending.exists():
            _reset_from_stage(config, run_dir, json.loads(pending.read_text())["stage"])
        if restart_from is not None:
            _reset_from_stage(config, run_dir, restart_from)
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                hashlib.sha256(Path(summary["manifest"]).read_bytes()).hexdigest()
                != summary["manifest_sha256"]
            ):
                raise ValueError(
                    "Review manifest changed; refusing to resume a completed run"
                )
            return summary
    else:
        config = copy.deepcopy(config)
        snapshots = run_dir / "configs"
        snapshots.mkdir()
        for key, value in config["stages"].items():
            source_config = Path(value)
            if source_config.exists():
                snapshot = snapshots / f"{key}.yaml"
                shutil.copyfile(source_config, snapshot)
                config["stages"][key] = str(snapshot)
        genre_snapshot = snapshots / "genres.yaml"
        shutil.copyfile(config["paths"]["genre_config"], genre_snapshot)
        config["paths"]["genre_config"] = str(genre_snapshot)
        atomic_text(run_dir / "config.yaml", yaml.safe_dump(config))

    settings_path = run_dir / "stage_configs.yaml"
    if resume and settings_path.exists():
        saved = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        format_config, diarization_config, publish_config = (
            saved["format"],
            saved["diarization"],
            saved["publish"],
        )
    else:
        format_config, diarization_config, publish_config = stage_configs(
            config, run_dir
        )
        atomic_text(
            settings_path,
            yaml.safe_dump(
                {
                    "format": format_config,
                    "diarization": diarization_config,
                    "publish": publish_config,
                }
            ),
        )
    state_path = run_dir / "run_state.json"
    state = (
        json.loads(state_path.read_text()) if state_path.exists() else {"completed": {}}
    )
    state.update(run_id=run_dir.name, run_dir=str(run_dir))
    results = {}

    def report(stage, values):
        if state.get("stage") != stage:
            for key in ("record", "source_dataset_id", "records", "hours", "reused"):
                state.pop(key, None)
        state.update(stage=stage, **values)
        atomic_text(state_path, json.dumps(state, indent=2))
        logging.getLogger(__name__).info(
            "WorldSpeech %s %s: %s", run_dir.name, stage, values
        )
        if progress:
            progress(stage, values)

    def execute(name, operation, drop_stage):
        output = run_dir / "manifests" / f"{name}.jsonl"
        # Legacy diarization wrote its manifest incrementally; an unmarked
        # file from that stage may be partial and must never be reused.
        reusable = output.exists() and (
            name != "diarization" or name in state["completed"]
        )
        if name in state["completed"] and (
            not output.exists()
            or hashlib.sha256(output.read_bytes()).hexdigest()
            != state["completed"][name]
        ):
            raise ValueError(
                f"Saved {name} manifest is missing or changed; refusing unsafe resume"
            )
        if not reusable:
            report(name, {"state": "running", "record": 0})
            if resume:
                reset_stage_drops(config, run_dir, drop_stage)
            output = operation()
        # Catch missing input/audio files before starting the expensive models.
        records = read_manifest(output)
        for record in records:
            if not Path(record["local_path"]).is_file():
                raise FileNotFoundError(
                    f"Saved {name} audio is missing: {record['local_path']}"
                )
        results[name] = statistics(output)
        state["completed"][name] = hashlib.sha256(output.read_bytes()).hexdigest()
        report(name, {**results[name], "state": "done", "reused": reusable})
        return output

    def run_intake():
        if rows is None:
            intake.resolve_revision(config)
        # Save the exact dataset revision before streaming or downloading.
        atomic_text(run_dir / "config.yaml", yaml.safe_dump(config))
        return intake.process(config, run_dir, rows, report)

    manifest = execute("intake", run_intake, "worldspeech_intake")
    manifest = execute(
        "format",
        lambda: normalize(manifest, config, run_dir, format_config, report),
        stage3.STAGE_NAME,
    )
    if config["speech_validation"]:
        manifest = execute(
            "speech",
            lambda: validate_speech(manifest, config, run_dir, speech_backend, report),
            stage5.STAGE_NAME,
        )
    if config["language_tagging"]:
        manifest = execute(
            "language",
            lambda: tag_language(manifest, config, run_dir, langid_backend, report),
            stage6.STAGE_NAME,
        )
    if config.get("diarization", False):
        manifest = execute(
            "diarization",
            lambda: diarize(
                manifest,
                config,
                run_dir,
                diarization_config,
                diarization_backend,
                report,
            ),
            stage7.STAGE_NAME,
        )
    if config["dedup"]["enabled"]:
        manifest = execute(
            "dedup",
            lambda: dedup.process(
                manifest,
                config,
                run_dir,
                format_config,
                publish_config,
                drive_store,
                report,
            ),
            "stage8_dedup_segment",
        )
    final = write_manifest(run_dir / "manifests" / "review.jsonl", read_manifest(manifest))
    drops = read_manifest(run_dir / "dropped.jsonl") if (run_dir / "dropped.jsonl").exists() else []
    excluded = {"session_not_selected", "target_hours_limit"}
    summary = {
        "run_dir": str(run_dir),
        "manifest": str(final),
        "stages": results,
        "source_records": results["intake"]["records"],
        "original_hours": results["intake"]["hours"],
        "processed_hours": results["format"]["hours"],
        "final_usable_hours": statistics(final)["hours"],
        "dropped_clips": sum(d["reason"] not in excluded for d in drops),
        "duplicate_clips": sum(d["reason"] in ("duplicate_segment", "duplicate_source_id") for d in drops),
        "selection_skipped": sum(d["reason"] in excluded for d in drops),
        "manifest_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
    }
    atomic_text(run_dir / "summary.json", json.dumps(summary, indent=2))
    report("review", {"state": "done"})
    return summary


def publish_approved(
    run_dir: Path,
    *,
    approved: bool = False,
    rejected_ids=None,
    recover_existing: bool = False,
    drive_store=None,
    sheets_client=None,
):
    if not approved:
        raise ValueError("Spot-check the WAVs, then explicitly approve publishing")
    run_dir = Path(run_dir).resolve()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    manifest = run_dir / "manifests" / "review.jsonl"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != summary["manifest_sha256"]:
        raise ValueError("Review manifest changed after processing; run processing again before approving")
    config = load_config(run_dir / "config.yaml")
    stage_settings = yaml.safe_load((run_dir / "stage_configs.yaml").read_text(encoding="utf-8"))
    rejected = set(rejected_ids or [])
    records = read_manifest(manifest)
    unknown = rejected - {r["source_dataset_id"] for r in records}
    if unknown:
        raise ValueError(f"Unknown rejected clip IDs: {sorted(unknown)}")
    for record in records:
        if record["source_dataset_id"] in rejected:
            log_drop(config, run_dir, record, "worldspeech_review", "manual_rejection")
    approved_manifest = write_manifest(
        run_dir / "manifests" / f"approved_{uuid.uuid4().hex}.jsonl",
        (r for r in records if r["source_dataset_id"] not in rejected),
    )
    from src.stage10_publish.worldspeech import process

    return process(
        approved_manifest,
        stage_settings["publish"],
        worldspeech_config=config,
        run_dir=run_dir,
        recover_existing=recover_existing,
        drive_store=drive_store,
        sheets_client=sheets_client,
    )
