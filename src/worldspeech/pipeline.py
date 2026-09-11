"""WorldSpeech -> shared 3/5/6/7/8 -> explicit review -> Stage 10.

Never calls sheet intake, video dedup, VAD, duration packing, or DNSMOS.
Run directories are immutable inputs to the publishing action.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml

from src.stage3_format_loudness import format_loudness as stage3
from src.stage5_speech_music import speech_music as stage5
from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend
from src.stage6_language_id import language_id as stage6
from src.stage6_language_id.langid_backend import VoxLingua107Backend
from src.stage7_speaker_diarization import speaker_diarization as stage7
from src.stage7_speaker_diarization.diarization_backend import DiarizationBackend
from src.stage10_publish import publish as stage10

from . import dedup, intake
from .config import load_config, validate_config
from .io import log_drop, read_manifest, statistics, write_manifest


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
    kept = []
    for record in read_manifest(manifest):
        try:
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
            if destination.exists():
                raise ValueError(f"Refusing to overwrite normalized audio: {destination}")
            sf.write(destination, result.data, result.sample_rate, format="WAV", subtype="PCM_16")
            kept.append(
                {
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
            )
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
    backend = backend or InaSpeechMusicBackend(
        vad_engine=settings["vad_engine"], detect_gender=detect_gender
    )
    kept = []
    for index, record in enumerate(records, start=1):
        if progress:
            progress("speech", {"record": index, "state": "running"})
        try:
            ratio, durations = stage5.classify_speech_ratio(backend.segment(Path(record["local_path"])))
        except Exception as exc:
            # A broken classifier is an operational failure, not evidence of non-speech.
            raise RuntimeError(f"Speech validation failed for {record['source_dataset_id']}: {exc}") from exc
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
    backend = backend or VoxLingua107Backend(
        source=settings["model_source"], savedir=settings["model_savedir"]
    )
    kept = []
    for index, record in enumerate(records, start=1):
        if progress:
            progress("language", {"record": index, "state": "running"})
        scores = backend.classify(Path(record["local_path"]), top_k=settings["top_k"])
        tags, reason = stage6.tag_from_scores(
            scores,
            set(settings["target_languages"]),
            settings["min_confidence"],
            settings["embedded_language_ratio"],
        )
        if tags is None:
            if config["language"]["keep_uncertain"] and reason in ("low_confidence", "no_language_detected"):
                kept.append({**record, "language_review_reason": reason, "language_scores": scores})
            else:
                log_drop(config, run_dir, record, stage6.STAGE_NAME, reason, language_scores=scores)
            continue
        # Retain Sinhala/Tamil code mixing; flag disagreement with source provenance for review.
        kept.append(
            {
                **record,
                **tags,
                "language_scores": scores,
                "language_matches_source": tags["matrix_language"] == record["expected_matrix_language"],
            }
        )
    return write_manifest(run_dir / "manifests" / "language.jsonl", kept)


def diarize(manifest, config, run_dir, settings, backend=None, progress=None):
    """Add speaker count and overlap metadata when diarization is enabled."""
    output = Path(settings["output_manifest_path"])
    result = stage7.process(manifest, settings, diarization_backend=backend, progress=progress)
    if progress:
        progress("diarization", {**result, "state": "done"})
    return output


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
) -> dict[str, Any]:
    config = copy.deepcopy(config)
    validate_config(config)
    run_dir = Path(run_dir or Path(config["paths"]["working_dir"]) / uuid.uuid4().hex[:12]).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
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
    format_config, diarization_config, publish_config = stage_configs(config, run_dir)
    results = {}

    def finished(name, manifest):
        results[name] = statistics(manifest)
        if progress:
            progress(name, results[name])

    manifest = intake.process(config, run_dir, rows, progress)
    finished("intake", manifest)
    # Freeze source revision and shared thresholds for review and subsequent publishing.
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "stage_configs.yaml").write_text(
        yaml.safe_dump(
            {"format": format_config, "diarization": diarization_config, "publish": publish_config}
        ),
        encoding="utf-8",
    )
    manifest = normalize(manifest, config, run_dir, format_config, progress)
    finished("format", manifest)
    if config["speech_validation"]:
        manifest = validate_speech(manifest, config, run_dir, speech_backend, progress)
        finished("speech", manifest)
    if config["language_tagging"]:
        manifest = tag_language(manifest, config, run_dir, langid_backend, progress)
        finished("language", manifest)
    if config.get("diarization", False):
        manifest = diarize(
            manifest, config, run_dir, diarization_config, diarization_backend, progress
        )
        finished("diarization", manifest)
    if config["dedup"]["enabled"]:
        manifest = dedup.process(
            manifest, config, run_dir, format_config, publish_config, drive_store, progress
        )
        finished("dedup", manifest)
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
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def publish_approved(
    run_dir: Path, *, approved: bool = False, rejected_ids=None, drive_store=None, sheets_client=None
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
        drive_store=drive_store,
        sheets_client=sheets_client,
    )
