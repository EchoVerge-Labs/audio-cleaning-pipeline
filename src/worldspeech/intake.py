"""Bounded, seeded WorldSpeech TRAIN streaming; sources stay in a local cache."""

from __future__ import annotations

import hashlib
import json
import re
import math
import random
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator

import soundfile as sf

from .config import validate_config
from .io import log_drop, read_manifest, write_manifest
from .manifest_adapter import adapt_record, filename, stable_id


def resolve_revision(config: dict[str, Any]) -> None:
    """Freeze a branch/tag once; an explicit commit supports offline cache reuse."""
    dataset = config["dataset"]
    if not re.fullmatch(r"[a-f0-9]{40}", dataset["revision"]):
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError("Install WorldSpeech support with: poetry install -E worldspeech") from exc

        dataset["revision"] = HfApi().dataset_info(dataset["repo_id"], revision=dataset["revision"]).sha


def selection_cache_path(config: dict[str, Any]) -> Path:
    key = json.dumps(
        {"dataset": config["dataset"], "selection": config["selection"]}, sort_keys=True, default=str
    )
    digest = hashlib.sha256(key.encode()).hexdigest()
    return Path(config["paths"]["cache_dir"]) / "selections" / f"{digest}.jsonl"


def open_dataset(config: dict[str, Any], metadata_only: bool = False):
    """Lazy optional dependency; decode=False lets the existing ffmpeg handle Opus."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Install WorldSpeech support with: poetry install -E worldspeech") from exc
    dataset = config["dataset"]
    resolve_revision(config)
    options = {}
    if metadata_only:
        # WorldSpeech is Parquet: projection avoids transferring the audio column.
        options["columns"] = ["segment_id", "duration", "session_date", "source_url"]
    stream = load_dataset(
        dataset["repo_id"],
        dataset["language_config"],
        split=dataset["split"],
        revision=dataset["revision"],
        streaming=True,
        cache_dir=str(Path(config["paths"]["cache_dir"]) / "huggingface"),
        **options,
    )
    return stream if metadata_only else stream.cast_column("audio", Audio(decode=False))


def shuffled(rows: Iterable[dict[str, Any]], seed: int, buffer_size: int) -> Iterator[dict[str, Any]]:
    """Bounded shuffle, identical for mocked rows and Hugging Face streams."""
    rng = random.Random(seed)
    buffer = []
    for row in rows:
        if len(buffer) < buffer_size:
            buffer.append(row)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = row
    rng.shuffle(buffer)
    yield from buffer


def selected_rows(
    rows: Iterable[dict[str, Any]], config: dict[str, Any], on_skip=None
) -> Iterator[dict[str, Any]]:
    selection = config["selection"]
    remaining = float(selection["target_hours"]) * 3600
    count = 0
    seen = set()
    for row in shuffled(rows, int(selection["random_seed"]), int(selection["shuffle_buffer_size"])):
        day = str(row.get("session_date") or "")
        dates = {str(d) for d in selection.get("session_dates", [])}
        if (
            (dates and day not in dates)
            or (selection.get("date_from") and day < str(selection["date_from"]))
            or (selection.get("date_to") and (not day or day > str(selection["date_to"])))
        ):
            if on_skip:
                on_skip(row, "session_not_selected")
            continue
        try:
            identifier = stable_id(row)
            duration = float(row["duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid duration")
        except (ValueError, TypeError, KeyError):
            if on_skip:
                on_skip(row, "invalid_source_metadata")
            continue
        if identifier in seen:
            if on_skip:
                on_skip(row, "duplicate_source_id")
            continue
        seen.add(identifier)
        if duration > remaining + 1e-6:
            if on_skip:
                on_skip(row, "target_hours_limit")
            break
        yield row
        remaining -= duration
        count += 1
        if remaining <= 1e-6 or (selection.get("max_records") and count >= selection["max_records"]):
            break


def materialize_audio(row: dict[str, Any], config: dict[str, Any]) -> Path:
    """Use an existing local source, or cache encoded bytes without re-encoding."""
    audio = row["audio"]
    if not isinstance(audio, dict):
        raise ValueError("Expected undecoded Hugging Face audio; use Audio(decode=False)")
    source_path = audio.get("path")
    if not audio.get("bytes") and source_path and Path(source_path).is_file():
        return Path(source_path)
    revision = hashlib.sha256(config["dataset"]["revision"].encode()).hexdigest()[:16]
    cache = Path(config["paths"]["cache_dir"]) / revision / config["dataset"]["language_config"]
    cache.mkdir(parents=True, exist_ok=True)
    stem = Path(filename(row, config["dataset"]["language_config"])).stem
    encoded = audio.get("bytes")
    suffix = ".audio" if encoded is not None else ".wav"
    # Content addressing avoids overwriting even when cache reuse is disabled.
    if encoded is not None:
        identity = hashlib.sha256(encoded).hexdigest()[:16]
    else:
        identity = uuid.uuid4().hex
    destination = cache / f"{stem}_{identity}{suffix}"
    if config["reuse_cache"] and destination.is_file():
        return destination
    if destination.exists():
        destination = destination.with_name(f"{destination.stem}_{uuid.uuid4().hex}{suffix}")
    temporary = destination.with_suffix(".tmp")
    if encoded is not None:
        temporary.write_bytes(encoded)
    elif "array" in audio and "sampling_rate" in audio:
        sf.write(temporary, audio["array"], int(audio["sampling_rate"]), format="WAV", subtype="FLOAT")
    else:
        raise ValueError("Audio has neither encoded bytes, a local path, nor decoded samples")
    temporary.replace(destination)
    return destination


def inspect_dataset(config: dict[str, Any], rows=None) -> dict[str, Any]:
    validate_config(config)
    rows = open_dataset(config, metadata_only=True) if rows is None else rows
    selected = list(selected_rows(rows, config))
    return {
        "records": len(selected),
        "original_hours": sum(float(r["duration"]) for r in selected) / 3600,
        "revision": config["dataset"]["revision"],
        "session_dates": sorted({str(r["session_date"]) for r in selected if r.get("session_date")}),
        "sample_ids": [stable_id(r) for r in selected[:5]],
    }


def process(config: dict[str, Any], run_dir: Path, rows=None, progress=None) -> Path:
    validate_config(config)
    run_dir = Path(run_dir)
    selection_cache = None
    cached_selection = False
    if rows is None:
        resolve_revision(config)
        selection_cache = selection_cache_path(config)
        if config["reuse_cache"] and selection_cache.exists():
            cached_rows = read_manifest(selection_cache)
            if all(Path(row["audio"]["path"]).is_file() for row in cached_rows):
                rows = cached_rows
                cached_selection = True
        if rows is None:
            rows = open_dataset(config)
    records = []
    cached_rows = []
    intake_failed = False

    def skipped(row, reason):
        log_drop(config, run_dir, row, "worldspeech_intake", reason)

    for row in rows if cached_selection else selected_rows(rows, config, skipped):
        try:
            source = materialize_audio(row, config)
            # A source is decoded later by ffmpeg; metadata probing can fail for
            # codecs unsupported by libsndfile without rejecting valid audio.
            try:
                original_rate = sf.info(source).samplerate
            except (RuntimeError, sf.LibsndfileError):
                original_rate = (row.get("audio") or {}).get("sampling_rate")
            record = adapt_record(row, source, config, original_rate)
            # Stage 3 uses the input stem. An immutable run-local hard link
            # supplies the deterministic name without copying the source bytes.
            inputs = run_dir / "inputs"
            inputs.mkdir(parents=True, exist_ok=True)
            local = inputs / filename(row, config["dataset"]["language_config"])
            if (
                local.exists()
                and hashlib.sha256(local.read_bytes()).digest()
                != hashlib.sha256(source.read_bytes()).digest()
            ):
                raise ValueError(f"Intake destination already holds different source audio: {local}")
            if not local.exists():
                try:
                    local.hardlink_to(source.resolve())
                except OSError:
                    shutil.copyfile(source, local)
            record["local_path"] = str(local.resolve())
            records.append(record)
            cached_rows.append({**record["worldspeech_metadata"], "audio": {"path": str(source.resolve())}})
            if progress:
                progress("intake", {"records": len(records)})
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            intake_failed = True
            skipped(row, f"audio_intake_failed: {exc}")
    if selection_cache is not None and not cached_selection and records and not intake_failed:
        write_manifest(selection_cache, cached_rows)
    return write_manifest(run_dir / "manifests" / "intake.jsonl", records)
