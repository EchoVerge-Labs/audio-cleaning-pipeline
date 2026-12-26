"""Map source metadata without requiring transcripts or fabricating measurements."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.integrations.drive_store import safe_filename


def stable_id(row: dict[str, Any]) -> str:
    identifier = row.get("segment_id") or row.get("id")
    if identifier is None or str(identifier).strip() == "":
        raise ValueError("WorldSpeech record is missing a stable segment_id")
    return str(identifier)


def filename(row: dict[str, Any], language_config: str) -> str:
    identifier = stable_id(row)
    digest = hashlib.sha256(f"{language_config}:{identifier}".encode()).hexdigest()[:16]
    return f"ws_{language_config[:2]}_{safe_filename(identifier)[:120]}_{digest}.wav"


def adapt_record(
    row: dict[str, Any], local_path: Path, config: dict[str, Any], original_sample_rate: int | None = None
) -> dict[str, Any]:
    dataset = config["dataset"]
    language_config = dataset["language_config"]
    language = dataset["languages"][language_config]
    identifier = stable_id(row)
    metadata = {key: value for key, value in row.items() if key != "audio"}
    record = {
        "local_path": str(local_path.resolve()),
        "original_local_path": str(local_path.resolve()),
        "source_type": "worldspeech",
        "source_dataset": dataset["repo_id"],
        "source_dataset_id": identifier,
        "segment_id": identifier,
        "source_id": identifier,
        "source_video_id": Path(filename(row, language_config)).stem,
        "source_url": "",
        "original_source_url": row.get("source_url") or row.get("original_source_url") or "",
        "source_split": dataset["split"],
        "source_config": language_config,
        "source_revision": dataset["revision"],
        "language": language["language"],
        "expected_matrix_language": language["matrix_language"],
        "duration_s": float(row["duration"]),
        "original_duration_s": float(row["duration"]),
        "session_date": row.get("session_date"),
        "original_sample_rate": original_sample_rate,
        "title": row.get("title")
        or (f"WorldSpeech {row['session_date']} / {identifier}" if row.get("session_date") else identifier),
        "channel": config["publishing"]["channel_name"],
        "channel_name": config["publishing"]["channel_name"],
        "genre": config["publishing"]["genre"],
        "license": row.get("license") or dataset.get("license"),
        "source_license": row.get("source_license") or dataset.get("source_license"),
        "source_license_url": dataset.get("source_license_url"),
        "worldspeech_metadata": metadata,
        "preprocess_check": False,
    }
    for key in (
        "cer",
        "snr",
        "dnsmos_sig",
        "dnsmos_bak",
        "dnsmos_ovr",
        "dnsmos_p808",
        "source",
        "source_start_s",
        "source_end_s",
        "country",
    ):
        if key in row:
            record[key] = row[key]
    for key in ("speaking_style", "language_formality", "accent_or_region", "consent"):
        if config["publishing"].get(key) is not None:
            record[key] = config["publishing"][key]
    return record
