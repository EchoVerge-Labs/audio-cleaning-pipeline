"""Read-only corpus indexing with Stage 8's spectral fingerprint and similarity."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.integrations.drive_store import GoogleDriveStore, resolve_folder_path
from src.stage3_format_loudness.format_loudness import _ffmpeg_convert
from src.stage8_dedup_segment import dedup_segment as stage8
from src.stage8_dedup_segment.fingerprint import compute_fingerprint

from .checkpoints import RecordCache
from .io import log_drop, read_manifest, write_manifest

_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def fingerprint(path: Path, config: dict[str, Any], format_config: dict[str, Any]) -> list[int]:
    """Match analysis sample rate even for older corpus audio."""
    info = sf.info(path)
    if info.samplerate == format_config["target_sample_rate"]:
        audio, _ = sf.read(path, dtype="float32")
    else:
        with tempfile.TemporaryDirectory() as directory:
            converted = Path(directory) / "reference.wav"
            _ffmpeg_convert(
                path, converted, format_config["target_sample_rate"], 1, format_config["ffmpeg_binary"]
            )
            audio, _ = sf.read(converted, dtype="float32")
    result = compute_fingerprint(
        audio, frame_size=config["frame_size"], hop_size=config["hop_size"], num_bands=config["num_bands"]
    )
    if not result:
        raise ValueError(f"Audio too short to fingerprint: {path}")
    return result


class FingerprintIndex:
    """Persistent reference cache; incoming candidates live in a temporary table.

    Batched NumPy implements the same prefix Hamming score as Stage 8,
    avoiding a Python bit loop for every pair in a 100-hour selection.
    """

    def __init__(self, path: Path, config: dict[str, Any], sample_rate: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.config = config
        self.signature = (
            json.dumps({key: config[key] for key in ("frame_size", "hop_size", "num_bands")}, sort_keys=True)
            + f":sr={sample_rate}"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS fingerprints "
            "(key TEXT PRIMARY KEY, stamp TEXT, language TEXT, frames INTEGER, data BLOB)"
        )
        self.connection.execute("CREATE INDEX IF NOT EXISTS fp_lengths ON fingerprints(language, frames)")
        self.connection.execute(
            "CREATE TEMP TABLE selected (key TEXT, stamp TEXT, language TEXT, frames INTEGER, data BLOB)"
        )

    def close(self):
        self.connection.close()

    def cached(self, key: str, stamp: str) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM fingerprints WHERE key=? AND stamp=?", (key, self.signature + stamp)
            ).fetchone()
            is not None
        )

    def add(self, key: str, stamp: str, language: str, values: list[int], reference: bool = True):
        table = "fingerprints" if reference else "selected"
        self.connection.execute(
            f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?, ?, ?)",
            (key, self.signature + stamp, language, len(values), np.asarray(values, dtype="<u4").tobytes()),
        )
        if reference:
            self.connection.commit()

    def duplicate(self, values: list[int], language: str, reference_keys: set[str], batch_size: int):
        length = len(values)
        ratio = float(self.config["max_length_diff_ratio"])
        minimum = int(np.ceil(length * (1 - ratio)))
        maximum = int(length / (1 - ratio)) if ratio < 1 else 2**31
        query = (
            "SELECT key, frames, data FROM fingerprints WHERE language=? AND frames BETWEEN ? AND ? "
            "UNION ALL SELECT key, frames, data FROM selected WHERE language=? AND frames BETWEEN ? AND ?"
        )
        cursor = self.connection.execute(query, (language, minimum, maximum, language, minimum, maximum))
        target = np.asarray(values, dtype="<u4")
        while batch := cursor.fetchmany(batch_size):
            batch = [r for r in batch if r[0] in reference_keys or r[0].startswith("incoming:")]
            if not batch:
                continue
            # Score each pair over its own prefix, exactly as hamming_similarity.
            # Width groups avoid padding shorter fingerprints with fake silence.
            for width in {min(length, row[1]) for row in batch}:
                group = [row for row in batch if min(length, row[1]) == width]
                matrix = np.stack([np.frombuffer(row[2], dtype="<u4")[:width] for row in group])
                errors = _POPCOUNT[np.bitwise_xor(matrix, target[:width]).view(np.uint8)].sum(axis=1)
                scores = 1 - errors / (width * (self.config["num_bands"] - 1))
                for row, score in zip(group, scores):
                    if score >= self.config["similarity_threshold"]:
                        return row[0], float(score)
        return None


def drive_store(config: dict[str, Any]):
    from src.compat import prefer_ipv4

    if config.get("prefer_ipv4", True):
        prefer_ipv4()
    return GoogleDriveStore(
        credentials_path=Path(config["credentials_path"]),
        token_path=Path(config["token_path"]),
        scopes=config["scopes"],
    )


def sync_references(
    index: FingerprintIndex,
    config: dict[str, Any],
    format_config: dict[str, Any],
    publish_config: dict[str, Any],
    language: str,
    store=None,
    progress=None,
) -> set[str]:
    keys = set()
    for manifest in config["dedup"]["reference_manifests"]:
        for record in read_manifest(Path(manifest)):
            if record.get("language", "").lower() != language.lower():
                continue
            path = Path(record["local_path"]).resolve()
            stat = path.stat()  # A missing corpus source fails closed, never silently skips dedup.
            key, stamp = f"local:{path}", f"{stat.st_size}:{stat.st_mtime_ns}"
            if not index.cached(key, stamp):
                index.add(key, stamp, language, fingerprint(path, index.config, format_config))
            keys.add(key)
    if config["dedup"]["sync_drive"]:
        store = store or drive_store(publish_config)
        folder = resolve_folder_path(
            store,
            publish_config["drive_root_folder_id"],
            [publish_config["preprocessed_root_folder_name"], language],
        )
        if folder is None:
            raise ValueError(f"Cannot index corpus: processed {language} folder is missing")
        pending = [folder.id]
        while pending:
            for item in store.list_children(pending.pop()):
                if item.is_folder:
                    pending.append(item.id)
                elif Path(item.name).suffix.lower() in config["dedup"]["audio_extensions"]:
                    key, stamp = f"drive:{item.id}", f"{item.size}:{item.name}"
                    if not index.cached(key, stamp):
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory) / "reference.audio"
                            store.download_file(item.id, path)
                            index.add(key, stamp, language, fingerprint(path, index.config, format_config))
                    keys.add(key)
                    if progress:
                        progress("corpus_index", {"records": len(keys)})
    return keys


def process(
    manifest: Path,
    config: dict[str, Any],
    run_dir: Path,
    format_config: dict[str, Any],
    publish_config: dict[str, Any],
    store=None,
    progress=None,
) -> Path:
    records = read_manifest(manifest)
    if not records:
        return write_manifest(run_dir / "manifests" / "dedup.jsonl", [])
    settings = stage8.load_config(Path(config["stages"]["dedup_config"]))
    if not 1 < settings["num_bands"] <= 33:
        raise ValueError("WorldSpeech fingerprint index supports 2–33 bands")
    if not 0 <= settings["max_length_diff_ratio"] < 1:
        raise ValueError("Dedup max_length_diff_ratio must be in [0, 1)")
    index = FingerprintIndex(
        Path(config["dedup"]["index_path"]), settings, format_config["target_sample_rate"]
    )
    language = config["dataset"]["languages"][config["dataset"]["language_config"]]["language"]
    cache = RecordCache(
        run_dir, "dedup_fingerprint", {"settings": settings, "format": format_config}
    )
    try:
        reference_keys = (
            sync_references(index, config, format_config, publish_config, language, store, progress)
            if config["dedup"]["scope"] == "corpus"
            else set()
        )
        kept = []
        for position, record in enumerate(records, start=1):
            if progress:
                progress("dedup", {"record": position, "state": "running"})
            try:
                values = cache.call(
                    record,
                    lambda record=record: fingerprint(
                        Path(record["local_path"]), settings, format_config
                    ),
                )
            except (OSError, RuntimeError, ValueError) as exc:
                log_drop(config, run_dir, record, stage8.STAGE_NAME, "fingerprinting_failed", detail=str(exc))
                continue
            duplicate = index.duplicate(
                values, language, reference_keys, config["dedup"]["comparison_batch_size"]
            )
            if duplicate:
                log_drop(
                    config,
                    run_dir,
                    record,
                    stage8.STAGE_NAME,
                    "duplicate_segment",
                    duplicate_of=duplicate[0],
                    similarity=duplicate[1],
                )
                continue
            key = f"incoming:{record['source_dataset_id']}"
            index.add(key, "", language, values, reference=False)
            kept.append(record)
        return write_manifest(run_dir / "manifests" / "dedup.jsonl", kept)
    finally:
        index.close()
