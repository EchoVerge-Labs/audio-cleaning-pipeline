"""Durable per-record results for interrupted WorldSpeech runs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class RecordCache:
    """Commit each successful operation before moving to the next clip.

    SQLite transactions survive process aborts; failed/in-flight operations
    never enter the cache. Keys include the input record and stage settings.
    Connections are short-lived so a failed run releases every handle.
    """

    def __init__(self, run_dir: Path, stage: str, settings):
        self.path = run_dir / "checkpoints.sqlite3"
        self.stage = stage
        self.settings = settings
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS results "
                    "(stage TEXT, key TEXT, result TEXT, PRIMARY KEY(stage, key))"
                )
        finally:
            connection.close()

    def call(self, record, operation):
        key = hashlib.sha256(
            json.dumps([record, self.settings], sort_keys=True, default=str).encode()
        ).hexdigest()
        connection = sqlite3.connect(self.path)
        try:
            row = connection.execute(
                "SELECT result FROM results WHERE stage=? AND key=?", (self.stage, key)
            ).fetchone()
            if row is not None:
                return json.loads(row[0])
            result = operation()
            with connection:
                connection.execute(
                    "INSERT INTO results VALUES (?, ?, ?)",
                    (self.stage, key, json.dumps(result, default=str)),
                )
            return result
        finally:
            connection.close()
