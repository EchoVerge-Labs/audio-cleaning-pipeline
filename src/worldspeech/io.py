"""Run manifests and append-only, source-addressed drop events."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.stage10_publish.publish import read_manifest


def write_manifest(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return path


def log_drop(
    config: dict[str, Any],
    run_dir: Path,
    record: dict[str, Any],
    stage: str,
    reason: str,
    **extra: Any,
) -> None:
    event = {
        "stage": stage,
        "reason": reason,
        "source_dataset_id": record.get("source_dataset_id") or record.get("segment_id") or record.get("id"),
        "local_path": record.get("local_path"),
        "run_dir": str(run_dir),
        **extra,
    }
    for path in {
        Path(config["paths"]["dropped_log_path"]),
        Path(run_dir) / "dropped.jsonl",
    }:
        from filelock import FileLock

        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"), path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def reset_stage_drops(config, run_dir: Path, stage: str) -> None:
    """Rebuild an interrupted stage's decisions without duplicating drop events.

    Other stages and other runs in the shared log are preserved. The last
    incomplete JSON line can be left by a killed writer and is discarded.
    """
    from filelock import FileLock

    local = run_dir / "dropped.jsonl"
    for path in {Path(config["paths"]["dropped_log_path"]), local}:
        if not path.exists():
            continue
        with FileLock(str(path) + ".lock"):
            events = []
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines) - 1 and not line.endswith("\n"):
                        break
                    raise
                same_run = path == local or event.get("run_dir") == str(run_dir)
                if not (same_run and event.get("stage") == stage):
                    events.append(event)
            write_manifest(path, events)


def statistics(path: Path) -> dict[str, Any]:
    records = read_manifest(path)
    return {"records": len(records), "hours": sum(float(r["duration_s"]) for r in records) / 3600}
