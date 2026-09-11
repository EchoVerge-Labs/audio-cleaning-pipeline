"""Run manifests and append-only, source-addressed drop events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.stage10_publish.publish import read_manifest


def write_manifest(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)
    return path


def log_drop(
    config: dict[str, Any], run_dir: Path, record: dict[str, Any], stage: str, reason: str, **extra: Any
) -> None:
    event = {
        "stage": stage,
        "reason": reason,
        "source_dataset_id": record.get("source_dataset_id") or record.get("segment_id") or record.get("id"),
        "local_path": record.get("local_path"),
        "run_dir": str(run_dir),
        **extra,
    }
    for path in {Path(config["paths"]["dropped_log_path"]), Path(run_dir) / "dropped.jsonl"}:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def statistics(path: Path) -> dict[str, Any]:
    records = read_manifest(path)
    return {"records": len(records), "hours": sum(float(r["duration_s"]) for r in records) / 3600}
