"""List published videos whose clips may belong to a different video.

    python scripts/list_collided_publishes.py [--runs-dir data/runs] [--out data/logs/collided_publishes.csv]

Before stage 0 keyed files on the Drive file id, `source_video_id` was a
hash of the ASCII-folded channel+title. Every all-Sinhala/Tamil title
folded to "", so different videos from one channel shared an id and one
download path: the downloads overwrote each other, one file was
processed, and stage 10 published it under -- and ticked -- whichever
sheet row won stage 2's join. That row's folder can therefore hold
another video's clips, and the other rows in the group stayed pending.

This reads every run's stage 0 and stage 10 manifests and writes one CSV
line per affected publish: the ticked row, every row that shared its id,
and the Drive folder the clips went to. It changes nothing in Drive or
the sheet -- clean those up by hand (delete the folder's clips and their
Pre-Processed-* rows, clear preprocess_check on the ticked row) and let
the next run reprocess the rows properly.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collided_publishes(runs_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for record in _read_jsonl(run_dir / "manifests" / "stage0_manifest.jsonl"):
            groups[record["source_video_id"]].append(record)
        collided = {
            vid: members for vid, members in groups.items() if len({m["drive_file_id"] for m in members}) > 1
        }
        if not collided:
            continue

        for published in _read_jsonl(run_dir / "manifests" / "stage10_manifest.jsonl"):
            members = collided.get(published.get("source_video_id"))
            if not members:
                continue
            distinct = {m["drive_file_id"]: m for m in members}
            rows.append(
                {
                    "run": run_dir.name,
                    "language": published.get("language"),
                    "genre": published.get("genre"),
                    "sheet_tab": published.get("sheet_tab"),
                    "ticked_row": published.get("sheet_row"),
                    "sheet_updated": published.get("sheet_updated"),
                    "videos_sharing_id": len(distinct),
                    "all_rows_sharing_id": " ".join(
                        str(r) for r in sorted({m["sheet_row"] for m in members})
                    ),
                    "drive_folder_url": published.get("drive_folder_url"),
                    "clips_uploaded": published.get("clips_uploaded"),
                    "clip_rows_added": published.get("clip_rows_added"),
                    "folder_name": published.get("raw_stem"),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--out", type=Path, default=Path("data/logs/collided_publishes.csv"))
    args = parser.parse_args()

    rows = collided_publishes(args.runs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["run"]
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    ticked = {(r["sheet_tab"], r["ticked_row"]) for r in rows if r["sheet_updated"]}
    print(f"{len(rows)} affected publish(es), {len(ticked)} distinct ticked row(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
