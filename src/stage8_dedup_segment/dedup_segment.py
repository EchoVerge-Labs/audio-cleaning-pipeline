"""Stage 8: segment-level dedup.

Reads the stage7 manifest and computes a compact spectral fingerprint
(fingerprint.compute_fingerprint) for each clip's audio. Stage1's
video-level dedup can't catch this: it dedups whole *videos* by parsing
scraped filenames, before any audio is even downloaded, so a jingle or
intro reused across many different videos on the same channel sails
straight through it. This stage compares each clip's fingerprint against
every clip already kept in the same `group_by_field` group (default: same
channel) -- similarity above `similarity_threshold` marks it a duplicate.

Clips are compared within their group in manifest order: the first copy of
a reused segment is always kept, later ones are dropped as
`duplicate_segment`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import soundfile as sf
import yaml

from .fingerprint import compute_fingerprint
from .similarity import hamming_similarity

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage7_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage8_manifest.jsonl",
    "dropped_log_path": "data/logs/stage8_dropped.jsonl",
    # Group fingerprint comparisons by this manifest field (e.g. clips are
    # only compared for duplication against others from the same channel).
    # Set to null/None to compare across the whole corpus instead.
    "group_by_field": "channel",
    # Fraction of matching fingerprint bits above which two clips count as
    # the same reused segment.
    "similarity_threshold": 0.95,
    # Skip comparing two fingerprints outright if their lengths (frame
    # counts) differ by more than this fraction of the longer one.
    "max_length_diff_ratio": 0.1,
    # Fingerprinting tuning, passed through to compute_fingerprint().
    "frame_size": 2048,
    "hop_size": 1024,
    "num_bands": 33,
}

STAGE_NAME = "stage8_dedup_segment"

FingerprintFn = Callable[[Path], List[int]]


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    fingerprint_fn: Optional[FingerprintFn] = None,
) -> Dict[str, int]:
    """Run segment-level dedup over every stage7 manifest entry.

    Writes the stage8 manifest and dropped-log jsonl files (both always
    (re)written). This stage never writes audio -- `dry_run` only
    suppresses the extra "would keep" log line, since there's no file
    write to skip.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    group_by_field = config.get("group_by_field")
    similarity_threshold = float(config["similarity_threshold"])
    max_length_diff_ratio = float(config["max_length_diff_ratio"])
    frame_size = int(config["frame_size"])
    hop_size = int(config["hop_size"])
    num_bands = int(config["num_bands"])
    num_bits = num_bands - 1

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)

    if fingerprint_fn is None:

        def fingerprint_fn(path: Path) -> List[int]:
            audio, _sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
            return compute_fingerprint(audio, frame_size=frame_size, hop_size=hop_size, num_bands=num_bands)

    records = _read_manifest(manifest_path)
    passed = 0
    dropped = 0
    kept_by_group: Dict[Any, List[Tuple[List[int], str]]] = {}

    def log_dropped(local_path: str, reason: str, **extra: Any) -> None:
        nonlocal dropped
        dropped_f.write(json.dumps({"local_path": local_path, "reason": reason, "stage": STAGE_NAME, **extra}) + "\n")
        dropped += 1

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        for record in records:
            src = Path(record["local_path"])

            if not src.exists():
                log_dropped(str(src), "missing_file")
                continue

            try:
                fingerprint = fingerprint_fn(src)
            except Exception as exc:
                log_dropped(str(src), "fingerprinting_failed")
                logger.warning("fingerprinting failed for %s: %s", src, exc)
                continue

            group_key = record.get(group_by_field) if group_by_field else "__all__"
            group = kept_by_group.setdefault(group_key, [])

            duplicate_of: Optional[str] = None
            best_similarity = 0.0
            for other_fingerprint, other_path in group:
                similarity = hamming_similarity(fingerprint, other_fingerprint, num_bits, max_length_diff_ratio)
                if similarity is not None and similarity >= similarity_threshold and similarity > best_similarity:
                    duplicate_of = other_path
                    best_similarity = similarity

            if duplicate_of is not None:
                log_dropped(
                    str(src), "duplicate_segment", duplicate_of=duplicate_of, similarity=round(best_similarity, 4)
                )
                continue

            group.append((fingerprint, str(src)))
            manifest_f.write(json.dumps(record) + "\n")
            passed += 1

            if dry_run:
                logger.info("[dry-run] would keep %s (group=%s)", src, group_key)

    logger.info("%s: %d passed, %d dropped, %d total", STAGE_NAME, passed, dropped, len(records))
    return {"passed": passed, "dropped": dropped, "total": passed + dropped}


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 8: segment-level dedup")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage7 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage8.yaml"), help="Path to stage8 YAML config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log dedup decisions without the extra 'would keep' detail"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    manifest_path = args.manifest or Path(config["manifest_path"])
    summary = process(manifest_path, config, dry_run=args.dry_run)
    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
