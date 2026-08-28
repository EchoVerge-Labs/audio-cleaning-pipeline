"""Stage 9: quality tag.

Reads the stage8 manifest and runs a DNSMOS quality model over each clip.
This is a TAGGING step, not a filter -- every clip is kept, annotated with
`quality_score` (DNSMOS OVRL, an estimated overall perceptual-quality MOS,
roughly 1-5). Downstream training decides whether/how to use it (a hard
filter, quality-weighted sampling, etc.) -- see CLAUDE.md.

DNSMOS P.835 scores four things in one pass and the other three are
recorded too, as `dnsmos_sig` / `dnsmos_bak` / `dnsmos_p808`. `bak` earns
its keep: it rates how clean the *background* behind the speech is, which
is the only measurement in this pipeline that corresponds to the sheet's
`acoustic_condition` column. Stage 10 renders it; this stage just records
the number, so the studio-clean/noisy thresholds can be re-tuned without
re-running the model.

Only technical failures (missing file, a scoring crash) cause a drop.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .quality_backend import DNSMOSBackend, QualityBackend

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage8_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage9_manifest.jsonl",
    "dropped_log_path": "data/logs/stage9_dropped.jsonl",
}

STAGE_NAME = "stage9_quality_tag"


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Module-level variables for the worker process to hold its ONNX backend instance
_worker_quality_backend: Optional[QualityBackend] = None
_worker_config: Dict[str, Any] = {}
_worker_dry_run: bool = False

def _init_worker(config: Dict[str, Any], dry_run: bool) -> None:
    """Initialize the global quality backend for this worker process."""
    global _worker_quality_backend, _worker_config, _worker_dry_run
    _worker_config = config
    _worker_dry_run = dry_run
    
    # Initialize the model on this specific process
    _worker_quality_backend = DNSMOSBackend()

def _process_single_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single record. Returns a dict with results to be handled by the main process."""
    global _worker_quality_backend, _worker_config, _worker_dry_run
    src = Path(record["local_path"])
    
    result: Dict[str, Any] = {
        "record": record,
        "dropped": [],
        "passed_records": [],
        "logs": [],
    }

    if not src.exists():
        result["dropped"].append({"local_path": str(src), "reason": "missing_file"})
        return result

    try:
        if _worker_quality_backend is None:
            raise RuntimeError("Quality backend not initialized in worker")
        scores = _worker_quality_backend.score(src, int(record.get("sample_rate", 16000)))
    except Exception as exc:
        result["dropped"].append({"local_path": str(src), "reason": "scoring_failed"})
        import traceback
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        return result

    out_record = dict(record)
    out_record["quality_score"] = round(float(scores["ovrl"]), 4)
    for name in ("sig", "bak", "p808"):
        if name in scores:
            out_record[f"dnsmos_{name}"] = round(float(scores[name]), 4)
            
    result["passed_records"].append(out_record)

    if _worker_dry_run:
        result["logs"].append({
            "level": "INFO",
            "msg": f"[dry-run] would keep {src} (quality_score={out_record['quality_score']:.2f}, bak={out_record.get('dnsmos_bak', 'n/a')})"
        })

    return result


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    quality_backend: Optional[QualityBackend] = None,
) -> Dict[str, int]:
    """Run DNSMOS quality scoring over every stage8 manifest entry, tagging
    each kept clip with `quality_score`.

    Writes the stage9 manifest and dropped-log jsonl files (both always
    (re)written). This stage never writes audio -- `dry_run` only
    suppresses the extra "would keep" log line, since there's no file
    write to skip.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)

    records = _read_manifest(manifest_path)
    passed = 0
    dropped = 0

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        def handle_result(result: Dict[str, Any]) -> None:
            nonlocal passed, dropped

            for drop_event in result.get("dropped", []):
                drop_event["stage"] = STAGE_NAME
                dropped_f.write(json.dumps(drop_event) + "\n")
                dropped += 1

            if "error" in result:
                if "traceback" in result:
                    with (dropped_log_path.parent / "debug_traceback.txt").open("a", encoding="utf-8") as dbgf:
                        dbgf.write(f"Failed {result['record']['local_path']}:\n{result['traceback']}\n")
                logger.warning("quality scoring failed for %s: %s", result["record"]["local_path"], result["error"])

            for log in result.get("logs", []):
                if log["level"] == "INFO":
                    logger.info(log["msg"])
                elif log["level"] == "WARNING":
                    logger.warning(log["msg"])

            for out_record in result.get("passed_records", []):
                manifest_f.write(json.dumps(out_record) + "\n")
                passed += 1

        if quality_backend is not None:
            global _worker_quality_backend, _worker_config, _worker_dry_run
            _worker_quality_backend = quality_backend
            _worker_config = config
            _worker_dry_run = dry_run

            for record in records:
                handle_result(_process_single_record(record))
        else:
            import concurrent.futures

            workers = config.get("workers", 5)
            spawn_context = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=spawn_context,
                initializer=_init_worker,
                initargs=(config, dry_run),
            ) as executor:
                futures = [executor.submit(_process_single_record, record) for record in records]
                for future in concurrent.futures.as_completed(futures):
                    handle_result(future.result())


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
    parser = argparse.ArgumentParser(description="Stage 9: quality tag")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage8 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage9.yaml"), help="Path to stage9 YAML config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log tagging decisions without the extra 'would keep' detail"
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
