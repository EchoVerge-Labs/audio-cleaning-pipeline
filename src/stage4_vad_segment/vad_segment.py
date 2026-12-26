"""Stage 4: VAD + segmentation.

Reads the stage3 manifest, runs Silero VAD over each normalized file to
find speech spans, then packs those spans into multi-sentence clips
targeting [target_min_s, target_max_s] (segmentation.pack_segments):
short pauses between spans are absorbed into a growing clip, a hard pause
(>= hard_pause_ms) or reaching target_max_s closes it, tiny leftover
fragments (< min_clip_s) are merged into the next clip or dropped, and
files with no detected speech are dropped entirely. Each kept clip is
written as its own wav file, with a manifest record carrying forward the
parent file's metadata (source_video_id, channel, etc.) plus
`cut_reason`/`short_flag` for stage 10 to prioritize review.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf
import yaml

from .segmentation import pack_segments
from src.device import resolve_device

from .vad_backend import SUPPORTED_SAMPLE_RATES, SileroVadBackend, VadBackend

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage3_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage4_manifest.jsonl",
    "dropped_log_path": "data/logs/stage4_dropped.jsonl",
    "output_dir": "data/processed/stage4",
    # Segmentation targets: pack spans into clips in [target_min_s, target_max_s].
    "target_min_s": 10.0,
    "target_max_s": 20.0,
    "hard_pause_ms": 2000,
    "soft_pause_ms": 300,
    "search_window_s": 5.0,
    "min_clip_s": 1.0,
    "pad_ms": 125,
    "max_edge_silence_ms": 500,
    # Silero VAD tuning, passed through to get_speech_timestamps.
    # min_silence_duration_ms is driven by soft_pause_ms below it so a gap
    # is never silently merged away before segmentation can see it as a
    # pause candidate.
    "vad_threshold": 0.5,
    "min_speech_duration_ms": 250,
    "speech_pad_ms": 30,
    # Torch device for the model: "auto" (GPU when this box has one, else
    # CPU), "cpu", or "cuda"/"cuda:N" to pin one explicitly.
    "device": "auto",
}

STAGE_NAME = "stage4_vad_segment"


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Module-level variables for the worker process to hold its VAD backend instance
_worker_vad_backend: Optional[VadBackend] = None
_worker_config: Dict[str, Any] = {}
_worker_dry_run: bool = False

def _init_worker(config: Dict[str, Any], dry_run: bool) -> None:
    """Initialize the global VAD backend for this worker process."""
    global _worker_vad_backend, _worker_config, _worker_dry_run
    _worker_config = config
    _worker_dry_run = dry_run
    
    # Initialize the model on this specific process
    _worker_vad_backend = SileroVadBackend(
        threshold=config["vad_threshold"],
        min_speech_duration_ms=config["min_speech_duration_ms"],
        min_silence_duration_ms=int(config["soft_pause_ms"]),
        speech_pad_ms=config["speech_pad_ms"],
        device=resolve_device(config.get("device")),
    )

def _process_single_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single record. Returns a dict with results to be handled by the main process."""
    global _worker_vad_backend, _worker_config, _worker_dry_run
    src = Path(record["local_path"])
    
    result: Dict[str, Any] = {
        "record": record,
        "dropped": [],
        "passed_records": [],
        "logs": []
    }
    
    if not src.exists():
        result["dropped"].append({"local_path": str(src), "reason": "missing_file"})
        return result

    audio, sample_rate = sf.read(str(src), dtype="float32", always_2d=False)

    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        result["dropped"].append({"local_path": str(src), "reason": "unsupported_sample_rate", "sample_rate": sample_rate})
        return result

    try:
        if _worker_vad_backend is None:
            raise RuntimeError("VAD backend not initialized in worker")
        speech_spans = _worker_vad_backend.get_speech_timestamps(audio, sample_rate)
    except Exception as exc:
        result["dropped"].append({"local_path": str(src), "reason": "vad_failed"})
        result["error"] = str(exc)
        return result

    if not speech_spans:
        result["dropped"].append({"local_path": str(src), "reason": "no_speech_detected"})
        return result

    audio_duration_s = len(audio) / sample_rate
    target_min_s = float(_worker_config["target_min_s"])
    target_max_s = float(_worker_config["target_max_s"])
    
    clips, dropped_short_spans = pack_segments(
        speech_spans,
        audio_duration_s,
        target_min_s,
        target_max_s,
        float(_worker_config["hard_pause_ms"]),
        float(_worker_config["soft_pause_ms"]),
        float(_worker_config["search_window_s"]),
        float(_worker_config["min_clip_s"]),
        float(_worker_config["pad_ms"]),
        float(_worker_config["max_edge_silence_ms"]),
    )

    for span_start, span_end in dropped_short_spans:
        result["dropped"].append({
            "local_path": str(src), 
            "reason": "segment_too_short", 
            "start_s": round(span_start, 3), 
            "end_s": round(span_end, 3)
        })

    stem = src.stem
    output_dir = Path(_worker_config["output_dir"])
    
    for i, clip in enumerate(clips):
        if clip.short_flag:
            result["logs"].append({
                "level": "INFO", 
                "msg": f"{src} clip {i} is under target_min_s ({clip.duration_s:.2f}s < {target_min_s:.1f}s), reason={clip.cut_reason}"
            })
        if clip.duration_s > target_max_s:
            result["logs"].append({
                "level": "WARNING", 
                "msg": f"{src} clip {i} exceeds target_max_s ({clip.duration_s:.2f}s > {target_max_s:.1f}s) -- no valid pause to split on"
            })

        start_idx = int(clip.start_s * sample_rate)
        end_idx = int(clip.end_s * sample_rate)
        segment_audio = audio[start_idx:end_idx]

        dest = output_dir / f"{stem}_{i:03d}.wav"
        if not _worker_dry_run:
            sf.write(str(dest), segment_audio, sample_rate)

        out_record = dict(record)
        out_record.update(
            {
                "local_path": str(dest.resolve()) if not _worker_dry_run else str(dest),
                "parent_local_path": str(src.resolve()),
                "segment_index": i,
                "start_s": round(clip.start_s, 3),
                "end_s": round(clip.end_s, 3),
                "duration_s": round(clip.duration_s, 3),
                "sample_rate": sample_rate,
                "cut_reason": clip.cut_reason,
                "short_flag": clip.short_flag,
            }
        )
        result["passed_records"].append(out_record)
        
    return result


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    vad_backend: Optional[VadBackend] = None,
) -> Dict[str, int]:
    """Run VAD + segmentation over every stage3 manifest entry.

    Writes the stage4 manifest and dropped-log jsonl files (both always
    (re)written). Clip audio is written under `output_dir` unless
    `dry_run` is True, in which case the write is skipped but still
    logged. `passed`/`dropped` count clip-level outcomes (one input file
    can produce many clips or several drop events); `total_files` is the
    number of stage3 manifest entries processed.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    output_dir = Path(config["output_dir"])
    target_min_s = float(config["target_min_s"])
    target_max_s = float(config["target_max_s"])
    hard_pause_ms = float(config["hard_pause_ms"])
    soft_pause_ms = float(config["soft_pause_ms"])
    search_window_s = float(config["search_window_s"])
    min_clip_s = float(config["min_clip_s"])
    pad_ms = float(config["pad_ms"])
    max_edge_silence_ms = float(config["max_edge_silence_ms"])

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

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
                logger.warning("VAD failed for %s: %s", result["record"]["local_path"], result["error"])
            for log in result.get("logs", []):
                if log["level"] == "INFO":
                    logger.info(log["msg"])
                elif log["level"] == "WARNING":
                    logger.warning(log["msg"])

            for out_record in result.get("passed_records", []):
                manifest_f.write(json.dumps(out_record) + "\n")
                passed += 1

        if vad_backend is not None:
            global _worker_vad_backend, _worker_config, _worker_dry_run
            _worker_vad_backend = vad_backend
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


    logger.info("%s: %d clips passed, %d dropped, %d input files", STAGE_NAME, passed, dropped, len(records))
    return {"passed": passed, "dropped": dropped, "total": passed + dropped, "total_files": len(records)}


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 4: VAD + segmentation")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage3 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage4.yaml"), help="Path to stage4 YAML config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log what would be written without writing clip audio"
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
