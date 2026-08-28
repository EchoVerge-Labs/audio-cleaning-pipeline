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
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf
import yaml

from .segmentation import pack_segments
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

    if vad_backend is None:
        vad_backend = SileroVadBackend(
            threshold=config["vad_threshold"],
            min_speech_duration_ms=config["min_speech_duration_ms"],
            min_silence_duration_ms=int(soft_pause_ms),
            speech_pad_ms=config["speech_pad_ms"],
        )

    records = _read_manifest(manifest_path)
    passed = 0
    dropped = 0

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        import concurrent.futures
        import threading
        lock = threading.Lock()

        def log_dropped(local_path: str, reason: str, **extra: Any) -> None:
            # Assumes caller holds lock
            dropped_f.write(json.dumps({"local_path": local_path, "reason": reason, "stage": STAGE_NAME, **extra}) + "\n")

        def process_single_record(record: Dict[str, Any]) -> None:
            nonlocal passed, dropped
            src = Path(record["local_path"])

            if not src.exists():
                with lock:
                    log_dropped(str(src), "missing_file")
                    dropped += 1
                return

            audio, sample_rate = sf.read(str(src), dtype="float32", always_2d=False)

            if sample_rate not in SUPPORTED_SAMPLE_RATES:
                with lock:
                    log_dropped(str(src), "unsupported_sample_rate", sample_rate=sample_rate)
                    dropped += 1
                return

            try:
                # Thread-safe PyTorch inference
                speech_spans = vad_backend.get_speech_timestamps(audio, sample_rate)
            except Exception as exc:
                with lock:
                    log_dropped(str(src), "vad_failed")
                    dropped += 1
                    logger.warning("VAD failed for %s: %s", src, exc)
                return

            if not speech_spans:
                with lock:
                    log_dropped(str(src), "no_speech_detected")
                    dropped += 1
                return

            audio_duration_s = len(audio) / sample_rate
            clips, dropped_short_spans = pack_segments(
                speech_spans,
                audio_duration_s,
                target_min_s,
                target_max_s,
                hard_pause_ms,
                soft_pause_ms,
                search_window_s,
                min_clip_s,
                pad_ms,
                max_edge_silence_ms,
            )

            with lock:
                for span_start, span_end in dropped_short_spans:
                    log_dropped(str(src), "segment_too_short", start_s=round(span_start, 3), end_s=round(span_end, 3))
                    dropped += 1

            stem = src.stem
            
            # Write clips safely
            local_passed = 0
            records_to_write = []
            
            for i, clip in enumerate(clips):
                if clip.short_flag:
                    logger.info(
                        "%s clip %d is under target_min_s (%.2fs < %.1fs), reason=%s",
                        src,
                        i,
                        clip.duration_s,
                        target_min_s,
                        clip.cut_reason,
                    )
                if clip.duration_s > target_max_s:
                    logger.warning(
                        "%s clip %d exceeds target_max_s (%.2fs > %.1fs) -- no valid pause to split on",
                        src,
                        i,
                        clip.duration_s,
                        target_max_s,
                    )

                start_idx = int(clip.start_s * sample_rate)
                end_idx = int(clip.end_s * sample_rate)
                segment_audio = audio[start_idx:end_idx]

                dest = output_dir / f"{stem}_{i:03d}.wav"
                if not dry_run:
                    sf.write(str(dest), segment_audio, sample_rate)

                out_record = dict(record)
                out_record.update(
                    {
                        "local_path": str(dest.resolve()) if not dry_run else str(dest),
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
                records_to_write.append(out_record)
                local_passed += 1
                
            with lock:
                for out_record in records_to_write:
                    manifest_f.write(json.dumps(out_record) + "\n")
                passed += local_passed

        workers = config.get("workers", 5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_single_record, record) for record in records]
            for future in concurrent.futures.as_completed(futures):
                future.result()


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
