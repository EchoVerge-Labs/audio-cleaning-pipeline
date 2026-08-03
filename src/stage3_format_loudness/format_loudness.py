"""Stage 3: format + loudness.

Reads the stage2 manifest, converts every listed file to a consistent
format/sample-rate/channel-count via ffmpeg, then normalizes integrated
loudness to a target LUFS with pyloudnorm. This stabilizes levels across
sources before VAD (stage 4) runs. Original files are never touched --
normalized audio is written to a separate output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "manifest_path": "data/manifests/stage2_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage3_manifest.jsonl",
    "dropped_log_path": "data/logs/stage3_dropped.jsonl",
    "output_dir": "data/processed/stage3",
    "target_lufs": -23.0,
    "target_sample_rate": 16000,
    "target_channels": 1,
    "output_format": "wav",
    "peak_ceiling": 0.98,
    "ffmpeg_binary": "ffmpeg",
}

STAGE_NAME = "stage3_format_loudness"


class LoudnessError(Exception):
    """Raised when a file can't be converted or its loudness can't be normalized.

    `.reason` is one of "missing_file", "ffmpeg_conversion_failed", or
    "loudness_unmeasurable" (integrated loudness is -inf/nan -- every block
    fell below pyloudnorm's absolute gate, i.e. effectively silent).
    """

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


@dataclass
class LoudnessResult:
    data: np.ndarray
    sample_rate: int
    input_lufs: float
    output_lufs: float
    gain_db: float


def _ffmpeg_convert(src: Path, dst: Path, sample_rate: int, channels: int, ffmpeg_binary: str) -> None:
    """Convert/resample/downmix `src` to a PCM wav at `dst` via ffmpeg."""
    cmd = [
        ffmpeg_binary,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(dst),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        raise LoudnessError("ffmpeg_conversion_failed", f"failed to invoke ffmpeg for {src}: {exc}") from exc

    if result.returncode != 0:
        raise LoudnessError(
            "ffmpeg_conversion_failed", f"ffmpeg failed for {src}: {result.stderr.strip()}"
        )


def measure_and_normalize(data: np.ndarray, sample_rate: int, target_lufs: float, peak_ceiling: float) -> LoudnessResult:
    """Measure integrated loudness of `data` and normalize it to `target_lufs`.

    Scales down (preserving relative levels) if the normalized signal would
    exceed `peak_ceiling`, trading a small LUFS undershoot for headroom.
    Raises LoudnessError("loudness_unmeasurable") if the input is too quiet
    for pyloudnorm's absolute gate to produce a finite reading.
    """
    meter = pyln.Meter(sample_rate)
    input_lufs = meter.integrated_loudness(data)

    if not np.isfinite(input_lufs):
        raise LoudnessError("loudness_unmeasurable", "integrated loudness is -inf/nan (effectively silent)")

    normalized = pyln.normalize.loudness(data, input_lufs, target_lufs)

    peak = float(np.max(np.abs(normalized))) if normalized.size else 0.0
    if peak > peak_ceiling:
        normalized = normalized * (peak_ceiling / peak)

    output_lufs = meter.integrated_loudness(normalized)
    gain_db = target_lufs - input_lufs
    return LoudnessResult(
        data=normalized, sample_rate=sample_rate, input_lufs=input_lufs, output_lufs=output_lufs, gain_db=gain_db
    )


def _unique_destination(dest: Path) -> Path:
    """Avoid clobbering an existing output file of the same name."""
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    i = 1
    while True:
        candidate = dest.with_name(f"{stem}__{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def _read_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def process(manifest_path: Path, config: dict[str, Any], dry_run: bool = False) -> dict[str, int]:
    """Run format conversion + loudness normalization over every stage2 manifest entry.

    Writes the stage3 manifest and dropped-log jsonl files (both always
    (re)written). Normalized audio is written under `output_dir` unless
    `dry_run` is True, in which case the write is skipped but still logged.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    output_dir = Path(config["output_dir"])
    target_lufs = float(config["target_lufs"])
    target_sample_rate = int(config["target_sample_rate"])
    target_channels = int(config["target_channels"])
    peak_ceiling = float(config["peak_ceiling"])
    ffmpeg_binary = config["ffmpeg_binary"]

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
        for record in records:
            src = Path(record["local_path"])

            try:
                if not src.exists():
                    raise LoudnessError("missing_file", f"missing file: {src}")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_wav = Path(tmp_dir) / "converted.wav"
                    _ffmpeg_convert(src, tmp_wav, target_sample_rate, target_channels, ffmpeg_binary)
                    data, sample_rate = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
                    result = measure_and_normalize(data, sample_rate, target_lufs, peak_ceiling)
            except LoudnessError as exc:
                dropped_f.write(
                    json.dumps({"local_path": str(src), "reason": exc.reason, "stage": STAGE_NAME}) + "\n"
                )
                dropped += 1
                continue

            duration_s = len(result.data) / result.sample_rate if result.sample_rate else 0.0
            out_record = dict(record)
            out_record.update(
                {
                    "duration_s": round(duration_s, 6),
                    "sample_rate": result.sample_rate,
                    "channels": target_channels,
                    "input_lufs": round(float(result.input_lufs), 4),
                    "output_lufs": round(float(result.output_lufs), 4),
                    "gain_db": round(float(result.gain_db), 4),
                }
            )

            if dry_run:
                out_record["local_path"] = str((output_dir / src.stem).with_suffix(f".{config['output_format']}"))
                logger.info("[dry-run] would write normalized %s", out_record["local_path"])
            else:
                dest = _unique_destination((output_dir / src.stem).with_suffix(f".{config['output_format']}"))
                sf.write(str(dest), result.data, result.sample_rate)
                out_record["local_path"] = str(dest.resolve())
                logger.info("normalized %s -> %s (%.2f LUFS -> %.2f LUFS)", src, dest, result.input_lufs, result.output_lufs)

            manifest_f.write(json.dumps(out_record) + "\n")
            passed += 1

    logger.info("%s: %d passed, %d dropped, %d total", STAGE_NAME, passed, dropped, len(records))
    return {"passed": passed, "dropped": dropped, "total": len(records)}


def load_config(config_path: Optional[Path]) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3: format + loudness")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage2 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage3.yaml"), help="Path to stage3 YAML config"
    )
    parser.add_argument("--target-lufs", type=float, default=None, help="Override target_lufs from config")
    parser.add_argument(
        "--dry-run", action="store_true", help="Log what would be written without writing normalized audio"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    if args.target_lufs is not None:
        config["target_lufs"] = args.target_lufs

    manifest_path = args.manifest or Path(config["manifest_path"])
    summary = process(manifest_path, config, dry_run=args.dry_run)
    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
