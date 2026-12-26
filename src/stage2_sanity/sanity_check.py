"""Stage 2: sanity + corruption check.

Globs a directory of raw audio files (no manifest exists yet at this point
in the pipeline), verifies each file decodes, has non-zero duration, isn't
dead silent, and reports a readable sample rate/channel count. Passing files
are recorded in a manifest; failing files are logged with a reason and
quarantined (moved, never deleted).

Globbing a directory rather than reading an upstream manifest is what lets
this stage be the entry point for a plain zip of audio, with no stage 0/1
run behind it. The cost is that it's also where per-file metadata
historically died: everything stage 0/1 knew about a file (source_video_id,
channel, and -- since the sheet-driven front door -- its language and
genre) got dropped here and never reached stages 8-10, which need it.
`upstream_manifest_path` fixes that without giving up the glob: when set,
each globbed file is rejoined to its upstream record by filename stem
(stage 0 and stage 1 both name downloads `{source_video_id}.{ext}`), and
those fields ride along in the output record. Left unset -- the zip-upload
case -- this stage behaves exactly as it always did.

When the join is on, a globbed file with no upstream record is dropped as
`no_upstream_record` (`require_upstream_record`). Such a file is a
leftover from an earlier download into the same directory -- e.g. stage 0
rerun with a narrower row selection, which rewrites its manifest but can't
know about files it didn't download this time. Passing it on would cost
stages 3-9 their full compute for clips with no language (so stage 6
judges them with no sheet prior) and no genre (so stage 10 drops them
anyway as `missing_sheet_metadata`). The file is left where it is, not
quarantined: nothing is wrong with the audio.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "audio_extensions": [".wav", ".mp3", ".m4a", ".opus"],
    "silence_rms_threshold": 0.001,
    "manifest_path": "data/manifests/stage2_manifest.jsonl",
    "dropped_log_path": "data/logs/stage2_dropped.jsonl",
    "quarantine_dir": "data/quarantine/stage2",
    "upstream_manifest_path": None,
    "require_upstream_record": True,
}

STAGE_NAME = "stage2_sanity"

# Fields this stage measures itself. An upstream record can't override
# them -- a stale duration_s copied forward from stage 0 would quietly
# outrank the one actually decoded here.
_MEASURED_FIELDS = frozenset({"local_path", "duration_s", "sample_rate", "channels", "rms_energy"})


class SanityCheckError(Exception):
    """Raised when a file can't be decoded/read.

    `.reason` is one of "unreadable" (missing, empty, or invalid
    sample_rate/channels) or "corrupt" (exists but audio data can't be
    decoded by either soundfile or torchaudio).
    """

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


@dataclass
class AudioMetrics:
    duration_s: float
    sample_rate: int
    channels: int
    rms_energy: float


def _load_with_soundfile(path: Path) -> AudioMetrics:
    with sf.SoundFile(str(path)) as f:
        sample_rate = f.samplerate
        channels = f.channels
        frames = f.frames
        data = f.read(dtype="float32", always_2d=True)

    if sample_rate <= 0 or channels <= 0:
        raise SanityCheckError("unreadable", f"invalid sample_rate/channels for {path}")

    duration_s = frames / sample_rate if sample_rate else 0.0
    rms_energy = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
    return AudioMetrics(duration_s=duration_s, sample_rate=sample_rate, channels=channels, rms_energy=rms_energy)


def _load_with_torchaudio(path: Path) -> AudioMetrics:
    try:
        import torchaudio
    except ImportError as exc:
        raise SanityCheckError(
            "corrupt", f"soundfile failed to decode {path} and torchaudio is not installed"
        ) from exc

    try:
        waveform, sample_rate = torchaudio.load(str(path))
    except Exception as exc:
        raise SanityCheckError("corrupt", f"torchaudio failed to decode {path}: {exc}") from exc

    channels = waveform.shape[0]
    num_frames = waveform.shape[1]
    if sample_rate <= 0 or channels <= 0:
        raise SanityCheckError("unreadable", f"invalid sample_rate/channels for {path}")

    duration_s = num_frames / sample_rate if sample_rate else 0.0
    rms_energy = float(waveform.pow(2).mean().sqrt()) if num_frames else 0.0
    return AudioMetrics(duration_s=duration_s, sample_rate=sample_rate, channels=channels, rms_energy=rms_energy)


def analyze_audio(path: Path) -> AudioMetrics:
    """Decode `path` and return its duration/sample_rate/channels/rms_energy.

    Tries soundfile first (covers wav/flac/mp3/ogg-opus), falling back to
    torchaudio for formats libsndfile can't open (e.g. m4a). Raises
    SanityCheckError if neither backend can decode the file.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise SanityCheckError("unreadable", f"missing or empty file: {path}")

    try:
        return _load_with_soundfile(path)
    except SanityCheckError:
        raise
    except Exception as sf_exc:
        try:
            return _load_with_torchaudio(path)
        except SanityCheckError:
            raise
        except Exception as ta_exc:
            raise SanityCheckError(
                "corrupt",
                f"soundfile error: {sf_exc}; torchaudio error: {ta_exc}",
            ) from ta_exc


def classify(metrics: AudioMetrics, silence_rms_threshold: float) -> Optional[str]:
    """Return a drop reason for `metrics`, or None if the file passes."""
    if metrics.duration_s <= 0:
        return "zero_duration"
    if metrics.rms_energy < silence_rms_threshold:
        return "dead_silent"
    return None


def find_audio_files(audio_dir: Path, extensions: list[str]) -> list[Path]:
    """Recursively glob `audio_dir` for files matching `extensions`."""
    exts = {e.lower() for e in extensions}
    return sorted(p for p in Path(audio_dir).rglob("*") if p.is_file() and p.suffix.lower() in exts)


def load_upstream_metadata(upstream_manifest_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """Read a stage 0/1 manifest into {filename stem: carry-forward fields}.

    Keyed on the stem rather than the full path because stage 0/1 write
    absolute paths at download time and this stage resolves its own, so
    the two strings can differ (drive letter case, symlinks, a run dir
    moved between machines) for the same file. The stem is
    `source_video_id` -- the Drive file id for stage 0/1 downloads --
    unique per file by construction.
    """
    if upstream_manifest_path is None:
        return {}

    path = Path(upstream_manifest_path)
    if not path.exists():
        logger.warning("upstream_manifest_path %s doesn't exist; continuing without joined metadata", path)
        return {}

    metadata: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            local_path = record.get("local_path")
            if not local_path:
                continue
            metadata[Path(local_path).stem] = {k: v for k, v in record.items() if k not in _MEASURED_FIELDS}
    return metadata


def _unique_destination(dest: Path) -> Path:
    """Avoid clobbering an existing quarantined file of the same name."""
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    i = 1
    while True:
        candidate = dest.with_name(f"{stem}__{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def process(audio_dir: Path, config: dict[str, Any], dry_run: bool = False) -> dict[str, int]:
    """Run the sanity check over every audio file found in `audio_dir`.

    Writes the manifest and dropped-log jsonl files (both files are always
    (re)written). Failing files are moved into quarantine unless `dry_run` is
    True, in which case the move is skipped but still logged.
    """
    audio_dir = Path(audio_dir)
    manifest_path = Path(config["manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    quarantine_dir = Path(config["quarantine_dir"])
    silence_rms_threshold = float(config["silence_rms_threshold"])
    extensions = config["audio_extensions"]
    upstream = config.get("upstream_manifest_path")
    upstream_metadata = load_upstream_metadata(Path(upstream) if upstream else None)
    # Only when the manifest is actually there: a missing one is already a
    # warning above, and requiring a match against it would drop everything.
    require_upstream = bool(config.get("require_upstream_record", True)) and bool(upstream) and Path(upstream).exists()

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        quarantine_dir.mkdir(parents=True, exist_ok=True)

    files = find_audio_files(audio_dir, extensions)
    passed = 0
    dropped = 0

    with manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        for path in files:
            local_path = str(path.resolve())
            if require_upstream and path.stem not in upstream_metadata:
                dropped_f.write(
                    json.dumps({"local_path": local_path, "reason": "no_upstream_record", "stage": STAGE_NAME}) + "\n"
                )
                dropped += 1
                logger.warning("%s has no record in %s, dropping (leftover from an earlier download?)", path, upstream)
                continue

            try:
                metrics = analyze_audio(path)
                reason = classify(metrics, silence_rms_threshold)
            except SanityCheckError as exc:
                metrics = None
                reason = exc.reason

            if reason is None:
                record = {
                    **upstream_metadata.get(path.stem, {}),
                    "local_path": local_path,
                    "duration_s": round(metrics.duration_s, 6),
                    "sample_rate": metrics.sample_rate,
                    "channels": metrics.channels,
                    "rms_energy": round(metrics.rms_energy, 8),
                }
                manifest_f.write(json.dumps(record) + "\n")
                passed += 1
                continue

            record = {"local_path": local_path, "reason": reason, "stage": STAGE_NAME}
            dropped_f.write(json.dumps(record) + "\n")
            dropped += 1

            if dry_run:
                logger.info("[dry-run] would quarantine %s (%s)", path, reason)
            else:
                dest = _unique_destination(quarantine_dir / path.name)
                shutil.move(str(path), str(dest))
                logger.info("quarantined %s -> %s (%s)", path, dest, reason)

    logger.info("%s: %d passed, %d dropped, %d total", STAGE_NAME, passed, dropped, len(files))
    return {"passed": passed, "dropped": dropped, "total": len(files)}


def load_config(config_path: Optional[Path]) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2: sanity + corruption check")
    parser.add_argument("--audio-dir", required=True, type=Path, help="Directory of raw audio files to glob")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage2.yaml"), help="Path to stage2 YAML config"
    )
    parser.add_argument(
        "--silence-rms-threshold",
        type=float,
        default=None,
        help="Override silence_rms_threshold from config",
    )
    parser.add_argument(
        "--upstream-manifest",
        type=Path,
        default=None,
        help="Stage 0/1 manifest to rejoin per-file metadata (language, genre, channel) from",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log what would be dropped without moving files"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    if args.silence_rms_threshold is not None:
        config["silence_rms_threshold"] = args.silence_rms_threshold
    if args.upstream_manifest is not None:
        config["upstream_manifest_path"] = str(args.upstream_manifest)

    summary = process(args.audio_dir, config, dry_run=args.dry_run)
    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
