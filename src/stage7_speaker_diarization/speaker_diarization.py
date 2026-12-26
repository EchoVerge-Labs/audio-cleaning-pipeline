"""Stage 7: speaker diarization.

Reads the stage6 manifest and runs pyannote-audio's speaker-diarization
pipeline over each clip, flagging whether two or more different speakers
talk over one another anywhere in the clip. This is a TAGGING step, not a
filter -- overlap is metadata for downstream training/eval decisions, not
a reason to drop a clip. Only technical failures (missing file, a
diarization crash) cause a drop -- see CLAUDE.md.

Full per-speaker diarization output (who spoke when) is more than this
pipeline needs; only the derived `overlap_flag` boolean is carried
forward. Full diarization is only needed if building speaker-task eval
data separately, which is out of scope here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.device import is_device_failure, resolve_device

from .diarization_backend import DiarizationBackend, PyannoteDiarizationBackend

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage6_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage7_manifest.jsonl",
    "dropped_log_path": "data/logs/stage7_dropped.jsonl",
    # Minimum duration (seconds) two different speakers' spans must overlap
    # before the clip gets overlap_flag=true -- filters out diarization
    # jitter at speaker-turn boundaries rather than genuine overlapping
    # speech.
    "min_overlap_duration_s": 0.3,
    # pyannote-audio pretrained pipeline. Gated on the Hugging Face Hub --
    # accept the model's license and put a token in hf_token_path (falls
    # back to the HF_TOKEN environment variable if that file is missing).
    "model_source": "pyannote/speaker-diarization-3.1",
    "hf_token_path": "secrets/huggingface_secret.json",
    # Torch device for the model: "auto" (GPU when this box has one, else
    # CPU), "cpu", or "cuda"/"cuda:N" to pin one explicitly.
    "device": "auto",
}

STAGE_NAME = "stage7_speaker_diarization"


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def count_speakers(spans: List[Tuple[float, float, str]]) -> int:
    """How many distinct speakers the diarizer heard in this clip.

    Free: the backend already labels every turn with a speaker, and
    `has_overlap` already reads those labels -- counting the distinct ones
    costs nothing extra and is the only place in the pipeline that knows
    it. Stage 10 renders it into the sheet's wording ("single"/"two"/
    "multiple").

    Treat it as a tag, not a measurement to trust blindly: diarizers tend
    to miss a speaker who only interjects briefly, so a 15s clip of a
    two-person interview can legitimately come back as 1.
    """
    return len({speaker for _, _, speaker in spans})


def has_overlap(spans: List[Tuple[float, float, str]], min_overlap_duration_s: float = 0.0) -> bool:
    """True if any two *different* speakers' spans overlap in time by at
    least `min_overlap_duration_s`. Same-speaker spans (e.g. adjoining
    turns from a diarization backend) never count as overlap."""
    sorted_spans = sorted(spans, key=lambda s: s[0])
    for i, (start_i, end_i, speaker_i) in enumerate(sorted_spans):
        for start_j, end_j, speaker_j in sorted_spans[i + 1 :]:
            if start_j >= end_i:
                break  # spans sorted by start -- no later span can overlap span i either
            if speaker_j == speaker_i:
                continue
            overlap_duration = min(end_i, end_j) - start_j
            if overlap_duration >= min_overlap_duration_s:
                return True
    return False


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    diarization_backend: Optional[DiarizationBackend] = None,
    progress=None,
) -> Dict[str, int]:
    """Run speaker diarization over every stage6 manifest entry, tagging
    each kept clip with `overlap_flag`.

    Writes the stage7 manifest and dropped-log jsonl files (both always
    (re)written). This stage never writes audio -- `dry_run` only
    suppresses the extra "would keep" log line, since there's no file
    write to skip.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    min_overlap_duration_s = float(config["min_overlap_duration_s"])

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)

    if diarization_backend is None:
        diarization_backend = PyannoteDiarizationBackend(
            model_source=config["model_source"],
            hf_token_path=Path(config["hf_token_path"]),
            device=resolve_device(config.get("device")),
        )

    records = _read_manifest(manifest_path)
    passed = 0
    dropped = 0

    def log_dropped(local_path: str, reason: str, **extra: Any) -> None:
        nonlocal dropped
        dropped_f.write(json.dumps({"local_path": local_path, "reason": reason, "stage": STAGE_NAME, **extra}) + "\n")
        dropped += 1

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        for index, record in enumerate(records, start=1):
            src = Path(record["local_path"])

            if not src.exists():
                log_dropped(str(src), "missing_file")
                continue

            try:
                spans = diarization_backend.diarize(src)
            except Exception as exc:
                if is_device_failure(exc):
                    raise
                log_dropped(str(src), "diarization_failed")
                logger.warning("speaker diarization failed for %s: %s", src, exc)
                continue

            overlap_flag = has_overlap(spans, min_overlap_duration_s)

            out_record = dict(record)
            out_record["overlap_flag"] = overlap_flag
            out_record["speaker_count"] = count_speakers(spans)
            manifest_f.write(json.dumps(out_record) + "\n")
            passed += 1
            if progress:
                progress("diarization", {"record": index, "state": "running"})

            if dry_run:
                logger.info(
                    "[dry-run] would keep %s (overlap_flag=%s, speaker_count=%d)",
                    src,
                    overlap_flag,
                    out_record["speaker_count"],
                )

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
    parser = argparse.ArgumentParser(description="Stage 7: speaker diarization")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage6 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage7.yaml"), help="Path to stage7 YAML config"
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
