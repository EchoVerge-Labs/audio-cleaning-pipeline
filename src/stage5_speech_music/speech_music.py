"""Stage 5: speech vs music/noise.

Reads the stage4 manifest and runs inaSpeechSegmenter over each clip to
classify it into speech/music/noise/no-energy spans. Stage4's VAD detects
voiced *energy*, not speech specifically, so rhythmic music or sustained
noise can still produce a clip VAD thought was speech -- this stage is the
real speech/music/noise classifier that catches those before language ID
(stage6) wastes a language-ID pass on non-speech audio.

A clip is dropped if the fraction of its duration classified as speech
falls below `min_speech_ratio`; everything else is kept as-is (no audio is
read into memory or rewritten -- inaSpeechSegmenter decodes each clip
itself, and this stage only filters/annotates the manifest).

The span labels carry more than the drop decision needs, and the rest is
recorded rather than thrown away:

- `music_ratio` / `noise_ratio` alongside `speech_ratio`, because "kept,
  but a seventh of it is background music" is a real property of a clip
  and stage 10 renders it as `acoustic_condition`;
- with `detect_gender` on, inaSpeechSegmenter splits speech into `male`
  and `female` spans instead of one `speech` label, so the per-clip
  speaking time of each is free here and nowhere else in the pipeline.
  Stage 10 renders that as `speaker_gender`.

Both are measurements, not labels: this stage records seconds and ratios,
and the sheet's vocabulary ("both", "background_music") is applied once,
at stage 10, where re-tuning a threshold costs nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .segmenter_backend import SPEECH_LABELS, InaSpeechMusicBackend, SpeechMusicBackend

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage4_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage5_manifest.jsonl",
    "dropped_log_path": "data/logs/stage5_dropped.jsonl",
    # Minimum fraction of a clip's duration that must be classified speech
    # (vs. music/noise/no-energy) to keep it.
    "min_speech_ratio": 0.5,
    # inaSpeechSegmenter tuning, passed through to Segmenter().
    "vad_engine": "smn",
    "detect_gender": False,
}

# Span labels that mean "a person speaking, of this gender". Only produced
# when detect_gender is on; with it off every speech span is just "speech"
# and the gender fields are left off the record entirely (absent, not
# zero -- a 0.0 would read as "nobody spoke" rather than "not measured").
_GENDER_LABELS = {"male": "male_speech_s", "female": "female_speech_s"}

STAGE_NAME = "stage5_speech_music"

# Dropped-log reason keyed by whichever non-speech label ate the most time
# in a dropped clip, for stage10 spot-check diagnostics.
_NON_SPEECH_REASON_BY_LABEL = {"music": "music_only", "noise": "noise_only", "noEnergy": "silence_only"}


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def classify_speech_ratio(spans: List[Tuple[str, float, float]]) -> Tuple[float, Dict[str, float]]:
    """Reduce inaSpeechSegmenter's (label, start_s, end_s) spans into a
    speech_ratio (speech duration / total analyzed duration) plus a
    per-label duration breakdown, for scoring and diagnostics.

    Returns (0.0, {}) for an empty span list (e.g. a zero-duration clip).
    """
    durations: Dict[str, float] = {}
    for label, start_s, end_s in spans:
        durations[label] = durations.get(label, 0.0) + max(0.0, end_s - start_s)

    total = sum(durations.values())
    if total <= 0:
        return 0.0, durations

    speech_s = sum(d for label, d in durations.items() if label in SPEECH_LABELS)
    return speech_s / total, durations


def label_ratios(durations: Dict[str, float], labels: Dict[str, str]) -> Dict[str, float]:
    """`{label: seconds}` -> `{output_key: fraction of analyzed duration}`.

    Same denominator as `classify_speech_ratio`, so speech/music/noise
    ratios sum to 1 (minus no-energy) and can be compared to each other.
    A label the segmenter never emitted is reported as 0.0, which is the
    honest answer: it was looked for and wasn't there.
    """
    total = sum(durations.values())
    if total <= 0:
        return {}
    return {key: round(durations.get(label, 0.0) / total, 4) for label, key in labels.items()}


def gender_durations(durations: Dict[str, float]) -> Dict[str, float]:
    """Seconds of male and female speech, or `{}` if gender wasn't detected.

    Absent rather than zeroed when `detect_gender` is off, so stage 10 can
    tell "this run didn't measure gender" (inherit the source row's value)
    from "this clip has no female speech in it" (a real measurement).
    """
    if not any(label in durations for label in _GENDER_LABELS):
        return {}
    return {key: round(durations.get(label, 0.0), 3) for label, key in _GENDER_LABELS.items()}


def _dominant_non_speech_reason(durations: Dict[str, float]) -> str:
    """Pick a dropped-log reason from whichever non-speech label ate the
    most time in the clip. Falls back to "insufficient_speech" if there's
    no single dominant non-speech label (or no spans at all)."""
    non_speech = {label: d for label, d in durations.items() if label not in SPEECH_LABELS}
    if not non_speech:
        return "insufficient_speech"
    dominant = max(non_speech, key=non_speech.get)
    return _NON_SPEECH_REASON_BY_LABEL.get(dominant, "insufficient_speech")


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    segmenter_backend: Optional[SpeechMusicBackend] = None,
) -> Dict[str, int]:
    """Run speech/music/noise classification over every stage4 manifest entry.

    Writes the stage5 manifest and dropped-log jsonl files (both always
    (re)written). This stage never writes audio -- `dry_run` only suppresses
    the extra "would keep" log line, since there's no file write to skip.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    min_speech_ratio = float(config["min_speech_ratio"])

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)

    if segmenter_backend is None:
        segmenter_backend = InaSpeechMusicBackend(
            vad_engine=config["vad_engine"], detect_gender=config["detect_gender"]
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

            try:
                # Thread-safe TensorFlow inference
                spans = segmenter_backend.segment(src)
            except Exception as exc:
                with lock:
                    import traceback
                    with open("data/logs/debug_traceback.txt", "a") as dbgf:
                        dbgf.write(f"Failed {src}:\n")
                        traceback.print_exc(file=dbgf)
                    log_dropped(str(src), "segmentation_failed")
                    dropped += 1
                    logger.warning("speech/music segmentation failed for %s: %s", src, exc)
                return

            speech_ratio, durations = classify_speech_ratio(spans)

            if speech_ratio < min_speech_ratio:
                reason = _dominant_non_speech_reason(durations)
                with lock:
                    log_dropped(
                        str(src),
                        reason,
                        speech_ratio=round(speech_ratio, 4),
                        durations={label: round(d, 3) for label, d in durations.items()},
                    )
                    dropped += 1
                return

            out_record = dict(record)
            out_record["speech_ratio"] = round(speech_ratio, 4)
            out_record.update(label_ratios(durations, {"music": "music_ratio", "noise": "noise_ratio"}))
            out_record.update(gender_durations(durations))
            
            with lock:
                manifest_f.write(json.dumps(out_record) + "\n")
                passed += 1

            if dry_run:
                logger.info("[dry-run] would keep %s (speech_ratio=%.2f)", src, speech_ratio)

        workers = config.get("workers", 5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_single_record, record) for record in records]
            for future in concurrent.futures.as_completed(futures):
                future.result()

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
    parser = argparse.ArgumentParser(description="Stage 5: speech vs music/noise")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage4 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage5.yaml"), help="Path to stage5 YAML config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log classification decisions without the extra 'would keep' detail"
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
