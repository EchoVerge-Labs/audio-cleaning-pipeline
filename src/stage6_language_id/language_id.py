"""Stage 6: language tagging.

Reads the stage5 manifest and runs a VoxLingua107 (SpeechBrain) language
classifier over each clip. This is a TAGGING step, not a filter -- a clip
whose matrix (dominant) language is Sinhala or Tamil is always kept and
annotated with `matrix_language`/`code_mix`/`embedded_languages`, no matter
how much other-language speech is mixed in. Code-switching with English (or
any other language) is normal usage in this corpus and must stay in,
correctly labeled -- see CLAUDE.md.

When the clip's language is known from the sheet (stage 0 stamps
`language`, e.g. "Sinhala"), that is the prior and the classifier only has
to *disagree strongly* to drop a clip -- see `tag_with_expected`:

- expected language on top, confidently -> kept, `langid_status: confident`
- anything ambiguous (expected language low-confidence, a closely related
  language on top, the expected language holding real probability behind
  some other winner, the other target language on top) -> kept with
  `matrix_language` from the sheet, `langid_status: review` and a
  `langid_review_reason`, and also listed in the review manifest
- a non-confusable, non-target language on top with high confidence *and*
  next to no probability on the expected language -> dropped as
  `off_target_language` (pure English, say)

VoxLingua107 is weak on Sinhala (it reaches for Hindi) and confuses Tamil
with Malayalam, so treating its top-1 guess as ground truth dropped large
amounts of valid audio. Clips with no sheet language (zip/Drive runs) keep
the original top-1 rule in `tag_from_scores`.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.device import is_device_failure, resolve_device

from .langid_backend import LanguageIdBackend, VoxLingua107Backend

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage5_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage6_manifest.jsonl",
    "dropped_log_path": "data/logs/stage6_dropped.jsonl",
    # Matrix languages this corpus targets -- VoxLingua107 language codes.
    "target_languages": ["si", "ta"],
    # Minimum top-1 probability for the classifier's guess to be trusted at
    # all; below this the clip is dropped as undetermined rather than
    # mistagged.
    "min_confidence": 0.5,
    # A secondary language counts as "embedded" (and sets code_mix=true) if
    # its probability is at least this fraction of the matrix language's.
    "embedded_language_ratio": 0.25,
    # How many top language predictions the backend returns per clip.
    "top_k": 5,
    # Sheet language (stage 0's `language`, matched case-insensitively) ->
    # the VoxLingua107 code it should be detected as. A record whose
    # language isn't listed falls back to the plain top-1 rule.
    "language_codes": {"sinhala": "si", "tamil": "ta"},
    # The expected language "holds meaningful probability" at or above this.
    "expected_language_min_prob": 0.05,
    # A non-target language must win with at least this probability (and
    # the expected language be under expected_language_min_prob) to drop.
    "off_target_min_confidence": 0.8,
    # Languages the classifier mistakes each target for. Winning with one
    # of these is a review flag, never a drop, and they're never reported
    # as embedded (code-mixed) languages.
    "confusable_languages": {
        "si": ["hi", "mr", "ne", "bn", "pa", "gu", "ur", "sa", "as"],
        "ta": ["ml", "kn", "te"],
    },
    # Kept-but-flagged clips are also written here for the stage 10
    # spot-check. null = don't write one.
    "review_manifest_path": "data/manifests/stage6_review.jsonl",
    # VoxLingua107 SpeechBrain model source + local cache dir.
    "model_source": "speechbrain/lang-id-voxlingua107-ecapa",
    "model_savedir": "pretrained_models/lang-id-voxlingua107-ecapa",
    # Torch device for the model: "auto" (GPU when this box has one, else
    # CPU), "cpu", or "cuda"/"cuda:N" to pin one explicitly.
    "device": "auto",
}

STAGE_NAME = "stage6_language_id"


def _read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Module-level variables for the worker process to hold its PyTorch backend instance
_worker_langid_backend: Optional[LanguageIdBackend] = None
_worker_config: Dict[str, Any] = {}
_worker_dry_run: bool = False

def _init_worker(config: Dict[str, Any], dry_run: bool) -> None:
    """Initialize the global langid backend for this worker process."""
    global _worker_langid_backend, _worker_config, _worker_dry_run
    _worker_config = config
    _worker_dry_run = dry_run
    
    # Initialize the model on this specific process
    _worker_langid_backend = VoxLingua107Backend(
        source=config["model_source"],
        savedir=config["model_savedir"],
        device=resolve_device(config.get("device")),
    )

def _process_single_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single record. Returns a dict with results to be handled by the main process."""
    global _worker_langid_backend, _worker_config, _worker_dry_run
    src = Path(record["local_path"])
    
    target_languages = set(_worker_config["target_languages"])
    min_confidence = float(_worker_config["min_confidence"])
    embedded_language_ratio = float(_worker_config["embedded_language_ratio"])
    top_k = int(_worker_config["top_k"])
    expected = expected_language_code(record, _worker_config)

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
        if _worker_langid_backend is None:
            raise RuntimeError("LangID backend not initialized in worker")
        if expected:
            scores = _worker_langid_backend.classify(src, top_k=top_k, include=[expected])
        else:
            scores = _worker_langid_backend.classify(src, top_k=top_k)
    except Exception as exc:
        if is_device_failure(exc):
            raise
        result["dropped"].append({"local_path": str(src), "reason": "classification_failed"})
        import traceback
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        return result

    if expected:
        tags, reason = tag_with_expected(
            scores,
            expected,
            target_languages,
            min_confidence,
            embedded_language_ratio,
            float(_worker_config["expected_language_min_prob"]),
            float(_worker_config["off_target_min_confidence"]),
            (_worker_config.get("confusable_languages") or {}).get(expected, []),
        )
    else:
        tags, reason = tag_from_scores(scores, target_languages, min_confidence, embedded_language_ratio)

    if tags is None:
        top_lang, top_prob = scores[0] if scores else (None, None)
        drop_event = {
            "local_path": str(src),
            "reason": reason,
            "detected_language": top_lang,
            "confidence": round(top_prob, 4) if top_prob is not None else None,
        }
        if expected:
            drop_event["expected_language"] = expected
            drop_event["expected_language_prob"] = round(dict(scores).get(expected, 0.0), 4)
        result["dropped"].append(drop_event)
        return result

    out_record = dict(record)
    out_record.update(tags)
    
    result["passed_records"].append(out_record)

    if _worker_dry_run:
        result["logs"].append({
            "level": "INFO",
            "msg": f"[dry-run] would keep {src} (matrix_language={tags['matrix_language']} code_mix={tags['code_mix']})"
        })

    return result


def tag_from_scores(
    scores: List[Tuple[str, float]],
    target_languages: set,
    min_confidence: float,
    embedded_language_ratio: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Reduce a backend's ranked (lang, prob) predictions into either
    `(tags, None)` for a clip that should be kept, or `(None, reason)` for
    one that should be dropped -- exactly one of the two is not None.

    `tags` is `{"matrix_language", "code_mix", "embedded_languages"}`. The
    matrix language is always the top-ranked prediction; any other
    prediction whose probability is at least `embedded_language_ratio` of
    the matrix language's counts as an embedded language (this is how
    code-mixing gets tagged, never dropped).
    """
    if not scores:
        return None, "no_language_detected"

    top_lang, top_prob = scores[0]
    if top_prob < min_confidence:
        return None, "low_confidence"
    if top_lang not in target_languages:
        return None, "off_target_language"

    embedded_languages = [
        lang for lang, prob in scores[1:] if lang != top_lang and prob >= embedded_language_ratio * top_prob
    ]
    tags = {
        "matrix_language": top_lang,
        "code_mix": bool(embedded_languages),
        "embedded_languages": embedded_languages,
    }
    return tags, None


def expected_language_code(record: Dict[str, Any], config: Dict[str, Any]) -> Optional[str]:
    """The VoxLingua107 code the sheet says this clip is in, or None.

    Comes from stage 0's `language` ("Sinhala"/"Tamil") -- never from the
    audio. Only codes in `target_languages` count, so a mapping typo can't
    make stage 6 expect a language the corpus doesn't target.
    """
    language = str(record.get("language") or "").strip().lower()
    if not language:
        return None
    codes = {str(k).strip().lower(): v for k, v in (config.get("language_codes") or {}).items()}
    code = codes.get(language)
    if code and code in set(config.get("target_languages") or []):
        return code
    return None


def tag_with_expected(
    scores: List[Tuple[str, float]],
    expected: str,
    target_languages: set,
    min_confidence: float,
    embedded_language_ratio: float,
    expected_min_prob: float,
    off_target_min_confidence: float,
    confusable: Any = (),
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Like `tag_from_scores`, but with the sheet's language as a prior.

    Returns `(tags, None)` to keep or `(None, reason)` to drop. Kept clips
    always get `matrix_language = expected` -- the sheet is the source of
    truth for which corpus a clip belongs to -- plus `langid_status`
    (`confident`/`review`), `langid_review_reason`, and the raw classifier
    evidence for audit. Only strong, unambiguous evidence of another
    language drops a clip; everything else is kept and flagged.
    """
    if not scores:
        return None, "no_language_detected"

    confusable = set(confusable or ())
    probs: Dict[str, float] = {}
    for lang, prob in scores:
        probs.setdefault(lang, prob)
    top_lang, top_prob = scores[0]
    expected_prob = probs.get(expected, 0.0)

    if (
        top_lang not in target_languages
        and top_lang not in confusable
        and top_prob >= off_target_min_confidence
        and expected_prob < expected_min_prob
    ):
        return None, "off_target_language"

    review_reason: Optional[str]
    if top_lang == expected:
        review_reason = None if top_prob >= min_confidence else "low_confidence"
    elif top_lang in target_languages:
        review_reason = "other_target_language"
    elif top_lang in confusable:
        review_reason = "confusable_language"
    elif expected_prob >= expected_min_prob:
        review_reason = "expected_language_secondary"
    elif top_prob < min_confidence:
        review_reason = "low_confidence"
    else:
        review_reason = "weak_off_target"

    # Embedded = genuinely mixed-in languages. A confusable language is the
    # classifier misreading the expected one, not code-switching, so it
    # never counts -- otherwise Tamil clips would be tagged "Tamil +
    # Malayalam" wholesale.
    embedded_languages = [
        lang
        for lang, prob in scores
        if lang != expected and lang not in confusable and prob >= embedded_language_ratio * top_prob
    ]
    tags = {
        "matrix_language": expected,
        "code_mix": bool(embedded_languages),
        "embedded_languages": embedded_languages,
        "langid_status": "confident" if review_reason is None else "review",
        "langid_review_reason": review_reason,
        "detected_language": top_lang,
        "detected_confidence": round(top_prob, 4),
        "expected_language_prob": round(expected_prob, 4),
        "langid_top": [[lang, round(prob, 4)] for lang, prob in scores[:3]],
    }
    return tags, None


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    langid_backend: Optional[LanguageIdBackend] = None,
) -> Dict[str, int]:
    """Run language classification over every stage5 manifest entry.

    Writes the stage6 manifest and dropped-log jsonl files (both always
    (re)written). This stage never writes audio -- `dry_run` only suppresses
    the extra "would keep" log line, since there's no file write to skip.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    target_languages = set(config["target_languages"])
    min_confidence = float(config["min_confidence"])
    embedded_language_ratio = float(config["embedded_language_ratio"])
    top_k = int(config["top_k"])

    review_manifest_path = Path(config["review_manifest_path"]) if config.get("review_manifest_path") else None

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)
    if review_manifest_path is not None:
        review_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    records = _read_manifest(manifest_path)
    passed = 0
    dropped = 0
    review = 0

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f, (
        review_manifest_path.open("w", encoding="utf-8") if review_manifest_path is not None else nullcontext()
    ) as review_f:
        def handle_result(result: Dict[str, Any]) -> None:
            nonlocal passed, dropped, review

            for drop_event in result.get("dropped", []):
                drop_event["stage"] = STAGE_NAME
                dropped_f.write(json.dumps(drop_event) + "\n")
                dropped += 1

            if "error" in result:
                if "traceback" in result:
                    with (dropped_log_path.parent / "debug_traceback.txt").open("a", encoding="utf-8") as dbgf:
                        dbgf.write(f"Failed {result['record']['local_path']}:\n{result['traceback']}\n")
                logger.warning("language classification failed for %s: %s", result["record"]["local_path"], result["error"])

            for log in result.get("logs", []):
                if log["level"] == "INFO":
                    logger.info(log["msg"])
                elif log["level"] == "WARNING":
                    logger.warning(log["msg"])

            for out_record in result.get("passed_records", []):
                manifest_f.write(json.dumps(out_record) + "\n")
                passed += 1
                # Flagged clips stay in the corpus (tag, don't drop); the
                # review manifest is just the spot-check list.
                if out_record.get("langid_status") == "review":
                    review += 1
                    if review_f is not None:
                        review_f.write(json.dumps(out_record) + "\n")

        if langid_backend is not None:
            global _worker_langid_backend, _worker_config, _worker_dry_run
            _worker_langid_backend = langid_backend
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
                try:
                    for future in concurrent.futures.as_completed(futures):
                        handle_result(future.result())
                except BaseException:
                    # A dead GPU context fails every later clip too: stop now
                    # instead of working through the rest of the queue.
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise


    logger.info(
        "%s: %d passed (%d flagged for review), %d dropped, %d total",
        STAGE_NAME, passed, review, dropped, len(records),
    )
    return {"passed": passed, "dropped": dropped, "total": passed + dropped, "review": review}


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 6: language tagging")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Path to stage5 manifest (overrides config manifest_path)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage6.yaml"), help="Path to stage6 YAML config"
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
