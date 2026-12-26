"""Standalone WorldSpeech intake, processing and reviewed publishing commands."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, load_config
from .intake import inspect_dataset, process
from .pipeline import STAGES, publish_approved, resume_pipeline, run_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["inspect", "intake", "run", "resume", "publish"]
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--language", choices=["si_lk", "ta_lk"])
    parser.add_argument("--target-hours", type=float)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--run-id", help="Existing WorldSpeech run ID to resume")
    parser.add_argument("--restart-from", choices=STAGES, help="With resume, rerun this stage and all later stages")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--no-reuse-cache", action="store_true")
    parser.add_argument("--date-from")
    parser.add_argument("--date-to")
    parser.add_argument("--approved", action="store_true", help="Confirm completed manual spot-check")
    parser.add_argument(
        "--recover-existing",
        action="store_true",
        help="Recover clips already in Drive without downloading each one for checksum comparison",
    )
    parser.add_argument("--reject-id", action="append", default=[])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.restart_from and args.action != "resume":
        parser.error("--restart-from requires resume")
    try:
        if args.action == "resume":
            if bool(args.run_dir) == bool(args.run_id):
                parser.error("resume requires exactly one of --run-id or --run-dir")
            working_dir = (
                load_config(args.config)["paths"]["working_dir"]
                if args.run_id
                else "data/worldspeech/runs"
            )
            result = resume_pipeline(
                args.run_dir or args.run_id, working_dir=working_dir,
                **({"restart_from": args.restart_from} if args.restart_from else {})
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.action == "publish":
            if args.run_dir is None:
                parser.error("publish requires --run-dir")
            result = publish_approved(
                args.run_dir,
                approved=args.approved,
                rejected_ids=args.reject_id,
                recover_existing=args.recover_existing,
            )
            print(json.dumps(result, indent=2))
            return 1 if result["dropped"] else 0
        config = load_config(args.config)
        if args.language:
            config["dataset"]["language_config"] = args.language
        for argument, key in [
            ("target_hours", "target_hours"),
            ("max_records", "max_records"),
            ("seed", "random_seed"),
            ("date_from", "date_from"),
            ("date_to", "date_to"),
        ]:
            value = getattr(args, argument)
            if value is not None:
                config["selection"][key] = value
        if args.cache_dir:
            config["paths"]["cache_dir"] = str(args.cache_dir)
        if args.no_reuse_cache:
            config["reuse_cache"] = False
        if args.action == "inspect":
            result = inspect_dataset(config)
        elif args.action == "intake":
            if args.run_dir is None:
                parser.error("intake requires --run-dir")
            args.run_dir.mkdir(parents=True, exist_ok=False)
            result = {"manifest": str(process(config, args.run_dir))}
        else:
            result = run_pipeline(config, args.run_dir)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        # CLI boundary: optional model, Hub and Google errors should be readable.
        parser.exit(1, f"WorldSpeech: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
