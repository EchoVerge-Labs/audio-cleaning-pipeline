"""Stage 1: video-level dedup.

Lists audio files in a Google Drive folder, parses upload_date/title/channel
out of each filename, and collapses reuploads of the same video (identical
normalized channel+title) down to a single kept copy -- a cheap pass that
runs before any per-file audio processing, so compute isn't wasted
decoding/VAD-ing/etc. the same video twice. Deduplicated survivors are
downloaded to a local output directory; duplicates, unparseable filenames,
and download failures are logged, never downloaded (or, for duplicates,
never re-downloaded).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .drive_client import DriveClient, DriveError, GoogleDriveClient, extract_folder_id
from .filename_parsing import FilenameParseError, compute_source_video_id, parse_filename

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "drive_folder_url": "",
    "credentials_path": "secrets/drive_client_secret.json",
    "token_path": "secrets/drive_token.json",
    "scopes": ["https://www.googleapis.com/auth/drive.readonly"],
    "recursive": True,
    "audio_extensions": [".wav", ".mp3", ".m4a", ".opus"],
    "default_license": None,
    "output_dir": "data/raw/stage1",
    "manifest_path": "data/manifests/stage1_manifest.jsonl",
    "dropped_log_path": "data/logs/stage1_dropped.jsonl",
}

STAGE_NAME = "stage1_dedup_video"


def _log_dropped(dropped_f, drive_file_id: str, name: str, reason: str, **extra: Any) -> None:
    record = {"drive_file_id": drive_file_id, "name": name, "reason": reason, "stage": STAGE_NAME, **extra}
    dropped_f.write(json.dumps(record) + "\n")


def process(config: Dict[str, Any], dry_run: bool = False, drive_client: Optional[DriveClient] = None) -> Dict[str, int]:
    """Run video-level dedup against every audio file in the configured Drive folder.

    Writes the manifest and dropped-log jsonl files (both always
    (re)written). Deduplicated survivors are downloaded into `output_dir`
    unless `dry_run` is True, in which case the download is skipped but
    still logged. If a survivor's download fails, it's logged and the next
    file sharing its channel+title key (if any) is tried in its place.
    Survivors are named `{drive_file_id}{ext}`: the Drive id is the
    `source_video_id`, the channel+title hash only decides reuploads.
    """
    manifest_path = Path(config["manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    output_dir = Path(config["output_dir"])
    extensions = config["audio_extensions"]
    recursive = bool(config["recursive"])
    default_license = config.get("default_license")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    if drive_client is None:
        drive_client = GoogleDriveClient(
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )

    folder_id = extract_folder_id(config["drive_folder_url"])
    files: List = drive_client.list_audio_files(folder_id, extensions, recursive)

    passed = 0
    dropped = 0

    with manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:
        import concurrent.futures
        import threading
        lock = threading.Lock()

        def _log_dropped(file_id: str, file_name: str, reason: str, **extra: Any) -> None:
            # We assume the caller holds `lock`
            dropped_f.write(
                json.dumps(
                    {"drive_file_id": file_id, "file_name": file_name, "reason": reason, "stage": STAGE_NAME, **extra}
                )
                + "\n"
            )

        # Group reuploads by channel+title key *before* downloading, in
        # listing order. Deciding survivors up front (rather than racing
        # threads through a shared `seen` dict) means a duplicate is never
        # downloaded at all, and the kept copy is always the first listed
        # one that downloads successfully.
        groups: Dict[str, List[Any]] = {}
        for drive_file in files:
            try:
                parsed = parse_filename(drive_file.name)
            except FilenameParseError as exc:
                _log_dropped(drive_file.id, drive_file.name, "unparseable_filename")
                dropped += 1
                logger.warning("unparseable filename %s: %s", drive_file.name, exc)
                continue
            dedup_key = compute_source_video_id(parsed.channel, parsed.title)
            groups.setdefault(dedup_key, []).append((drive_file, parsed))

        def process_group(candidates: List[Any]) -> None:
            nonlocal passed, dropped

            for i, (drive_file, parsed) in enumerate(candidates):
                # File identity is the Drive file id, which -- unlike the
                # channel+title key -- can't collide for two different videos.
                source_video_id = drive_file.id
                suffix = Path(drive_file.name).suffix.lower()
                dest = output_dir / f"{source_video_id}{suffix}"

                if dry_run:
                    logger.info("[dry-run] would download %s -> %s", drive_file.name, dest)
                else:
                    try:
                        drive_client.download_file(drive_file.id, dest)
                    except DriveError as exc:
                        with lock:
                            _log_dropped(drive_file.id, drive_file.name, "download_failed")
                            dropped += 1
                            logger.warning("download failed for %s: %s", drive_file.name, exc)
                        continue  # fall back to the next copy of the same video
                    dest = dest.resolve()

                record = {
                    "local_path": str(dest),
                    "source_video_id": source_video_id,
                    "channel": parsed.channel,
                    "title": parsed.title,
                    "upload_date": parsed.upload_date,
                    "license": default_license,
                    "drive_file_id": drive_file.id,
                }
                with lock:
                    manifest_f.write(json.dumps(record) + "\n")
                    passed += 1
                    for dup_file, _ in candidates[i + 1 :]:
                        _log_dropped(dup_file.id, dup_file.name, "duplicate_video", duplicate_of=drive_file.name)
                        dropped += 1
                return

        workers = config.get("workers", 5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_group, candidates) for candidates in groups.values()]
            for future in concurrent.futures.as_completed(futures):
                future.result()


    logger.info("%s: %d passed, %d dropped, %d total", STAGE_NAME, passed, dropped, len(files))
    return {"passed": passed, "dropped": dropped, "total": len(files)}


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1: video-level dedup")
    parser.add_argument(
        "--drive-folder-url", type=str, default=None, help="Override drive_folder_url from config"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage1.yaml"), help="Path to stage1 YAML config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Log what would be downloaded without downloading"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    if args.drive_folder_url is not None:
        config["drive_folder_url"] = args.drive_folder_url

    if not config["drive_folder_url"]:
        raise SystemExit("drive_folder_url must be set via --drive-folder-url or config")

    summary = process(config, dry_run=args.dry_run)
    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
