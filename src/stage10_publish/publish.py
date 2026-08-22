"""Stage 10: publish + sheet writeback.

The back door that closes the loop stage 0 opened. Reads the stage 9
manifest, groups the surviving clips back by the source video they came
from, uploads each group into
`Pre Processed Data/<Language>/<Genre>/<video>/` in Drive, then ticks
that video's `preprocess_check` box and writes the resulting folder link
into `preprocess_drive_link` on its sheet row.

Language and genre aren't recomputed here -- they're read off the clip
records, where stage 0 stamped them from the sheet and stages 2-9 carried
them forward untouched. A clip that reaches this stage without them (a
zip-input run, or a stage 2 run with no `upstream_manifest_path`) is
logged and skipped rather than guessed at, since the whole point of the
folder tree is that a clip's language and genre are known, not inferred.

Two ordering rules matter and are deliberate:

- the sheet row is only ticked *after* every clip for it uploaded
  successfully, so a half-uploaded video stays visibly pending and gets
  picked up again on the next run rather than being marked done with
  clips missing;
- uploads skip clip names already present in the target folder, so a rerun
  after a partial failure resumes instead of duplicating what landed.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.integrations.drive_store import (
    DriveError,
    DriveItem,
    DriveStore,
    GoogleDriveStore,
    ensure_folder_path,
    folder_url,
    match_folder,
    resolve_folder_path,
    safe_filename,
)
from src.compat import prefer_ipv4
from src.integrations.google_auth import DEFAULT_SCOPES, GoogleAuthError
from src.integrations.sheets_client import (
    GoogleSheetsClient,
    SheetsClient,
    SheetsError,
    resolve_columns,
)
from src.stage0_sheet_intake.sheet_intake import DEFAULT_COLUMNS

logger = logging.getLogger(__name__)

STAGE_NAME = "stage10_publish"

# The two columns this stage writes. Reading is by header name (see
# sheets_client), so inserting or reordering columns in the sheet doesn't
# break the writeback.
WRITEBACK_COLUMNS = ("preprocess_check", "preprocess_drive_link")

DEFAULT_CONFIG: Dict[str, Any] = {
    "manifest_path": "data/manifests/stage9_manifest.jsonl",
    "output_manifest_path": "data/manifests/stage10_manifest.jsonl",
    "dropped_log_path": "data/logs/stage10_dropped.jsonl",
    "spreadsheet_id": "",
    "credentials_path": "secrets/drive_client_secret.json",
    "token_path": "secrets/drive_token.json",
    "scopes": list(DEFAULT_SCOPES),
    "columns": dict(DEFAULT_COLUMNS),
    "drive_root_folder_id": "",
    "preprocessed_root_folder_name": "Pre Processed Data",
    "create_missing_language_folders": False,
    "create_missing_genre_folders": False,
    "clip_folder_name_template": "{raw_stem}",
    "upload_metadata_sidecar": True,
    "metadata_filename": "clips.jsonl",
    # Where the sidecar is staged locally before upload -- kept out of the
    # stage 4 clip directory so it never gets globbed as pipeline output.
    "sidecar_dir": "data/processed/stage10_sidecars",
    "skip_existing_uploads": True,
    "update_sheet": True,
    "done_value": True,
    "prefer_ipv4": True,
}


class PublishError(Exception):
    """Raised for configuration problems that make the whole stage unrunnable."""


class GroupError(Exception):
    """One video's group can't be published -- drop it, keep going."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


@dataclass
class ClipGroup:
    """Every stage 9 clip belonging to one source video, plus its sheet origin."""

    source_video_id: str
    language: str
    genre: str
    raw_stem: str
    sheet_tab: str
    sheet_row: Optional[int]
    genre_folder_id: str = ""
    records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def clip_paths(self) -> List[Path]:
        return [Path(record["local_path"]) for record in self.records]


def read_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def group_clips(records: List[Dict[str, Any]]) -> "OrderedDict[str, ClipGroup]":
    """Group stage 9 clip records by source video, preserving manifest order.

    Keyed on `source_video_id` when present, falling back to the parent
    file's path -- so a run whose metadata got lost still groups clips by
    the file they were cut from, and fails later with a clear
    `missing_sheet_metadata` reason instead of collapsing every clip in
    the corpus into one group.
    """
    groups: "OrderedDict[str, ClipGroup]" = OrderedDict()
    for record in records:
        key = str(
            record.get("source_video_id")
            or record.get("parent_local_path")
            or record.get("local_path", "")
        )
        group = groups.get(key)
        if group is None:
            source_video_id = str(record.get("source_video_id") or "")
            raw_stem = str(record.get("raw_stem") or "")
            if not raw_stem:
                parent = record.get("parent_local_path") or record.get("local_path", "")
                raw_stem = Path(str(parent)).stem
            sheet_row = record.get("sheet_row")
            group = ClipGroup(
                source_video_id=source_video_id,
                language=str(record.get("language") or ""),
                genre=str(record.get("genre") or ""),
                raw_stem=raw_stem,
                sheet_tab=str(record.get("sheet_tab") or ""),
                sheet_row=int(sheet_row) if sheet_row not in (None, "") else None,
                genre_folder_id=str(record.get("genre_folder_id") or ""),
            )
            groups[key] = group
        group.records.append(record)
    return groups


def clip_folder_name(group: ClipGroup, template: str) -> str:
    """Name of the per-video folder the clips land in.

    Defaults to the scraped filename's stem, which is far easier to match
    back to a sheet row by eye than the 16-hex `source_video_id`; the id
    is the fallback and is always available as a template field.
    """
    rendered = template.format(
        raw_stem=group.raw_stem or group.source_video_id,
        source_video_id=group.source_video_id or group.raw_stem,
        language=group.language,
        genre=group.genre,
    )
    return safe_filename(rendered, fallback=group.source_video_id or "clips")


def resolve_target_folder(store: DriveStore, group: ClipGroup, config: Dict[str, Any]) -> DriveItem:
    """Find (or create) `Pre Processed Data/<Language>/<Genre>/<video>/`.

    The language and genre levels are looked up, not created, unless the
    config opts in -- a typo'd genre should surface as an error, not
    quietly add a folder to the corpus tree. The per-video level is always
    created, since that's this stage's own output.
    """
    root_id = config.get("drive_root_folder_id") or ""
    if not root_id:
        raise PublishError("drive_root_folder_id must be set in configs/stage10.yaml")

    preprocessed_root = str(config["preprocessed_root_folder_name"])

    # Stage 0 already resolved the genre folder for this video and put its
    # id on every record, so the common path costs no Drive lookups at all.
    genre_folder_id = group.genre_folder_id
    if not genre_folder_id:
        if not group.language or not group.genre:
            raise GroupError(
                "missing_sheet_metadata",
                "clip records carry no language/genre -- this run didn't come through stage 0 "
                "(or stage 2 ran without upstream_manifest_path set)",
            )

        language_folder = (
            ensure_folder_path(store, root_id, [preprocessed_root, group.language], create=True)
            if config.get("create_missing_language_folders")
            else resolve_folder_path(store, root_id, [preprocessed_root, group.language])
        )
        if language_folder is None:
            raise GroupError(
                "missing_language_folder", f"{preprocessed_root}/{group.language} doesn't exist in Drive"
            )

        genre_folder = match_folder(store.list_children(language_folder.id), group.genre)
        if genre_folder is None:
            if not config.get("create_missing_genre_folders"):
                raise GroupError(
                    "unknown_genre",
                    f"no {group.genre!r} folder under {preprocessed_root}/{group.language}",
                )
            genre_folder = store.create_folder(group.genre, language_folder.id)
        genre_folder_id = genre_folder.id

    name = clip_folder_name(group, str(config["clip_folder_name_template"]))
    existing = store.find_folder(name, genre_folder_id)
    return existing if existing is not None else store.create_folder(name, genre_folder_id)


def write_sidecar(group: ClipGroup, dest_dir: Path, filename: str) -> Path:
    """Write the group's clip metadata next to the clips, for upload.

    The audio alone loses everything stages 5-9 measured (speech_ratio,
    matrix_language, code_mix, overlap_flag, quality_score). Shipping the
    manifest slice into the same Drive folder keeps each published folder
    self-describing, so the corpus stays usable without the local run dir.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / filename
    with path.open("w", encoding="utf-8") as f:
        for record in group.records:
            payload = dict(record)
            payload["clip_filename"] = Path(record["local_path"]).name
            f.write(json.dumps(payload) + "\n")
    return path


def process(
    manifest_path: Path,
    config: Dict[str, Any],
    dry_run: bool = False,
    drive_store: Optional[DriveStore] = None,
    sheets_client: Optional[SheetsClient] = None,
) -> Dict[str, int]:
    """Upload every stage 9 clip group to Drive and tick its sheet row.

    Writes the output manifest and dropped-log jsonl files (both always
    (re)written). `dry_run` resolves target folders and reports what would
    be uploaded without creating folders, uploading, or touching the
    sheet.
    """
    manifest_path = Path(manifest_path)
    output_manifest_path = Path(config["output_manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    update_sheet = bool(config.get("update_sheet", True)) and not dry_run

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)

    records = read_manifest(manifest_path)
    groups = group_clips(records)
    logger.info("%d clip(s) across %d source video(s)", len(records), len(groups))

    # Same DNS reordering as stage 0 -- see src/compat.py.
    if config.get("prefer_ipv4", True):
        prefer_ipv4()

    if drive_store is None:
        drive_store = GoogleDriveStore(
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )
    if update_sheet and sheets_client is None:
        if not config.get("spreadsheet_id"):
            raise PublishError("update_sheet is on but spreadsheet_id is empty in configs/stage10.yaml")
        sheets_client = GoogleSheetsClient(
            spreadsheet_id=config["spreadsheet_id"],
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )

    columns = {**DEFAULT_COLUMNS, **(config.get("columns") or {})}
    tables: Dict[str, Any] = {}
    passed = 0
    dropped = 0
    uploaded_clips = 0

    with output_manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:

        def log_dropped(group: ClipGroup, reason: str, **extra: Any) -> None:
            dropped_f.write(
                json.dumps(
                    {
                        "source_video_id": group.source_video_id,
                        "sheet_tab": group.sheet_tab,
                        "sheet_row": group.sheet_row,
                        "clip_count": len(group.records),
                        "reason": reason,
                        "stage": STAGE_NAME,
                        **extra,
                    }
                )
                + "\n"
            )

        for group in groups.values():
            try:
                if dry_run:
                    folder = DriveItem(
                        id="<dry-run>",
                        name=clip_folder_name(group, str(config["clip_folder_name_template"])),
                    )
                    logger.info(
                        "[dry-run] would upload %d clip(s) to %s/%s/%s/%s",
                        len(group.records),
                        config["preprocessed_root_folder_name"],
                        group.language,
                        group.genre,
                        folder.name,
                    )
                    group_uploaded = len(group.records)
                else:
                    folder = resolve_target_folder(drive_store, group, config)
                    group_uploaded = _upload_group(drive_store, group, folder, config)
            except (GroupError, DriveError) as exc:
                reason = exc.reason if isinstance(exc, GroupError) else "upload_failed"
                log_dropped(group, reason, detail=str(exc))
                dropped += 1
                logger.warning("group %s dropped (%s): %s", group.source_video_id or group.raw_stem, reason, exc)
                continue

            link = folder.web_view_link or folder_url(folder.id)

            # Only now, with every clip for this video safely in Drive, is
            # the row marked done -- a partial upload must stay pending.
            sheet_updated = False
            if update_sheet and group.sheet_tab and group.sheet_row is not None:
                try:
                    cached = tables.get(group.sheet_tab)
                    if cached is None:
                        table = sheets_client.read_table(group.sheet_tab)
                        # Resolve to the header names as they actually
                        # appear in this tab, so the write lands in the
                        # right column even if it's spelled
                        # "Preprocess Check" there.
                        cached = (table, resolve_columns(table, columns, WRITEBACK_COLUMNS))
                        tables[group.sheet_tab] = cached
                    table, resolved = cached
                    sheets_client.update_row(
                        table,
                        group.sheet_row,
                        {
                            resolved["preprocess_check"]: config.get("done_value", True),
                            resolved["preprocess_drive_link"]: link,
                        },
                    )
                    sheet_updated = True
                except SheetsError as exc:
                    # The clips are in Drive; only the bookkeeping failed.
                    # Logged (not dropped) so the run reports the upload
                    # honestly, and the still-unticked row gets retried.
                    log_dropped(group, "sheet_update_failed", detail=str(exc), drive_folder_url=link)
                    logger.warning("sheet writeback failed for row %s of %r: %s", group.sheet_row, group.sheet_tab, exc)

            manifest_f.write(
                json.dumps(
                    {
                        "source_video_id": group.source_video_id,
                        "language": group.language,
                        "genre": group.genre,
                        "raw_stem": group.raw_stem,
                        "drive_folder_id": folder.id,
                        "drive_folder_url": link,
                        "clips_uploaded": group_uploaded,
                        "clips_total": len(group.records),
                        "sheet_tab": group.sheet_tab,
                        "sheet_row": group.sheet_row,
                        "sheet_updated": sheet_updated,
                    }
                )
                + "\n"
            )
            uploaded_clips += group_uploaded
            passed += 1

    logger.info(
        "%s: %d video(s) published (%d clips), %d dropped, %d total",
        STAGE_NAME,
        passed,
        uploaded_clips,
        dropped,
        len(groups),
    )
    return {
        "passed": passed,
        "dropped": dropped,
        "total": len(groups),
        "clips_uploaded": uploaded_clips,
    }


def _upload_group(store: DriveStore, group: ClipGroup, folder: DriveItem, config: Dict[str, Any]) -> int:
    """Upload every clip (plus the sidecar) into `folder`, returning the count.

    Clip names already present in the folder are skipped when
    `skip_existing_uploads` is on, so rerunning after a partial failure
    resumes rather than uploading a second copy of everything. The sidecar
    is the exception: an existing one is *replaced* in place, so a resumed
    run's metadata describes the folder's full contents instead of leaving
    a stale copy (or a same-named second one -- Drive permits both).
    """
    # Listed unconditionally, not just when skip_existing_uploads is on:
    # the sidecar needs to know whether to replace an existing copy either
    # way, since Drive would otherwise accept a same-named second one.
    existing: Dict[str, str] = {item.name: item.id for item in store.list_children(folder.id)}
    skip_existing = bool(config.get("skip_existing_uploads", True))

    uploaded = 0
    for clip_path in group.clip_paths:
        if not clip_path.exists():
            raise GroupError("missing_clip_file", f"stage 9 manifest points at a missing file: {clip_path}")
        if skip_existing and clip_path.name in existing:
            logger.info("skipping %s, already in Drive folder %s", clip_path.name, folder.id)
            continue
        store.upload_file(clip_path, clip_path.name, folder.id)
        uploaded += 1

    if config.get("upload_metadata_sidecar", True):
        metadata_filename = str(config["metadata_filename"])
        sidecar_dir = Path(config["sidecar_dir"]) / (group.source_video_id or safe_filename(group.raw_stem))
        sidecar = write_sidecar(group, sidecar_dir, metadata_filename)
        existing_id = existing.get(metadata_filename)
        if existing_id:
            store.update_file(sidecar, existing_id)
        else:
            store.upload_file(sidecar, metadata_filename, folder.id)

    return uploaded


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        columns = {**DEFAULT_COLUMNS, **(user_config.pop("columns", None) or {})}
        config.update(user_config)
        config["columns"] = columns
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 10: publish clips to Drive and update the sheet")
    parser.add_argument("--config", type=Path, default=Path("configs/stage10.yaml"), help="Path to stage10 YAML config")
    parser.add_argument("--manifest", type=Path, default=None, help="Override manifest_path (the stage9 manifest)")
    parser.add_argument("--spreadsheet-id", type=str, default=None, help="Override spreadsheet_id from config")
    parser.add_argument(
        "--no-sheet-update",
        action="store_true",
        help="Upload to Drive but leave the spreadsheet untouched",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report what would be uploaded without uploading or touching the sheet"
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    if args.spreadsheet_id is not None:
        config["spreadsheet_id"] = args.spreadsheet_id
    if args.no_sheet_update:
        config["update_sheet"] = False

    manifest_path = args.manifest if args.manifest is not None else Path(config["manifest_path"])

    try:
        summary = process(manifest_path, config, dry_run=args.dry_run)
    except (PublishError, SheetsError, DriveError, GoogleAuthError) as exc:
        raise SystemExit(str(exc)) from exc

    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
