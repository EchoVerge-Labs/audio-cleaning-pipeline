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
  successfully *and* every clip's row landed in the Pre-Processed tab, so
  a half-published video stays visibly pending and gets picked up again on
  the next run rather than being marked done with clips missing;
- uploads skip clip names already present in the target folder, and clip
  rows skip keys already present in the Pre-Processed tab, so a rerun
  after a partial failure resumes instead of duplicating what landed.

The writeback has two halves, because one video becomes many clips. On the
`YouTube-<Language>` row -- one row per *video* -- only `preprocess_check`
is ticked. The per-*clip* detail goes to `Pre-Processed-<Language>`, one
appended row per clip, mirroring the source row's descriptive columns and
overriding the ones this run actually measured (see `clip_rows.py`).
`preprocess_drive_link` is written only if that column still exists on the
source tab: it was removed from `YouTube-Sinhala` once the clip rows
started carrying per-clip Drive links, and a stage that hard-required it
would fail the whole tab over a column nobody needs any more.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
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
from src.stage10_publish.clip_rows import (
    DEFAULT_CLIP_COLUMNS,
    DEFAULT_CLIP_DERIVED,
    DEFAULT_CLIP_FALLBACK,
    DEFAULT_CLIP_INHERITED,
    DEFAULT_CLIP_ROW_KEY,
    DEFAULT_LANGUAGE_CODE_NAMES,
    build_clip_row,
    existing_row_keys,
    new_rows,
    row_keys,
    resolve_clip_tab,
)
from src.compat import prefer_ipv4
from src.integrations.google_auth import DEFAULT_SCOPES, GoogleAuthError
from src.integrations.sheets_client import (
    GoogleSheetsClient,
    SheetRow,
    SheetTable,
    SheetsClient,
    SheetsError,
    resolve_columns,
)
from src.stage0_sheet_intake.sheet_intake import DEFAULT_COLUMNS

logger = logging.getLogger(__name__)

STAGE_NAME = "stage10_publish"

# The columns this stage writes on the source (YouTube-*) row. Reading is
# by header name (see sheets_client), so inserting or reordering columns
# in the sheet doesn't break the writeback.
#
# Only `preprocess_check` is required: `preprocess_drive_link` is written
# when the tab still has that column and skipped when it doesn't. The
# per-clip Drive links live on the Pre-Processed-* rows now, so the source
# tabs are free to drop it -- YouTube-Sinhala already has.
WRITEBACK_REQUIRED = ("preprocess_check",)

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
    "clip_folder_name_template": "{raw_stem}_{short_id}",
    "upload_metadata_sidecar": True,
    "metadata_filename": "clips.jsonl",
    # Where the sidecar is staged locally before upload -- kept out of the
    # stage 4 clip directory so it never gets globbed as pipeline output.
    "sidecar_dir": "data/processed/stage10_sidecars",
    "skip_existing_uploads": True,
    "update_sheet": True,
    "done_value": True,
    # -- the per-clip half of the writeback (see clip_rows.py) ---------
    "update_clip_sheet": True,
    # Language -> the tab its clip rows are appended to. A language with
    # no tab here publishes to Drive and ticks its row as usual, and says
    # so in the log -- an unmapped language is a config gap, not a reason
    # to withhold the upload.
    "clip_sheet_tabs": {
        "Sinhala": "Pre-Processed-Sinhala",
        "Tamil": "Pre-Processed-Tamil",
    },
    "clip_columns": dict(DEFAULT_CLIP_COLUMNS),
    "clip_inherited_columns": list(DEFAULT_CLIP_INHERITED),
    "clip_derived_columns": list(DEFAULT_CLIP_DERIVED),
    "clip_fallback_columns": list(DEFAULT_CLIP_FALLBACK),
    "clip_row_key": DEFAULT_CLIP_ROW_KEY,
    "language_code_names": dict(DEFAULT_LANGUAGE_CODE_NAMES),
    # strftime pattern for the clip row's `stored_date`. USER_ENTERED
    # makes Sheets parse this back into a real date, so the column keeps
    # whatever date format it already has. null = leave the cell alone.
    "clip_stored_date_format": "%Y-%m-%d %H:%M:%S",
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


SHORT_ID_LENGTH = 8


def clip_folder_name(group: ClipGroup, template: str) -> str:
    """Name of the per-video folder the clips land in.

    Defaults to the scraped filename's stem plus `{short_id}`, the first
    few characters of the Drive-id `source_video_id`. The stem is what
    makes a folder matchable back to a sheet row by eye, but it isn't
    unique -- two episodes of a show can share a title, and a stem-only
    name would then put both videos' clips in one folder. The suffix is
    what keeps them apart; the full id is available as
    `{source_video_id}`.
    """
    source_video_id = group.source_video_id or group.raw_stem
    rendered = template.format(
        raw_stem=group.raw_stem or group.source_video_id,
        source_video_id=source_video_id,
        short_id=source_video_id[:SHORT_ID_LENGTH],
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


@dataclass
class SourceTab:
    """A `YouTube-*` tab, read once per run and reused by every group in it.

    Two column mappings, resolved against the same table for two different
    jobs: `writeback` finds the cells this stage ticks, `inherit` finds the
    descriptive cells each clip row copies down. They're separate because
    the two tabs are addressed by different logical vocabularies -- the
    source tab has `preprocess_check`, the Pre-Processed tab has
    `duration_minutes`, and neither has the other's.
    """

    table: SheetTable
    writeback: Dict[str, str]
    inherit: Dict[str, str]
    rows: Dict[int, SheetRow]


@dataclass
class ClipTab:
    """A `Pre-Processed-*` tab, plus the row keys already in it.

    `seen` starts as what the tab holds and grows as this run appends, so
    a rerun -- or a second group writing a clip name a first one already
    wrote -- appends only what's genuinely new without re-reading the tab
    between groups.
    """

    table: SheetTable
    resolved: Dict[str, str]
    key_header: str
    seen: set


def load_source_tab(
    sheets_client: SheetsClient,
    cache: Dict[str, SourceTab],
    tab: str,
    columns: Dict[str, str],
    clip_columns: Dict[str, str],
) -> SourceTab:
    """Read (and cache) a source tab, resolving both column mappings on it."""
    cached = cache.get(tab)
    if cached is not None:
        return cached

    table = sheets_client.read_table(tab)
    # Resolve to the header names as they actually appear in this tab, so
    # the write lands in the right column even if it's spelled
    # "Preprocess Check" there. `resolve_columns` drops the optional ones
    # the tab doesn't have rather than failing.
    source_tab = SourceTab(
        table=table,
        writeback=resolve_columns(table, columns, WRITEBACK_REQUIRED),
        inherit=resolve_columns(table, clip_columns, ()),
        rows={row.row_number: row for row in table.rows},
    )
    cache[tab] = source_tab
    return source_tab


def load_clip_tab(
    sheets_client: SheetsClient,
    cache: Dict[str, ClipTab],
    tab: str,
    clip_columns: Dict[str, str],
    key_logical: str,
) -> ClipTab:
    """Read (and cache) a Pre-Processed tab and the clip keys already in it."""
    cached = cache.get(tab)
    if cached is not None:
        return cached

    table = sheets_client.read_table(tab)
    if not table.headers:
        raise SheetsError(
            f"tab {tab!r} has no header row -- stage 10 appends under existing headers "
            f"and won't invent a schema for the corpus"
        )

    resolved = resolve_columns(table, clip_columns, ())
    key_header = resolved.get(key_logical, "")
    if not key_header:
        # Without a key column a rerun can't tell an already-written clip
        # from a new one, so it would duplicate every row. Loud, because
        # the duplicates would be tedious to unpick by hand.
        raise SheetsError(
            f"tab {tab!r} has no {clip_columns.get(key_logical, key_logical)!r} column; "
            f"stage 10 needs it to tell clip rows apart on a rerun"
        )

    clip_tab = ClipTab(
        table=table,
        resolved=resolved,
        key_header=key_header,
        seen=existing_row_keys(table, key_header),
    )
    cache[tab] = clip_tab
    return clip_tab


def append_clip_rows(
    sheets_client: SheetsClient,
    clip_tab: ClipTab,
    group: ClipGroup,
    source_tab: SourceTab,
    uploaded: Dict[str, DriveItem],
    config: Dict[str, Any],
    stored_date: str,
) -> int:
    """Append one Pre-Processed row per clip in `group`, returning the count.

    Runs *before* the source row is ticked: if this raises, the row stays
    pending and the next run finishes the job, appending only the clip
    rows that didn't make it (see `ClipTab.seen`).
    """
    parent_row = source_tab.rows.get(group.sheet_row) if group.sheet_row is not None else None

    rows = [
        build_clip_row(
            record=record,
            parent_row=parent_row,
            clip_resolved=clip_tab.resolved,
            parent_resolved=source_tab.inherit,
            drive_item=uploaded.get(Path(str(record.get("local_path") or "")).name),
            config=config,
            stored_date=stored_date,
        )
        for record in group.records
    ]

    fresh = new_rows(rows, clip_tab.key_header, clip_tab.seen)
    written = sheets_client.append_rows(clip_tab.table, fresh)
    # Committed only now: if the append raised, this run leaves the tab's
    # keys as it found them and the retry re-appends the whole group.
    clip_tab.seen |= row_keys(fresh, clip_tab.key_header)
    return written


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
    clip_columns = {**DEFAULT_CLIP_COLUMNS, **(config.get("clip_columns") or {})}
    clip_sheet_tabs = config.get("clip_sheet_tabs") or {}
    clip_row_key = str(config.get("clip_row_key") or DEFAULT_CLIP_ROW_KEY)
    update_clip_sheet = update_sheet and bool(config.get("update_clip_sheet", True))
    # One timestamp for the whole run, so every clip published together
    # carries the same `stored_date` -- a run is the unit that happened,
    # not the individual append.
    stored_date_format = config.get("clip_stored_date_format")
    stored_date = datetime.now().strftime(str(stored_date_format)) if stored_date_format else ""

    source_tabs: Dict[str, SourceTab] = {}
    clip_tabs: Dict[str, ClipTab] = {}
    passed = 0
    dropped = 0
    uploaded_clips = 0
    clip_rows_written = 0

    with output_manifest_path.open("w", encoding="utf-8", buffering=1) as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8", buffering=1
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
                    uploaded_items: Dict[str, DriveItem] = {}
                else:
                    folder = resolve_target_folder(drive_store, group, config)
                    group_uploaded, uploaded_items = _upload_group(drive_store, group, folder, config)
            except (GroupError, DriveError) as exc:
                reason = exc.reason if isinstance(exc, GroupError) else "upload_failed"
                log_dropped(group, reason, detail=str(exc))
                dropped += 1
                logger.warning("group %s dropped (%s): %s", group.source_video_id or group.raw_stem, reason, exc)
                continue

            link = folder.web_view_link or folder_url(folder.id)

            # Only now, with every clip for this video safely in Drive,
            # does the bookkeeping run: first a Pre-Processed row per
            # clip, then -- and only if that succeeded -- the tick. A
            # partial publish must stay visibly pending.
            sheet_updated = False
            clip_rows_added = 0
            clip_tab_name = ""
            if update_sheet and group.sheet_tab and group.sheet_row is not None:
                try:
                    source_tab = load_source_tab(
                        sheets_client, source_tabs, group.sheet_tab, columns, clip_columns
                    )

                    if update_clip_sheet:
                        clip_tab_name = resolve_clip_tab(group.language, clip_sheet_tabs)
                        if not clip_tab_name:
                            # Not a drop: the clips are published and the
                            # row really is done. An unmapped language is
                            # a config gap to fix, and the log says so.
                            logger.warning(
                                "no clip_sheet_tabs entry for language %r -- clips published, "
                                "but no per-clip rows written",
                                group.language,
                            )
                        else:
                            clip_tab = load_clip_tab(
                                sheets_client, clip_tabs, clip_tab_name, clip_columns, clip_row_key
                            )
                            clip_rows_added = append_clip_rows(
                                sheets_client,
                                clip_tab,
                                group,
                                source_tab,
                                uploaded_items,
                                config,
                                stored_date,
                            )

                    updates: Dict[str, Any] = {
                        source_tab.writeback["preprocess_check"]: config.get("done_value", True)
                    }
                    # Written only while the column still exists; the
                    # per-clip links on the Pre-Processed rows are what
                    # replaced it.
                    link_header = source_tab.writeback.get("preprocess_drive_link")
                    if link_header:
                        updates[link_header] = link

                    sheets_client.update_row(source_tab.table, group.sheet_row, updates)
                    sheet_updated = True
                except SheetsError as exc:
                    # The clips are in Drive; only the bookkeeping failed.
                    # Logged (not dropped) so the run reports the upload
                    # honestly, and the still-unticked row gets retried --
                    # which is also what re-attempts the clip rows.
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
                        "clip_sheet_tab": clip_tab_name,
                        "clip_rows_added": clip_rows_added,
                    }
                )
                + "\n"
            )
            uploaded_clips += group_uploaded
            clip_rows_written += clip_rows_added
            passed += 1

    logger.info(
        "%s: %d video(s) published (%d clips uploaded, %d clip row(s) written), %d dropped, %d total",
        STAGE_NAME,
        passed,
        uploaded_clips,
        clip_rows_written,
        dropped,
        len(groups),
    )
    return {
        "passed": passed,
        "dropped": dropped,
        "total": len(groups),
        "clips_uploaded": uploaded_clips,
        "clip_rows_written": clip_rows_written,
    }


def _upload_group(
    store: DriveStore, group: ClipGroup, folder: DriveItem, config: Dict[str, Any]
) -> tuple[int, Dict[str, DriveItem]]:
    """Upload every clip (plus the sidecar) into `folder`.

    Returns `(newly uploaded count, {clip filename: Drive item})`. The map
    covers *every* clip in the group, skipped ones included, because the
    clip's Drive link goes into its Pre-Processed row whether this run put
    it there or a previous one did.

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
    existing: Dict[str, DriveItem] = {item.name: item for item in store.list_children(folder.id)}
    skip_existing = bool(config.get("skip_existing_uploads", True))

    uploaded = 0
    items: Dict[str, DriveItem] = {}
    import concurrent.futures

    def _upload_single_clip(clip_path: Path) -> tuple[str, DriveItem, bool]:
        if not clip_path.exists():
            raise GroupError("missing_clip_file", f"stage 9 manifest points at a missing file: {clip_path}")
        if skip_existing and clip_path.name in existing:
            logger.info("skipping %s, already in Drive folder %s", clip_path.name, folder.id)
            return clip_path.name, existing[clip_path.name], False
        
        # We catch exceptions in the worker to not crash the whole thread pool silently
        return clip_path.name, store.upload_file(clip_path, clip_path.name, folder.id), True

    # Use a modest number of workers to avoid hammering the Drive API and getting 429 Too Many Requests
    max_workers = config.get("upload_workers", 5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_upload_single_clip, cp): cp for cp in group.clip_paths}
        
        for future in concurrent.futures.as_completed(futures):
            # If any upload fails, this will raise the exception and fail the group (which is correct behavior)
            name, item, was_uploaded = future.result()
            items[name] = item
            if was_uploaded:
                uploaded += 1

    if config.get("upload_metadata_sidecar", True):
        metadata_filename = str(config["metadata_filename"])
        sidecar_dir = Path(config["sidecar_dir"]) / (group.source_video_id or safe_filename(group.raw_stem))
        sidecar = write_sidecar(group, sidecar_dir, metadata_filename)
        existing_sidecar = existing.get(metadata_filename)
        if existing_sidecar is not None:
            store.update_file(sidecar, existing_sidecar.id)
        else:
            store.upload_file(sidecar, metadata_filename, folder.id)

    return uploaded, items


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        # Both column maps are nested: a config that renames one header
        # shouldn't wipe out the defaults for all the others.
        columns = {**DEFAULT_COLUMNS, **(user_config.pop("columns", None) or {})}
        clip_columns = {**DEFAULT_CLIP_COLUMNS, **(user_config.pop("clip_columns", None) or {})}
        config.update(user_config)
        config["columns"] = columns
        config["clip_columns"] = clip_columns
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
