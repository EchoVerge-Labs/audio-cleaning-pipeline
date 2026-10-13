"""Stage 0: sheet intake.

The alternative front door to stage 1. Where stage 1 lists a whole Drive
folder and dedups it, stage 0 reads the tracking spreadsheet that the
scraping pipeline (Data-Pipeline) appends to, picks the rows whose
`preprocess_check` column is still unset, and downloads exactly those raw
files -- so "what still needs cleaning" is answered by the sheet rather
than by diffing folders.

Its real job, though, is carrying each row's **language and genre**
forward. Those two fields decide which
`Pre Processed Data/<Language>/<Genre>/` folder stage 10 uploads the
finished clips into, and they only exist in the sheet -- nothing in the
audio or the filename records them. Stage 0 stamps them onto every
manifest record, stage 2 rejoins them (via its `upstream_manifest_path`),
and stages 3-9 carry them through untouched, so stage 10 knows where each
clip belongs without going back to the sheet.

Rows are validated *before* anything is downloaded: a row with no
language, an unrecognized genre, or a Drive link that doesn't parse is
dropped with a reason rather than costing a download plus a full
VAD/langid/diarization pass that would have nowhere to land.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.integrations.drive_store import (
    DriveError,
    DriveStore,
    GoogleDriveStore,
    extract_file_id,
    match_folder,
    normalize_folder_name,
    resolve_folder_path,
    safe_filename,
)
from src.compat import prefer_ipv4
from src.integrations.google_auth import DEFAULT_SCOPES, GoogleAuthError
from src.integrations.sheets_client import (
    GoogleSheetsClient,
    SheetRow,
    SheetsClient,
    SheetsError,
    cell,
    is_done,
    normalize_header,
    resolve_columns,
)
from src.stage1_dedup_video.filename_parsing import (
    FilenameParseError,
    compute_source_video_id,
    normalize,
    parse_filename,
)

logger = logging.getLogger(__name__)

STAGE_NAME = "stage0_sheet_intake"

# Logical field -> the sheet header it lives under. Overridable in
# configs/stage0.yaml for a sheet that names its columns differently;
# matching is case/punctuation-insensitive either way.
DEFAULT_COLUMNS: Dict[str, str] = {
    "source_url": "source_url",
    "language": "language",
    "genre": "genre",
    "title": "title",
    "channel_name": "channel_name",
    "name_in_drive": "name_in_drive",
    "preprocess_check": "preprocess_check",
    "preprocess_drive_link": "preprocess_drive_link",
}

# Without these two there's no way to know which rows are pending or
# where to record the result, so a tab missing either is an error rather
# than a tab we quietly reprocess in full on every run.
REQUIRED_COLUMNS = ("source_url", "preprocess_check")

DEFAULT_CONFIG: Dict[str, Any] = {
    "spreadsheet_id": "",
    "sheet_tabs": [],  # empty = every grid tab in the spreadsheet
    "credentials_path": "secrets/drive_client_secret.json",
    "token_path": "secrets/drive_token.json",
    "scopes": list(DEFAULT_SCOPES),
    "columns": dict(DEFAULT_COLUMNS),
    "done_values": ["true", "yes", "y", "done", "1", "x", "✓", "✔"],
    "language_aliases": {
        "sinhala": "Sinhala",
        "si": "Sinhala",
        "sin": "Sinhala",
        "singhala": "Sinhala",
        "tamil": "Tamil",
        "ta": "Tamil",
        "tam": "Tamil",
    },
    "tab_language_hints": {},
    "default_language": None,
    "audio_extensions": [".wav", ".mp3", ".m4a", ".opus"],
    "default_license": None,
    "dedup_by_source_video_id": False,
    "max_rows": None,
    # Per-genre row cap: {genre_name: max_rows_for_that_genre}.
    # e.g. {"news": 5, "drama": 2} processes up to 5 news rows and 2 drama
    # rows per run. None (or a missing key for a genre) = no limit for that
    # genre. genre_max_rows takes precedence over max_rows for individual
    # genres; max_rows still acts as an overall emergency cap if set.
    # Genre keys are matched case-insensitively.
    "genre_max_rows": None,
    # None = no genre filter (all genres pass). Set to a list of genre
    # strings (e.g. ["news", "drama"]) to process only those genres.
    # Genre matching is case-insensitive.
    "allowed_genres": None,
    "drive_root_folder_id": "",
    "preprocessed_root_folder_name": "Pre Processed Data",
    "validate_target_folder": True,
    "prefer_ipv4": True,
    "output_dir": "data/raw/stage0",
    "manifest_path": "data/manifests/stage0_manifest.jsonl",
    "dropped_log_path": "data/logs/stage0_dropped.jsonl",
}


class SheetIntakeError(Exception):
    """Raised for configuration problems that make the whole stage unrunnable."""


@dataclass
class WorkItem:
    """One pending sheet row, resolved into everything the run needs."""

    sheet_tab: str
    sheet_row: int
    source_url: str
    drive_file_id: str
    language: str
    genre: str
    title: str
    channel: str
    upload_date: Optional[str]
    source_video_id: str
    raw_name: str
    raw_stem: str
    suffix: str
    dedup_key: str = ""
    genre_folder_id: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


class RowError(Exception):
    """A single row can't be turned into a WorkItem -- drop it, keep going."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


def resolve_language(raw_value: str, tab: str, config: Dict[str, Any]) -> str:
    """Map a row's language cell to a canonical `Sinhala`/`Tamil` folder name.

    Falls back to a per-tab hint (a `YouTube-Tamil` tab implies Tamil) and
    then to `default_language`. Raises rather than guessing when none of
    those apply -- a wrong guess files audio into the wrong language's
    corpus, which is far worse than a skipped row.
    """
    aliases = {normalize_folder_name(k): v for k, v in (config.get("language_aliases") or {}).items()}

    value = normalize_folder_name(raw_value)
    if value:
        resolved = aliases.get(value)
        if resolved is None:
            raise RowError("unknown_language", f"language {raw_value!r} isn't in language_aliases")
        return resolved

    hints = {normalize_folder_name(k): v for k, v in (config.get("tab_language_hints") or {}).items()}
    tab_key = normalize_folder_name(tab)
    for hint_key, hint_value in hints.items():
        if hint_key and hint_key in tab_key:
            return hint_value

    default_language = config.get("default_language")
    if default_language:
        return str(default_language)

    raise RowError("missing_language", "no language cell, tab hint, or default_language")


def _parse_name(raw_name: str, title: str, channel: str) -> tuple[str, str, Optional[str]]:
    """Best-effort (title, channel, upload_date) for a row.

    The sheet's own title/channel columns win when present; otherwise fall
    back to parsing the scraped `{date}_{title}_{channel}` filename, same
    as stage 1 does. The result is display metadata plus the optional
    reupload-dedup key -- never the file identity, which is the Drive id.
    """
    parsed_title = parsed_channel = ""
    upload_date = None
    if raw_name:
        try:
            parsed = parse_filename(raw_name)
            parsed_title, parsed_channel, upload_date = parsed.title, parsed.channel, parsed.upload_date
        except FilenameParseError:
            pass

    return title or parsed_title, channel or parsed_channel, upload_date


def build_work_item(row: SheetRow, resolved: Dict[str, str], config: Dict[str, Any]) -> WorkItem:
    """Turn one pending sheet row into a WorkItem, or raise RowError."""
    source_url = cell(row, resolved, "source_url")
    if not source_url:
        raise RowError("missing_source_url")

    try:
        drive_file_id = extract_file_id(source_url)
    except DriveError as exc:
        raise RowError("bad_source_url", str(exc)) from exc

    language = resolve_language(cell(row, resolved, "language"), row.tab, config)

    genre = cell(row, resolved, "genre")
    if not genre:
        raise RowError("missing_genre")

    raw_name = cell(row, resolved, "name_in_drive")
    title, channel, upload_date = _parse_name(
        raw_name, cell(row, resolved, "title"), cell(row, resolved, "channel_name")
    )

    # The Drive file id is the video's identity: unique per file and
    # stable across runs. Title/channel are display metadata only -- they
    # used to be hashed into the id, but many titles are pure Sinhala or
    # Tamil and different episodes share a title, so unrelated videos
    # collided onto one download path and overwrote each other.
    source_video_id = drive_file_id
    has_title_key = bool(normalize(channel) and normalize(title))
    dedup_key = compute_source_video_id(channel, title) if has_title_key else drive_file_id
    suffix = Path(raw_name).suffix.lower() if raw_name else ""

    return WorkItem(
        sheet_tab=row.tab,
        sheet_row=row.row_number,
        source_url=source_url,
        drive_file_id=drive_file_id,
        language=language,
        genre=genre,
        title=title,
        channel=channel,
        upload_date=upload_date,
        source_video_id=source_video_id,
        raw_name=raw_name,
        raw_stem=Path(raw_name).stem if raw_name else source_video_id,
        suffix=suffix,
        dedup_key=dedup_key,
    )


def resolve_genre_folder(store: DriveStore, item: WorkItem, config: Dict[str, Any]) -> str:
    """Find `<root>/Pre Processed Data/<Language>/<Genre>` and return its id.

    Run before the download so a genre the corpus tree doesn't have (a
    typo, or a genre nobody has created a folder for yet) costs one Drive
    listing instead of a full clean-and-segment pass with nowhere to
    upload the result. Genre names are matched leniently, so a `news` cell
    finds a `News` folder.
    """
    root_id = config.get("drive_root_folder_id") or ""
    if not root_id:
        raise SheetIntakeError(
            "validate_target_folder is on but drive_root_folder_id is empty -- set it in "
            "configs/stage0.yaml, or turn validate_target_folder off"
        )

    language_folder = resolve_folder_path(
        store, root_id, [config["preprocessed_root_folder_name"], item.language]
    )
    if language_folder is None:
        raise RowError(
            "missing_language_folder",
            f"{config['preprocessed_root_folder_name']}/{item.language} doesn't exist in Drive",
        )

    genre_folder = match_folder(store.list_children(language_folder.id), item.genre)
    if genre_folder is None:
        raise RowError(
            "unknown_genre",
            f"no {item.genre!r} folder under "
            f"{config['preprocessed_root_folder_name']}/{item.language}",
        )
    return genre_folder.id


def _select_tabs(sheets_client: SheetsClient, config: Dict[str, Any]) -> List[str]:
    configured = [t for t in (config.get("sheet_tabs") or []) if str(t).strip()]
    if configured:
        return [str(t) for t in configured]
    return sheets_client.list_tabs()


def _pending_rows(
    sheets_client: SheetsClient,
    tabs: List[str],
    config: Dict[str, Any],
    only_rows: Optional[Dict[str, set]] = None,
) -> List[tuple]:
    """(row, resolved_columns) for every row whose preprocess_check is unset."""
    columns = {**DEFAULT_COLUMNS, **(config.get("columns") or {})}
    done_values = config.get("done_values") or []
    pending: List[tuple] = []

    # A tab the caller named explicitly must have the required columns --
    # they asked for it by name, so a missing preprocess_check is a
    # misconfiguration, not a tab to quietly pass over. When scanning
    # *every* tab, though, an unrelated notes/scratch tab is expected, so
    # those are warned about and skipped instead of failing the run.
    tabs_were_named = bool([t for t in (config.get("sheet_tabs") or []) if str(t).strip()])

    for tab in tabs:
        table = sheets_client.read_table(tab)
        if not table.headers:
            logger.info("tab %r is empty, skipping", tab)
            continue
        try:
            resolved = resolve_columns(table, columns, REQUIRED_COLUMNS)
        except SheetsError:
            if tabs_were_named:
                raise
            logger.warning("tab %r has no source_url/preprocess_check columns, skipping", tab)
            continue
        wanted = None if only_rows is None else only_rows.get(tab, set())

        for row in table.rows:
            if wanted is not None and row.row_number not in wanted:
                continue
            if is_done(row.values.get(resolved["preprocess_check"], ""), done_values):
                continue
            if not any(row.values.values()):  # trailing blank row
                continue
            pending.append((row, resolved))

    return pending


def count_pending_rows(config: Dict[str, Any], sheets_client: Optional[SheetsClient] = None) -> int:
    """How many rows are still waiting to be processed, right now.

    A cheap "is there work left" probe -- it reads the tabs and applies the
    same pending test `process()` does, but downloads nothing. Exists for
    the Dagster sensor that drains the sheet batch by batch: the sheet is
    the work queue (stage 10 ticks a row when its clips are published), so
    "should another batch run" is answered by counting unticked rows.

    Lives here rather than in the orchestration package so there's exactly
    one definition of what "pending" means.
    """
    if sheets_client is None:
        sheets_client = GoogleSheetsClient(
            spreadsheet_id=config["spreadsheet_id"],
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )
    return len(_pending_rows(sheets_client, _select_tabs(sheets_client, config), config))


def process(
    config: Dict[str, Any],
    dry_run: bool = False,
    sheets_client: Optional[SheetsClient] = None,
    drive_store: Optional[DriveStore] = None,
    only_rows: Optional[Dict[str, set]] = None,
) -> Dict[str, int]:
    """Download every pending sheet row's raw audio and write the manifest.

    Writes the manifest and dropped-log jsonl files (both always
    (re)written). Downloads land in `output_dir` named
    `{source_video_id}{suffix}` -- identical to stage 1's naming, so
    stage 2 can glob either stage's output without caring which front door
    the run came through. `dry_run` skips the download but still validates
    every row and writes the manifest, so it's a real preflight of the
    sheet, not just a log line.

    `only_rows` ({tab: {row numbers}}) narrows the run to specific sheet
    rows -- what `--row` uses for a single-file test. A `"*"` tab key in
    it means "this row number, in whichever tabs the run covers", and is
    expanded here once the tab list is known.
    """
    if not config.get("spreadsheet_id"):
        raise SheetIntakeError("spreadsheet_id must be set in configs/stage0.yaml or via --spreadsheet-id")

    manifest_path = Path(config["manifest_path"])
    dropped_log_path = Path(config["dropped_log_path"])
    output_dir = Path(config["output_dir"])
    extensions = {e.lower() for e in config["audio_extensions"]}
    validate_target_folder = bool(config.get("validate_target_folder", True))
    max_rows = config.get("max_rows")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dropped_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Reorder DNS results before the first Google call. No-op on a healthy
    # network; on one advertising unroutable IPv6 it's the difference
    # between the stage working and a WinError 10060. See src/compat.py.
    if config.get("prefer_ipv4", True):
        prefer_ipv4()

    if sheets_client is None:
        sheets_client = GoogleSheetsClient(
            spreadsheet_id=config["spreadsheet_id"],
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )
    if drive_store is None:
        drive_store = GoogleDriveStore(
            credentials_path=Path(config["credentials_path"]),
            token_path=Path(config["token_path"]),
            scopes=config["scopes"],
        )

    tabs = _select_tabs(sheets_client, config)
    logger.info("reading %d tab(s): %s", len(tabs), ", ".join(tabs))
    pending = _pending_rows(sheets_client, tabs, config, expand_row_selector(only_rows, tabs))
    logger.info("%d pending row(s) before validation", len(pending))

    passed = 0
    dropped = 0
    seen: Dict[str, str] = {}
    dedup = bool(config.get("dedup_by_source_video_id", False))

    # Build a normalised set of allowed genres once (None = all genres pass).
    raw_allowed = config.get("allowed_genres") or None
    allowed_genres: Optional[set] = (
        {g.strip().lower() for g in raw_allowed if g and g.strip()} if raw_allowed else None
    )
    if allowed_genres is not None:
        logger.info("genre filter active: %s", sorted(allowed_genres))

    # Per-genre row caps: {normalised_genre: limit}. None = no per-genre cap.
    raw_genre_max = config.get("genre_max_rows") or None
    genre_max_rows: Optional[Dict[str, int]] = (
        {k.strip().lower(): int(v) for k, v in raw_genre_max.items() if k and v is not None}
        if raw_genre_max
        else None
    )
    # Running tally of how many rows have passed for each genre this run.
    passed_per_genre: Dict[str, int] = {}
    if genre_max_rows is not None:
        logger.info("per-genre row limits: %s", genre_max_rows)

    with manifest_path.open("w", encoding="utf-8") as manifest_f, dropped_log_path.open(
        "w", encoding="utf-8"
    ) as dropped_f:

        import concurrent.futures
        import threading
        
        lock = threading.Lock()

        def log_dropped(row: SheetRow, reason: str, **extra: Any) -> None:
            # We assume the caller holds `lock` when calling log_dropped
            dropped_f.write(
                json.dumps(
                    {
                        "sheet_tab": row.tab,
                        "sheet_row": row.row_number,
                        "reason": reason,
                        "stage": STAGE_NAME,
                        **extra,
                    }
                )
                + "\n"
            )

        def process_single_row(row: SheetRow, resolved: Dict[str, str]) -> None:
            nonlocal passed, dropped, passed_per_genre, seen
            
            with lock:
                if max_rows is not None and passed >= int(max_rows):
                    return

            try:
                item = build_work_item(row, resolved, config)
            except RowError as exc:
                with lock:
                    log_dropped(row, exc.reason, detail=str(exc))
                    dropped += 1
                    logger.warning("row %d of %r dropped (%s): %s", row.row_number, row.tab, exc.reason, exc)
                return

            if allowed_genres is not None and item.genre.strip().lower() not in allowed_genres:
                with lock:
                    log_dropped(row, "genre_not_selected", genre=item.genre, allowed=sorted(allowed_genres))
                    dropped += 1
                    logger.debug("row %d of %r skipped (genre %r not in allowed set)", row.row_number, row.tab, item.genre)
                return

            genre_key = item.genre.strip().lower()
            with lock:
                if genre_max_rows is not None:
                    genre_limit = genre_max_rows.get(genre_key)
                    if genre_limit is not None and passed_per_genre.get(genre_key, 0) >= genre_limit:
                        log_dropped(row, "genre_row_limit_reached", genre=item.genre, limit=genre_limit)
                        dropped += 1
                        logger.debug("row %d of %r skipped (genre %r hit limit of %d)", row.row_number, row.tab, item.genre, genre_limit)
                        return

                if dedup and item.dedup_key in seen:
                    log_dropped(row, "duplicate_video", duplicate_of=seen[item.dedup_key])
                    dropped += 1
                    return
                # Do not mark as seen yet, wait until successful download

            try:
                if validate_target_folder:
                    item.genre_folder_id = resolve_genre_folder(drive_store, item, config)
            except RowError as exc:
                with lock:
                    log_dropped(row, exc.reason, detail=str(exc))
                    dropped += 1
                    logger.warning("row %d of %r dropped (%s): %s", row.row_number, row.tab, exc.reason, exc)
                return

            suffix = item.suffix
            if not suffix:
                try:
                    drive_item = drive_store.get_item(item.drive_file_id)
                except DriveError as exc:
                    with lock:
                        log_dropped(row, "drive_lookup_failed", detail=str(exc))
                        dropped += 1
                    return
                if not item.raw_name:
                    item.raw_name = safe_filename(drive_item.name)
                    item.raw_stem = Path(item.raw_name).stem
                suffix = Path(drive_item.name).suffix.lower()
                item.suffix = suffix

            if suffix not in extensions:
                with lock:
                    log_dropped(row, "unsupported_extension", extension=suffix)
                    dropped += 1
                return

            dest = output_dir / f"{item.source_video_id}{suffix}"
            if dry_run:
                logger.info("[dry-run] would download %s -> %s", item.raw_name or item.drive_file_id, dest)
            else:
                try:
                    drive_store.download_file(item.drive_file_id, dest)
                except DriveError as exc:
                    with lock:
                        log_dropped(row, "download_failed", detail=str(exc))
                        dropped += 1
                        logger.warning("download failed for row %d of %r: %s", row.row_number, row.tab, exc)
                    return
                dest = dest.resolve()

            with lock:
                # Double-check limits before committing in case another thread pushed us over while downloading
                if max_rows is not None and passed >= int(max_rows):
                    if not dry_run and dest.exists():
                        dest.unlink()
                    return
                if genre_max_rows is not None:
                    genre_limit = genre_max_rows.get(genre_key)
                    if genre_limit is not None and passed_per_genre.get(genre_key, 0) >= genre_limit:
                        if not dry_run and dest.exists():
                            dest.unlink()
                        log_dropped(row, "genre_row_limit_reached", genre=item.genre, limit=genre_limit)
                        dropped += 1
                        return
                if dedup and item.dedup_key in seen:
                    # Another thread kept a reupload of this video while we
                    # were downloading. dest is our own file (named by Drive
                    # id), so removing it can't touch the kept copy.
                    if not dry_run and dest.exists():
                        dest.unlink()
                    log_dropped(row, "duplicate_video", duplicate_of=seen[item.dedup_key])
                    dropped += 1
                    return

                seen[item.dedup_key] = item.raw_name or item.drive_file_id
                manifest_f.write(json.dumps(work_item_record(item, dest, config)) + "\n")
                passed += 1
                passed_per_genre[genre_key] = passed_per_genre.get(genre_key, 0) + 1

        workers = config.get("workers", 5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_single_row, row, resolved) for row, resolved in pending]
            # Ensure exceptions in workers are raised to crash the pipeline if appropriate
            for future in concurrent.futures.as_completed(futures):
                future.result()



    logger.info("%s: %d passed, %d dropped, %d pending rows", STAGE_NAME, passed, dropped, len(pending))
    return {"passed": passed, "dropped": dropped, "total": len(pending)}


def work_item_record(item: WorkItem, dest: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """The manifest record stage 2 rejoins and stages 3-10 carry forward.

    Deliberately a superset of stage 1's record shape (same keys, same
    meanings) plus the sheet-only fields -- so anything downstream that
    already understood a stage 1 manifest understands this one too.
    """
    return {
        "local_path": str(dest),
        "source_video_id": item.source_video_id,
        "channel": item.channel,
        "title": item.title,
        "upload_date": item.upload_date,
        "license": config.get("default_license"),
        "drive_file_id": item.drive_file_id,
        "source_url": item.source_url,
        "language": item.language,
        "genre": item.genre,
        "genre_folder_id": item.genre_folder_id,
        "raw_name": item.raw_name,
        "raw_stem": item.raw_stem,
        "sheet_tab": item.sheet_tab,
        "sheet_row": item.sheet_row,
    }


def load_config(config_path: Optional[Path]) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).exists():
        with Path(config_path).open("r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        # `columns` is a nested mapping: a config that overrides one header
        # shouldn't wipe out the defaults for the other eight.
        columns = {**DEFAULT_COLUMNS, **(user_config.pop("columns", None) or {})}
        config.update(user_config)
        config["columns"] = columns
    return config


def parse_row_selector(values: Optional[List[str]]) -> Optional[Dict[str, set]]:
    """`--row 'YouTube-Tamil!5'` / `--row 5` -> {tab: {row numbers}}.

    A bare row number applies to every configured tab, which is what you
    want when the config already pins `sheet_tabs` to one tab.
    """
    if not values:
        return None

    selected: Dict[str, set] = {}
    for value in values:
        tab, sep, number = str(value).rpartition("!")
        if not sep:
            tab = "*"
        try:
            row_number = int(number)
        except ValueError as exc:
            raise SystemExit(f"--row expects a row number (optionally 'Tab!5'), got {value!r}") from exc
        selected.setdefault(tab.strip(), set()).add(row_number)
    return selected


def expand_row_selector(selected: Optional[Dict[str, set]], tabs: List[str]) -> Optional[Dict[str, set]]:
    """Resolve the `*` wildcard produced by a bare `--row N` against real tabs."""
    if selected is None:
        return None
    wildcard = selected.get("*", set())
    expanded: Dict[str, set] = {}
    for tab in tabs:
        rows = set(wildcard)
        for key, value in selected.items():
            if key != "*" and normalize_header(key) == normalize_header(tab):
                rows |= value
        expanded[tab] = rows
    return expanded


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 0: sheet intake (pending rows -> raw audio)")
    parser.add_argument("--config", type=Path, default=Path("configs/stage0.yaml"), help="Path to stage0 YAML config")
    parser.add_argument("--spreadsheet-id", type=str, default=None, help="Override spreadsheet_id from config")
    parser.add_argument(
        "--tab",
        action="append",
        default=None,
        dest="tabs",
        help="Restrict to this tab (repeatable); overrides sheet_tabs in the config",
    )
    parser.add_argument(
        "--row",
        action="append",
        default=None,
        dest="rows",
        help="Process only this sheet row, as 'Tab!5' or just '5' (repeatable)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after this many rows pass -- use --limit 1 for a single-file test run",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate every pending row without downloading")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)

    config = load_config(args.config)
    if args.spreadsheet_id is not None:
        config["spreadsheet_id"] = args.spreadsheet_id
    if args.tabs:
        config["sheet_tabs"] = args.tabs
    if args.limit is not None:
        config["max_rows"] = args.limit

    only_rows = parse_row_selector(args.rows)
    if only_rows is not None and "*" in only_rows and not (config.get("sheet_tabs") or []):
        raise SystemExit(
            "a bare --row N needs --tab (or sheet_tabs in the config) to know which tab it means; "
            "otherwise it would match that row number in every tab"
        )

    try:
        summary = process(config, dry_run=args.dry_run, only_rows=only_rows)
    except (SheetIntakeError, SheetsError, DriveError, GoogleAuthError) as exc:
        raise SystemExit(str(exc)) from exc

    logger.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
