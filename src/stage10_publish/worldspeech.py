"""WorldSpeech publishing through Stage 10's existing Drive and Sheets helpers.

No source Sheet row exists. Clip rows inherit source descriptions from the
manifest, and a shared worldspeech/clips.jsonl sidecar is merged across runs.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src.integrations.drive_store import DriveError
from src.integrations.sheets_client import GoogleSheetsClient, SheetRow, SheetsError
from src.stage10_publish.clip_rows import (
    build_clip_row,
    clip_drive_link,
    new_rows,
    row_keys,
    resolve_clip_tab,
)
from src.stage10_publish.publish import (
    ClipGroup,
    GroupError,
    PublishError,
    _upload_group,
    load_clip_tab,
    read_manifest,
    resolve_target_folder,
)
from src.worldspeech.dedup import drive_store as make_drive_store
from src.worldspeech.io import log_drop, write_manifest

PROVENANCE_FIELDS = (
    "source_type",
    "source_dataset",
    "source_dataset_id",
    "original_source_url",
    "source_split",
    "license",
)
SOURCE_FIELDS = (
    "source_id",
    "language",
    "title",
    "channel_name",
    "genre",
    "speaking_style",
    "language_formality",
    "accent_or_region",
    "consent",
    *PROVENANCE_FIELDS,
)
EXTRA_FIELDS = (
    *SOURCE_FIELDS,
    "raw_duration_minutes",
    "usable_duration_minutes",
    "preprocess_check",
    "preprocess_drive_link",
)


def build_worldspeech_row(record, resolved, drive_item, config, stored_date):
    inherited = {key: record.get(key) if record.get(key) is not None else "" for key in SOURCE_FIELDS}
    parent = SheetRow(tab="", row_number=0, values=inherited)
    row_config = {
        **config,
        "clip_inherited_columns": list(SOURCE_FIELDS),
        "clip_derived_columns": [key for key in config["clip_derived_columns"] if key != "source_url"],
        "clip_fallback_columns": ["source_id"],
    }
    row = build_clip_row(
        record, parent, resolved, {key: key for key in SOURCE_FIELDS}, drive_item, row_config, stored_date
    )
    values = {
        "source_id": record["source_dataset_id"],
        "source_url": "",
        "raw_duration_minutes": round(float(record["original_duration_s"]) / 60, 6),
        "usable_duration_minutes": round(float(record["duration_s"]) / 60, 6),
        "preprocess_drive_link": clip_drive_link(drive_item),
        "preprocess_check": True,
    }
    row.update({resolved[key]: value for key, value in values.items() if key in resolved})
    return row


def _process(
    manifest_path: Path,
    config: dict[str, Any],
    *,
    worldspeech_config: dict[str, Any],
    run_dir: Path,
    recover_existing: bool = False,
    drive_store=None,
    sheets_client=None,
) -> dict[str, int]:
    """Publish reviewed clips; a failed sheet append is a failed publish, resumable."""
    if not config.get("update_sheet", True) or not config.get("update_clip_sheet", True):
        raise PublishError(
            "Enable update_sheet and update_clip_sheet in Stage 10 config before publishing WorldSpeech"
        )
    store = drive_store or make_drive_store(config)
    sheets = sheets_client or GoogleSheetsClient(
        spreadsheet_id=config["spreadsheet_id"],
        credentials_path=Path(config["credentials_path"]),
        token_path=Path(config["token_path"]),
        scopes=config["scopes"],
    )
    records = read_manifest(manifest_path)
    groups = defaultdict(list)
    for record in records:
        if record.get("source_type") != "worldspeech":
            raise ValueError("WorldSpeech publisher accepts WorldSpeech manifests only")
        groups[(record["language"], record["genre"])].append(record)
    config = {
        **config,
        "create_missing_language_folders": False,
        "create_missing_genre_folders": False,
        "clip_folder_name_template": worldspeech_config["publishing"]["folder_name"],
        "upload_metadata_sidecar": False,
        "skip_existing_uploads": True,
    }
    columns = {**{key: key for key in EXTRA_FIELDS}, **config["clip_columns"]}
    stored_date = (
        datetime.now().strftime(config["clip_stored_date_format"])
        if config.get("clip_stored_date_format")
        else ""
    )
    published, failed, uploaded_count, written_count = [], 0, 0, 0
    tabs = {}
    for (language, genre), incoming in groups.items():
        group = ClipGroup(
            source_video_id=f"worldspeech_{language}_{genre}",
            language=language,
            genre=genre,
            raw_stem=worldspeech_config["publishing"]["folder_name"],
            sheet_tab="",
            sheet_row=None,
            records=incoming,
        )
        try:
            tab_name = resolve_clip_tab(language, config["clip_sheet_tabs"])
            if not tab_name:
                raise SheetsError(f"No existing processed tab configured for {language}")
            # Preflight the sheet before any uploads. No column/tab creation API is used.
            tab = load_clip_tab(sheets, tabs, tab_name, columns, config["clip_row_key"])
            folder = resolve_target_folder(store, group, config)
            existing = {item.name: item for item in store.list_children(folder.id)}
            metadata_filename = config["metadata_filename"]
            previous = existing.get(metadata_filename)
            sidecar = Path(config["sidecar_dir"]) / group.source_video_id / metadata_filename
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            history = {}
            if previous:
                store.download_file(previous.id, sidecar)
                history = {r["clip_filename"]: r for r in read_manifest(sidecar)}
            for record in incoming:
                name = Path(record["local_path"]).name
                old = history.get(name)
                digest = hashlib.sha256(Path(record["local_path"]).read_bytes()).hexdigest()
                if digest != record.get("audio_sha256"):
                    raise ValueError(f"Reviewed audio changed on disk: {name}")
                if old and old.get("source_dataset_id") != record["source_dataset_id"]:
                    raise ValueError(f"Filename collision with different provenance: {name}")
                if name in existing and not old and recover_existing:
                    # A previous attempt can upload clips before timing out,
                    # leaving no sidecar. Recovery trusts the deterministic
                    # filename and avoids downloading every existing clip.
                    continue
                if name in existing and (not old or old.get("audio_sha256") != digest):
                    with tempfile.TemporaryDirectory() as directory:
                        existing_audio = Path(directory) / "existing.wav"
                        store.download_file(existing[name].id, existing_audio)
                        if hashlib.sha256(existing_audio.read_bytes()).hexdigest() != digest:
                            raise ValueError(f"Existing corpus clip differs from reviewed audio: {name}")
            count, items = _upload_group(store, group, folder, config)
            uploaded_count += count
            for record in incoming:
                name = Path(record["local_path"]).name
                history[name] = {
                    **record,
                    "clip_filename": name,
                    "preprocess_drive_link": clip_drive_link(items[name]),
                }
            write_manifest(sidecar, history.values())
            if previous:
                store.update_file(sidecar, previous.id)
            else:
                store.upload_file(sidecar, metadata_filename, folder.id)
            rows = [
                build_worldspeech_row(r, tab.resolved, items[Path(r["local_path"]).name], config, stored_date)
                for r in incoming
            ]
            fresh = new_rows(rows, tab.key_header, tab.seen)
            written_count += sheets.append_rows(tab.table, fresh)
            tab.seen |= row_keys(fresh, tab.key_header)
            for record in incoming:
                published.append(
                    {
                        **record,
                        "preprocess_check": True,
                        "clip_sheet_tab": tab_name,
                        "preprocess_drive_link": clip_drive_link(items[Path(record["local_path"]).name]),
                        "drive_folder_id": folder.id,
                        "stored_date": stored_date,
                    }
                )
        except (DriveError, SheetsError, GroupError, PublishError, OSError, ValueError, KeyError) as exc:
            failed += len(incoming)
            for record in incoming:
                log_drop(
                    worldspeech_config, run_dir, record, "stage10_publish", "publish_failed", detail=str(exc)
                )
    write_manifest(Path(config["output_manifest_path"]), published)
    return {
        "passed": len(published),
        "dropped": failed,
        "total": len(records),
        "clips_uploaded": uploaded_count,
        "clip_rows_written": written_count,
    }


def process(
    manifest_path: Path,
    config: dict[str, Any],
    *,
    worldspeech_config: dict[str, Any],
    run_dir: Path,
    recover_existing: bool = False,
    drive_store=None,
    sheets_client=None,
) -> dict[str, int]:
    """Serialize sidecar merge and sheet append across local WorldSpeech publishers."""
    from filelock import FileLock, Timeout

    # Shared across run directories and languages, unlike a lock inside run_dir.
    lock_path = Path(worldspeech_config["dedup"]["index_path"]).with_suffix(".publish.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(lock_path, timeout=0):
            return _process(
                manifest_path,
                config,
                worldspeech_config=worldspeech_config,
                run_dir=run_dir,
                recover_existing=recover_existing,
                drive_store=drive_store,
                sheets_client=sheets_client,
            )
    except Timeout as exc:
        raise RuntimeError("Another WorldSpeech publish is running; retry after it completes") from exc
