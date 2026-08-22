"""Stage 10: building one `Pre-Processed-<Language>` row per clip.

A `YouTube-<Language>` row describes one scraped video; cleaning it
produces anything from one clip to several hundred, and the corpus needs
a row per *clip*, not per video. The `Pre-Processed-Sinhala` /
`Pre-Processed-Tamil` tabs hold those rows, and they deliberately mirror
the `YouTube-*` schema (minus `channel_name`, `consent`, and the
`preprocess_*` bookkeeping, with `raw_duration_minutes` collapsed to
`duration_minutes`) so the two can be read the same way.

Every value therefore comes from one of two places, and which one is a
per-column decision made in config, not in code:

- **inherited** -- copied verbatim off the video's `YouTube-*` row.
  Human judgement calls the pipeline can't measure (`speaking_style`,
  `speaker_gender`, `acoustic_condition`, `accent_or_region`, ...) are
  descriptions of the *source*, and stay true of every clip cut from it.
- **derived** -- measured for this specific clip by the run that produced
  it. `duration_minutes`, `size`, and `name_in_drive` are per-clip by
  definition; `source_url` is the clip's own Drive link (the video's link
  is on the `YouTube-*` row and would be the wrong thing to repeat here);
  `code_switching` is stage 6's per-clip tags rendered in the sheet's own
  `sinhala-english` spelling.

`code_switching` is the one column that appears in both lists, and the
ordering matters: it's inherited first so a clip stage 6 didn't tag keeps
the source's answer, then overridden when stage 6 *did* tag it, because a
per-clip measurement beats a per-video guess. That override is a tag, not
a filter -- consistent with stage 6, nothing is ever dropped for being
code-mixed.

Everything here is a pure function over dicts, so the column mapping can
be tested without a spreadsheet.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.integrations.drive_store import DriveItem, file_url
from src.integrations.sheets_client import SheetRow, SheetTable

logger = logging.getLogger(__name__)

# Logical field -> the header it lives under in a Pre-Processed-* tab.
# Overridable in configs/stage10.yaml; matching is case- and
# punctuation-insensitive either way, so `Name In Drive` still resolves.
DEFAULT_CLIP_COLUMNS: Dict[str, str] = {
    "source_id": "source_id",
    "source_url": "source_url",
    "language": "language",
    "title": "title",
    "genre": "genre",
    "speaking_style": "speaking_style",
    "speaker_count": "speaker_count",
    "speaker_gender": "speaker_gender",
    "acoustic_condition": "acoustic_condition",
    "language_formality": "language_formality",
    "accent_or_region": "accent_or_region",
    "code_switching": "code_switching",
    "duration_minutes": "duration_minutes",
    "uploaded_date": "uploaded_date",
    "name_in_drive": "name_in_drive",
    "size": "size",
    "stored_date": "stored_date",
}

# Copied straight off the video's YouTube-* row. `source_id` included on
# purpose: every clip cut from one video keeps that video's id, which is
# what makes "show me this row's clips" a lookup rather than a guess --
# the rows are told apart by `name_in_drive`, not by `source_id`.
DEFAULT_CLIP_INHERITED: List[str] = [
    "source_id",
    "language",
    "title",
    "genre",
    "speaking_style",
    "speaker_count",
    "speaker_gender",
    "acoustic_condition",
    "language_formality",
    "accent_or_region",
    "code_switching",
    "uploaded_date",
]

# Measured for this clip by the run that produced it, overriding anything
# inherited under the same name.
DEFAULT_CLIP_DERIVED: List[str] = [
    "source_url",
    "name_in_drive",
    "duration_minutes",
    "size",
    "stored_date",
    "code_switching",
]

# VoxLingua107 returns ISO codes; the sheet's `code_switching` column is
# written in full lowercase language names (`sinhala-english`). An
# unmapped code falls through as itself rather than being dropped -- a
# readable `si-fr` beats silently losing the fact that something else was
# in there.
DEFAULT_LANGUAGE_CODE_NAMES: Dict[str, str] = {
    "si": "sinhala",
    "ta": "tamil",
    "en": "english",
    "hi": "hindi",
    "ml": "malayalam",
    "kn": "kannada",
    "te": "telugu",
    "ur": "urdu",
    "ar": "arabic",
}

# The column whose value tells two clip rows apart, and so decides what a
# rerun considers already written. `name_in_drive` is the clip filename,
# which stage 4 makes unique per video by construction.
DEFAULT_CLIP_ROW_KEY = "name_in_drive"


def language_name(code: str, names: Dict[str, str]) -> str:
    """`si` -> `sinhala`, leaving anything unmapped as-is (lowercased)."""
    key = str(code or "").strip().lower()
    return names.get(key, key)


def derive_code_switching(record: Dict[str, Any], names: Dict[str, str]) -> str:
    """Stage 6's tags in the sheet's `sinhala-english` spelling.

    Blank when stage 6 didn't tag this clip (a run that skipped stage 6,
    or an older manifest), which is the signal to keep whatever the
    source row said instead of overwriting it with a guess.
    """
    matrix = str(record.get("matrix_language") or "").strip()
    if not matrix:
        return ""

    parts = [language_name(matrix, names)]
    for embedded in record.get("embedded_languages") or []:
        rendered = language_name(str(embedded), names)
        if rendered and rendered not in parts:
            parts.append(rendered)
    return "-".join(parts)


def clip_drive_link(drive_item: Optional[DriveItem]) -> str:
    """The clip's own Drive link, falling back to the `/file/d/<id>/` form."""
    if drive_item is None:
        return ""
    return drive_item.web_view_link or file_url(drive_item.id)


def derived_values(
    record: Dict[str, Any],
    drive_item: Optional[DriveItem],
    config: Dict[str, Any],
    stored_date: str = "",
) -> Dict[str, Any]:
    """Everything this run measured about one clip, by logical field name.

    A field is omitted (not blanked) when the run has nothing to say about
    it, so an inherited value survives rather than being overwritten with
    an empty cell.
    """
    values: Dict[str, Any] = {}

    link = clip_drive_link(drive_item)
    if link:
        values["source_url"] = link

    clip_path = Path(str(record.get("local_path") or ""))
    if clip_path.name:
        values["name_in_drive"] = clip_path.name
        if clip_path.exists():
            values["size"] = clip_path.stat().st_size

    duration_s = record.get("duration_s")
    if duration_s not in (None, ""):
        try:
            values["duration_minutes"] = round(float(duration_s) / 60.0, 4)
        except (TypeError, ValueError):
            logger.debug("clip %s has an unparseable duration_s %r", clip_path.name, duration_s)

    if stored_date:
        values["stored_date"] = stored_date

    code_switching = derive_code_switching(
        record, {**DEFAULT_LANGUAGE_CODE_NAMES, **(config.get("language_code_names") or {})}
    )
    if code_switching:
        values["code_switching"] = code_switching

    return values


def build_clip_row(
    record: Dict[str, Any],
    parent_row: Optional[SheetRow],
    clip_resolved: Dict[str, str],
    parent_resolved: Dict[str, str],
    drive_item: Optional[DriveItem],
    config: Dict[str, Any],
    stored_date: str = "",
) -> Dict[str, Any]:
    """One clip -> `{Pre-Processed header: value}`, ready to append.

    `clip_resolved` and `parent_resolved` are the same logical->header
    mapping resolved against the two different tabs, so a column renamed
    in one of them still lands in the right place. A logical field the
    Pre-Processed tab doesn't have a column for is skipped entirely --
    adding columns to that tab is the user's call, not this stage's.
    """
    inherited = config.get("clip_inherited_columns") or DEFAULT_CLIP_INHERITED
    derived_fields = config.get("clip_derived_columns") or DEFAULT_CLIP_DERIVED
    measured = derived_values(record, drive_item, config, stored_date)

    row: Dict[str, Any] = {}

    for logical in inherited:
        header = clip_resolved.get(logical)
        if header is None or parent_row is None:
            continue
        parent_header = parent_resolved.get(logical)
        if parent_header is None:
            continue
        row[header] = parent_row.values.get(parent_header, "")

    for logical in derived_fields:
        header = clip_resolved.get(logical)
        if header is None or logical not in measured:
            continue
        row[header] = measured[logical]

    return row


def existing_row_keys(table: SheetTable, key_header: Optional[str]) -> set:
    """The key-column values already present in a Pre-Processed tab.

    What makes a rerun resume rather than duplicate: a clip whose key is
    already in the tab is one a previous run got as far as writing, so
    this run appends only what's missing. Blank cells are ignored -- the
    tabs ship with a placeholder row, and treating its empty key as
    "already written" would swallow a real clip.
    """
    if not key_header:
        return set()
    return {row.values.get(key_header, "") for row in table.rows if row.values.get(key_header, "")}


def new_rows(rows: List[Dict[str, Any]], key_header: Optional[str], seen: set) -> List[Dict[str, Any]]:
    """Filter `rows` down to the ones `seen` doesn't already have.

    Deliberately does *not* mutate `seen`: a key counts as written once
    the append actually succeeds, not once it's queued. The caller commits
    them afterwards, so a failed append leaves the tab's state as this run
    found it. A key repeated inside one batch is still only returned once.
    """
    if not key_header:
        return list(rows)

    fresh: List[Dict[str, Any]] = []
    batch = set(seen)
    for row in rows:
        key = str(row.get(key_header, ""))
        if not key or key in batch:
            continue
        batch.add(key)
        fresh.append(row)
    return fresh


def row_keys(rows: List[Dict[str, Any]], key_header: Optional[str]) -> set:
    """The key values `rows` carry -- what a successful append adds to `seen`."""
    if not key_header:
        return set()
    return {str(row.get(key_header, "")) for row in rows if row.get(key_header, "")}


def resolve_clip_tab(language: str, clip_sheet_tabs: Dict[str, str]) -> str:
    """The Pre-Processed tab a language's clip rows belong in, or "".

    Matched the same lenient way as Drive folder names, so a config key of
    `sinhala` finds the language `Sinhala` that stage 0 stamped.
    """
    from src.integrations.drive_store import normalize_folder_name

    target = normalize_folder_name(language)
    if not target:
        return ""
    for key, tab in (clip_sheet_tabs or {}).items():
        if normalize_folder_name(key) == target:
            return str(tab)
    return ""
