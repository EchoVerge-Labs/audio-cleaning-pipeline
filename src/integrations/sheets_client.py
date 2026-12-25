"""Google Sheets access for the tracking spreadsheet.

Every read and write here is addressed by *header name*
(`preprocess_check`, `preprocess_drive_link`, `genre`, ...) rather than a
column letter, because the tracking sheet is hand-edited: columns get
inserted, renamed to title case, or reordered between runs, and a
hardcoded "column T" would silently start writing into the wrong field.
`normalize_header` makes the match tolerant of case, spacing, and
punctuation, so `preprocess_check`, `Preprocess Check`, and
`Pre-process check` all resolve to the same column.

Exposed behind the `SheetsClient` protocol so the stages can be
unit-tested against an in-memory fake instead of hitting real Google
Sheets. Like `src/stage1_dedup_video/drive_client.py`, the `google-*`
imports live inside method bodies, so this module's pure helpers stay
importable without the `gdrive` extra installed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Protocol

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


# Google returns 403 rateLimitExceeded ("units per minute"), 429 and 5xx under load.
# googleapiclient retries those with exponential backoff when asked; without it a
# single quota blip aborts a run (stage 0 listing, or a stage 10 clip upload).
API_RETRIES = 8


class SheetsError(Exception):
    """Raised when reading from or writing to the spreadsheet fails."""


def normalize_header(text: str) -> str:
    """Lowercase, collapse every run of non-alphanumerics to a single `_`.

    "Preprocess Drive Link", "preprocess_drive_link", and
    "Preprocess-Drive-Link " all normalize to `preprocess_drive_link`.
    """
    return _NON_ALNUM_RE.sub("_", str(text).strip().lower()).strip("_")


def column_letter(index: int) -> str:
    """0-indexed column number -> A1-notation letter (0 -> A, 26 -> AA)."""
    if index < 0:
        raise ValueError(f"column index must be >= 0, got {index}")
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def quote_tab(tab: str) -> str:
    """A1-notation sheet name, quoted (inner single quotes doubled) so tab
    names with spaces or apostrophes work as a range prefix."""
    escaped = tab.replace("'", "''")
    return f"'{escaped}'"


@dataclass
class SheetRow:
    """One data row, with its cells keyed by *normalized* header name."""

    tab: str
    row_number: int  # 1-indexed, matching what the Sheets UI shows
    values: Dict[str, str] = field(default_factory=dict)

    def get(self, header: str, default: str = "") -> str:
        return self.values.get(normalize_header(header), default) or default


@dataclass
class SheetTable:
    tab: str
    headers: List[str]  # normalized, in column order
    rows: List[SheetRow]

    def has_column(self, header: str) -> bool:
        return normalize_header(header) in self.headers

    def column_index(self, header: str) -> int:
        try:
            return self.headers.index(normalize_header(header))
        except ValueError as exc:
            raise SheetsError(
                f"column {header!r} not found in tab {self.tab!r}; "
                f"available: {', '.join(h for h in self.headers if h)}"
            ) from exc


class SheetsClient(Protocol):
    def list_tabs(self) -> List[str]: ...

    def read_table(self, tab: str) -> SheetTable: ...

    def update_row(self, table: SheetTable, row_number: int, updates: Dict[str, Any]) -> None: ...

    def append_rows(self, table: SheetTable, rows: List[Dict[str, Any]]) -> int: ...


def build_table(tab: str, values: List[List[Any]]) -> SheetTable:
    """Turn a raw `values.get` grid into a SheetTable.

    Row 1 is the header row. Trailing empty cells are omitted by the
    Sheets API, so short rows are padded out to the header width rather
    than treated as malformed.
    """
    if not values:
        return SheetTable(tab=tab, headers=[], rows=[])

    headers = [normalize_header(h) for h in values[0]]
    rows: List[SheetRow] = []
    for row_number, raw_row in enumerate(values[1:], start=2):
        cells: Dict[str, str] = {}
        for index, header in enumerate(headers):
            if not header:
                continue
            raw = raw_row[index] if index < len(raw_row) else ""
            cells[header] = "" if raw is None else str(raw).strip()
        rows.append(SheetRow(tab=tab, row_number=row_number, values=cells))

    return SheetTable(tab=tab, headers=headers, rows=rows)


def build_row_values(table: SheetTable, values: Dict[str, Any]) -> List[Any]:
    """Order a `{header: value}` mapping into a cell list for `table`.

    The inverse of `build_table`'s per-row parsing: appending a row means
    handing Sheets a positional list, so the header-addressed mapping the
    rest of this module works in has to be placed back into column order
    exactly once, here. Headers the table doesn't have raise via
    `column_index` rather than silently shifting every later cell one
    column left.
    """
    row: List[Any] = [""] * len(table.headers)
    for header, value in values.items():
        row[table.column_index(header)] = value
    return row


def is_done(value: Any, done_values: Iterable[str]) -> bool:
    """Whether a `preprocess_check` cell counts as already processed.

    Checkbox cells come back as TRUE/FALSE, but the column may also be a
    dropdown or free text depending on how it was set up, so the match is
    against a configurable set of truthy spellings rather than a literal
    `== "TRUE"`.
    """
    normalized = str(value).strip().lower()
    if not normalized:
        return False
    return normalized in {str(v).strip().lower() for v in done_values}


def resolve_columns(table: SheetTable, columns: Dict[str, str], required: Iterable[str]) -> Dict[str, str]:
    """Map logical field names -> normalized header names present in `table`.

    `columns` is the config's logical-name -> sheet-header mapping. Missing
    *optional* columns are dropped from the result and callers treat them
    as blank; a missing *required* column raises, since silently skipping
    e.g. `preprocess_check` would mean reprocessing every row on every run.
    """
    required = set(required)
    resolved: Dict[str, str] = {}
    missing_required: List[str] = []

    for logical, header in columns.items():
        normalized = normalize_header(header)
        if normalized in table.headers:
            resolved[logical] = normalized
        elif logical in required:
            missing_required.append(header)

    # A required field the caller never mapped to a header at all is just
    # as broken as one whose header is absent from the sheet.
    missing_required.extend(logical for logical in required - set(columns))

    if missing_required:
        raise SheetsError(
            f"tab {table.tab!r} is missing required column(s): {', '.join(sorted(missing_required))}; "
            f"available: {', '.join(h for h in table.headers if h)}"
        )
    return resolved


def cell(row: SheetRow, resolved: Dict[str, str], logical: str, default: str = "") -> str:
    """Read one logical field out of a row, blank if that column is absent."""
    header = resolved.get(logical)
    if header is None:
        return default
    return row.values.get(header, default) or default


class GoogleSheetsClient:
    """Real Sheets API-backed implementation of SheetsClient."""

    def __init__(self, spreadsheet_id: str, credentials_path: Path, token_path: Path, scopes: List[str]):
        from src.integrations.google_auth import build_service

        self.spreadsheet_id = spreadsheet_id
        self._service = build_service("sheets", "v4", credentials_path, token_path, scopes)

    def list_tabs(self) -> List[str]:
        try:
            meta = (
                self._service.spreadsheets()
                .get(spreadsheetId=self.spreadsheet_id, fields="sheets.properties(title,sheetType)")
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise SheetsError(f"failed to read spreadsheet {self.spreadsheet_id}: {exc}") from exc

        return [
            sheet["properties"]["title"]
            for sheet in meta.get("sheets", [])
            if sheet["properties"].get("sheetType", "GRID") == "GRID"
        ]

    def read_table(self, tab: str) -> SheetTable:
        try:
            resp = (
                self._service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self.spreadsheet_id,
                    range=quote_tab(tab),
                    # UNFORMATTED_VALUE keeps a checkbox cell as a real
                    # bool and a number as a number; FORMATTED_VALUE would
                    # hand back the locale-rendered string instead.
                    valueRenderOption="UNFORMATTED_VALUE",
                )
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise SheetsError(f"failed to read tab {tab!r}: {exc}") from exc

        return build_table(tab, resp.get("values", []))

    def update_row(self, table: SheetTable, row_number: int, updates: Dict[str, Any]) -> None:
        """Write `{header: value}` into one row -- one API call per row, not per cell."""
        if not updates:
            return

        data = [
            {
                "range": f"{quote_tab(table.tab)}!{column_letter(table.column_index(header))}{row_number}",
                "values": [[value]],
            }
            for header, value in updates.items()
        ]

        try:
            self._service.spreadsheets().values().batchUpdate(
                spreadsheetId=self.spreadsheet_id,
                # USER_ENTERED so TRUE lands as a real boolean in a
                # checkbox cell and a URL becomes a live link -- exactly
                # what a person typing into the cell would get.
                body={"valueInputOption": "USER_ENTERED", "data": data},
            ).execute(num_retries=API_RETRIES)
        except Exception as exc:
            raise SheetsError(
                f"failed to update row {row_number} of tab {table.tab!r} ({', '.join(updates)}): {exc}"
            ) from exc

    def append_rows(self, table: SheetTable, rows: List[Dict[str, Any]]) -> int:
        """Append `{header: value}` rows below whatever the tab already holds.

        One API call for the whole batch -- a long video can produce
        hundreds of clips, and a call per clip would both be slow and
        spend the write quota for no reason. `INSERT_ROWS` makes Sheets
        add rows rather than overwrite anything sitting below the table,
        so a hand-kept note further down the tab survives the append.
        """
        if not rows:
            return 0

        try:
            self._service.spreadsheets().values().append(
                spreadsheetId=self.spreadsheet_id,
                range=quote_tab(table.tab),
                # USER_ENTERED for the same reason as update_row: a link
                # becomes a live link and a date string becomes a real
                # date, exactly as if a person had typed the cell.
                valueInputOption="USER_ENTERED",
                insertDataOption="INSERT_ROWS",
                body={"values": [build_row_values(table, row) for row in rows]},
            ).execute(num_retries=API_RETRIES)
        except Exception as exc:
            raise SheetsError(f"failed to append {len(rows)} row(s) to tab {table.tab!r}: {exc}") from exc

        return len(rows)
