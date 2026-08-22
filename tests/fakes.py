"""In-memory Sheets and Drive fakes for the stage0/stage10 tests.

Same idea as the fake DriveClient the stage1 tests use: exercise the real
`process()` end to end -- row filtering, validation, folder resolution,
manifest shape, sheet writeback -- without a network, credentials, or a
live spreadsheet whose contents would make the tests order-dependent.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.integrations.drive_store import FOLDER_MIME_TYPE, DriveError, DriveItem, match_folder
from src.integrations.sheets_client import SheetTable, build_row_values, build_table


class FakeSheetsClient:
    """Holds `{tab: [[header row], [data row], ...]}` and records writes."""

    def __init__(self, tabs: Dict[str, List[List[Any]]]):
        self.tabs = {tab: [list(row) for row in rows] for tab, rows in tabs.items()}
        self.updates: List[tuple] = []  # (tab, row_number, {header: value})
        self.appends: List[tuple] = []  # (tab, {header: value})

    def list_tabs(self) -> List[str]:
        return list(self.tabs)

    def read_table(self, tab: str) -> SheetTable:
        if tab not in self.tabs:
            raise KeyError(tab)
        return build_table(tab, self.tabs[tab])

    def update_row(self, table: SheetTable, row_number: int, updates: Dict[str, Any]) -> None:
        # Mirror the write back into the grid, so a test can re-read the
        # tab and see a row it just ticked as no longer pending.
        rows = self.tabs[table.tab]
        row = rows[row_number - 1]
        row.extend([""] * (len(table.headers) - len(row)))
        for header, value in updates.items():
            row[table.column_index(header)] = value
        self.updates.append((table.tab, row_number, dict(updates)))

    def append_rows(self, table: SheetTable, rows: List[Dict[str, Any]]) -> int:
        # Appended into the same grid the reads come from, so a test can
        # run process() twice and have the second run see the first run's
        # clip rows -- which is the whole rerun invariant worth testing.
        grid = self.tabs[table.tab]
        for row in rows:
            grid.append(build_row_values(table, row))
            self.appends.append((table.tab, dict(row)))
        return len(rows)


class FakeDriveStore:
    """A tiny in-memory Drive: folders, files, and their contents."""

    def __init__(self, root_id: str = "root"):
        self.root_id = root_id
        self._ids = itertools.count(1)
        self.items: Dict[str, DriveItem] = {
            root_id: DriveItem(id=root_id, name="", mime_type=FOLDER_MIME_TYPE)
        }
        self.parents: Dict[str, str] = {}
        self.contents: Dict[str, bytes] = {}
        self.uploaded: List[tuple] = []  # (parent_id, name)

    # -- setup helpers -------------------------------------------------

    def add_folder(self, name: str, parent_id: Optional[str] = None) -> DriveItem:
        return self.create_folder(name, parent_id or self.root_id)

    def add_file(self, name: str, parent_id: str, content: bytes = b"audio") -> DriveItem:
        item = DriveItem(id=self._next_id(), name=name, mime_type="audio/mpeg", size=len(content))
        item.web_view_link = f"https://drive.google.com/file/d/{item.id}/view"
        self.items[item.id] = item
        self.parents[item.id] = parent_id
        self.contents[item.id] = content
        return item

    def _next_id(self) -> str:
        return f"fileid{next(self._ids):010d}"

    # -- DriveStore protocol -------------------------------------------

    def get_item(self, file_id: str) -> DriveItem:
        if file_id not in self.items:
            raise DriveError(f"no such file: {file_id}")
        return self.items[file_id]

    def download_file(self, file_id: str, dest_path: Path) -> None:
        if file_id not in self.contents:
            raise DriveError(f"no such file: {file_id}")
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(self.contents[file_id])

    def list_children(self, folder_id: str) -> List[DriveItem]:
        return [self.items[i] for i, parent in self.parents.items() if parent == folder_id]

    def find_folder(self, name: str, parent_id: str) -> Optional[DriveItem]:
        return match_folder(self.list_children(parent_id), name)

    def create_folder(self, name: str, parent_id: str) -> DriveItem:
        item = DriveItem(id=self._next_id(), name=name, mime_type=FOLDER_MIME_TYPE)
        item.web_view_link = f"https://drive.google.com/drive/folders/{item.id}"
        self.items[item.id] = item
        self.parents[item.id] = parent_id
        return item

    def upload_file(self, local_path: Path, name: str, parent_id: str) -> DriveItem:
        item = self.add_file(name, parent_id, Path(local_path).read_bytes())
        self.uploaded.append((parent_id, name))
        return item

    def update_file(self, local_path: Path, file_id: str) -> DriveItem:
        if file_id not in self.contents:
            raise DriveError(f"no such file: {file_id}")
        self.contents[file_id] = Path(local_path).read_bytes()
        return self.items[file_id]

    # -- assertions helpers --------------------------------------------

    def names_in(self, folder_id: str) -> set:
        return {item.name for item in self.list_children(folder_id)}

    def path_of(self, item_id: str) -> str:
        parts = []
        while item_id in self.parents:
            parts.append(self.items[item_id].name)
            item_id = self.parents[item_id]
        return "/".join(reversed(parts))
