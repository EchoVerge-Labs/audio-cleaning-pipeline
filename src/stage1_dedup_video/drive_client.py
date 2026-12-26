"""Google Drive access for stage1: OAuth-authenticated listing + download.

Exposed behind the `DriveClient` protocol so `dedup_video.process()` can be
unit-tested with an in-memory fake instead of hitting real Google Drive.
The `google-*` packages are only imported inside function/method bodies
(not at module scope) so this module -- and anything that only needs the
protocol or `extract_folder_id` -- stays importable without the `gdrive`
optional dependency group installed.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Protocol

logger = logging.getLogger(__name__)

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
_FOLDER_URL_RE = re.compile(r"/folders/([a-zA-Z0-9_-]+)")


class DriveError(Exception):
    """Raised when listing or downloading from Drive fails."""


@dataclass
class DriveFile:
    id: str
    name: str
    size: int


class DriveClient(Protocol):
    def list_audio_files(self, folder_id: str, extensions: List[str], recursive: bool) -> List[DriveFile]: ...

    def download_file(self, file_id: str, dest_path: Path) -> None: ...


def extract_folder_id(folder_url_or_id: str) -> str:
    """Accept a full Drive folder URL or a bare folder id and return the id."""
    match = _FOLDER_URL_RE.search(folder_url_or_id)
    if match:
        return match.group(1)
    if "/" in folder_url_or_id or "?" in folder_url_or_id:
        raise DriveError(f"couldn't find a folder id in {folder_url_or_id!r}")
    if not folder_url_or_id:
        raise DriveError("drive_folder_url is empty")
    return folder_url_or_id


def get_credentials(credentials_path: Path, token_path: Path, scopes: List[str]) -> Any:
    """Load a cached OAuth token, refreshing it or running the installed-app
    consent flow (opens a browser) if needed.

    Kept as a name on this module because it started here, but the
    implementation now lives in `src/integrations/google_auth.py` -- one
    loader, one token file, shared with stage 0 and stage 10, which need
    the same credentials with wider scopes.
    """
    from src.integrations.google_auth import get_credentials as _get_credentials

    return _get_credentials(credentials_path, token_path, scopes)


class GoogleDriveClient:
    """Real Drive API-backed implementation of DriveClient."""

    def __init__(self, credentials_path: Path, token_path: Path, scopes: List[str]):
        self._credentials_path = credentials_path
        self._token_path = token_path
        self._scopes = scopes
        
        import threading
        self._local = threading.local()

    @property
    def _service(self):
        """Lazy, thread-local Google API service.
        
        The underlying httplib2.Http object is strictly not thread-safe and 
        will cause segmentation faults or SSL corruption if shared across threads.
        """
        if not hasattr(self._local, "service"):
            from googleapiclient.discovery import build
            creds = get_credentials(Path(self._credentials_path), Path(self._token_path), self._scopes)
            self._local.service = build("drive", "v3", credentials=creds)
        return self._local.service

    def list_audio_files(self, folder_id: str, extensions: List[str], recursive: bool = True) -> List[DriveFile]:
        exts = {e.lower() for e in extensions}
        files: List[DriveFile] = []
        pending_folder_ids = [folder_id]

        while pending_folder_ids:
            current = pending_folder_ids.pop()
            for entry in self._list_children(current):
                if entry["mimeType"] == FOLDER_MIME_TYPE:
                    if recursive:
                        pending_folder_ids.append(entry["id"])
                    continue
                if Path(entry["name"]).suffix.lower() in exts:
                    files.append(DriveFile(id=entry["id"], name=entry["name"], size=int(entry.get("size", 0))))

        return sorted(files, key=lambda f: f.name)

    def _list_children(self, folder_id: str) -> Iterable[dict]:
        page_token = None
        while True:
            try:
                response = (
                    self._service.files()
                    .list(
                        q=f"'{folder_id}' in parents and trashed = false",
                        fields="nextPageToken, files(id, name, mimeType, size)",
                        pageToken=page_token,
                        pageSize=1000,
                    )
                    .execute()
                )
            except Exception as exc:
                raise DriveError(f"failed to list folder {folder_id}: {exc}") from exc

            yield from response.get("files", [])
            page_token = response.get("nextPageToken")
            if not page_token:
                break

    def download_file(self, file_id: str, dest_path: Path) -> None:
        from googleapiclient.http import MediaIoBaseDownload

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            request = self._service.files().get_media(fileId=file_id)
            with io.FileIO(str(dest_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
        except Exception as exc:
            if dest_path.exists():
                dest_path.unlink()
            raise DriveError(f"failed to download file {file_id}: {exc}") from exc
