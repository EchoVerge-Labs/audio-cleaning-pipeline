"""Read/write Google Drive access for the sheet-driven stages.

Stage 1's `drive_client.py` only ever *lists and downloads* a folder, so
it runs on `drive.readonly`. Stage 0 needs to download one specific file
by id (the raw upload a sheet row points at), and stage 10 needs to walk
the existing `Pre Processed Data/<Language>/<Genre>` tree and upload into
it -- neither of which that client does. This module covers both, behind
a `DriveStore` protocol so both stages can be unit-tested against an
in-memory fake.

Folder lookup is by *name under a known parent*, matched leniently
(`normalize_folder_name`): the genre folder in Drive may be `News` or
`podcast_or_discussion` while the sheet cell says `news` or
`podcast or discussion`, and filing audio under the wrong genre because
of a capitalization difference is exactly the kind of silent error worth
spending a normalization pass to avoid.

`google-*` packages are imported inside method bodies only, so this
module -- and its pure helpers -- stays importable without the `gdrive`
extra installed.
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Protocol

logger = logging.getLogger(__name__)

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"

_FILE_URL_RE = re.compile(r"/file/d/([a-zA-Z0-9_-]{10,})")
_FOLDER_URL_RE = re.compile(r"/folders/([a-zA-Z0-9_-]{10,})")
_ID_QUERY_RE = re.compile(r"[?&]id=([a-zA-Z0-9_-]{10,})")
_BARE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{10,}$")
# Windows-illegal characters plus the separators, so a Drive name can be
# reused as a local filename without escaping the run directory.
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# Google returns 403 rateLimitExceeded ("units per minute"), 429 and 5xx under load.
# googleapiclient retries those with exponential backoff when asked; without it a
# single quota blip aborts a run (stage 0 listing, or a stage 10 clip upload).
API_RETRIES = 8


def _media_class(name: str):
    """Import a googleapiclient.http upload/download class, lazily.

    Same reason as everywhere else in this package -- the `gdrive` extra is
    optional -- but routed through google_auth's error so a half-finished
    install reports what to install rather than a bare ModuleNotFoundError
    for some transitive dependency.
    """
    from src.integrations.google_auth import _import_error

    try:
        import googleapiclient.http
    except ModuleNotFoundError as exc:
        raise DriveError(str(_import_error(exc))) from exc
    return getattr(googleapiclient.http, name)


class DriveError(Exception):
    """Raised when a Drive listing, download, upload, or folder lookup fails."""


@dataclass
class DriveItem:
    id: str
    name: str
    mime_type: str = ""
    size: int = 0
    web_view_link: str = ""

    @property
    def is_folder(self) -> bool:
        return self.mime_type == FOLDER_MIME_TYPE


class DriveStore(Protocol):
    def get_item(self, file_id: str) -> DriveItem: ...

    def download_file(self, file_id: str, dest_path: Path) -> None: ...

    def list_children(self, folder_id: str) -> List[DriveItem]: ...

    def find_folder(self, name: str, parent_id: str) -> Optional[DriveItem]: ...

    def create_folder(self, name: str, parent_id: str) -> DriveItem: ...

    def upload_file(self, local_path: Path, name: str, parent_id: str) -> DriveItem: ...

    def update_file(self, local_path: Path, file_id: str) -> DriveItem: ...


def extract_file_id(url_or_id: str) -> str:
    """Accept a Drive file URL (any of the usual shapes) or a bare id.

    Covers `/file/d/<id>/view`, `/folders/<id>`, `?id=<id>`/`&id=<id>`, and
    a bare id. Raises DriveError rather than returning something
    plausible-but-wrong, so a malformed `source_url` cell fails loudly
    instead of downloading someone else's file.
    """
    value = (url_or_id or "").strip()
    if not value:
        raise DriveError("empty Drive URL")

    for pattern in (_FILE_URL_RE, _FOLDER_URL_RE, _ID_QUERY_RE):
        match = pattern.search(value)
        if match:
            return match.group(1)

    if _BARE_ID_RE.match(value):
        return value

    raise DriveError(f"couldn't find a Drive file id in {url_or_id!r}")


def normalize_folder_name(name: str) -> str:
    """Lowercase, collapse non-alphanumerics -- for lenient folder matching.

    `Podcast or Discussion`, `podcast_or_discussion`, and
    `Podcast-Or-Discussion` all normalize to the same key.

    Sinhala/Tamil text is kept: the old ASCII-only filter deleted it, so
    every per-video folder whose name differed only in Tamil/Sinhala matched
    the first one created and the clips of different videos piled into one
    folder. Combining vowel signs are marks (not `str.isalnum()`), so they
    are kept explicitly. Pure-ASCII names normalize exactly as before.
    """
    text = unicodedata.normalize("NFC", str(name).strip().lower())
    text = "".join(ch if unicodedata.category(ch)[0] in "LMN" else "_" for ch in text)
    return re.sub(r"_+", "_", text).strip("_")


def safe_filename(name: str, fallback: str = "file") -> str:
    """Strip path separators and Windows-illegal characters from a Drive
    name so it can be used as a local filename."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", str(name)).strip(" .")
    return cleaned or fallback


def folder_url(folder_id: str) -> str:
    return f"https://drive.google.com/drive/folders/{folder_id}"


def file_url(file_id: str) -> str:
    """The `/file/d/<id>/view` link for a Drive file.

    Only a fallback: an uploaded or listed file normally carries its own
    `web_view_link`. This covers the case where the API answered without
    that field, so a clip row never lands in the sheet with a blank link.
    """
    return f"https://drive.google.com/file/d/{file_id}/view"


def match_folder(children: Iterable[DriveItem], name: str) -> Optional[DriveItem]:
    """Pick the subfolder whose name matches `name` leniently.

    An exact (case-sensitive) name wins over a normalized match, so a
    folder pair like `News` / `news reports` can't resolve ambiguously
    when the caller asked for exactly one of them.
    """
    folders = [item for item in children if item.is_folder]
    for item in folders:
        if item.name == name:
            return item

    target = normalize_folder_name(name)
    for item in folders:
        if normalize_folder_name(item.name) == target:
            return item
    return None


def resolve_folder_path(store: DriveStore, root_id: str, parts: List[str]) -> Optional[DriveItem]:
    """Walk `parts` down from `root_id`, returning the final folder or None."""
    current = DriveItem(id=root_id, name="", mime_type=FOLDER_MIME_TYPE)
    for part in parts:
        found = store.find_folder(part, current.id)
        if found is None:
            return None
        current = found
    return current


def ensure_folder_path(store: DriveStore, root_id: str, parts: List[str], create: bool = True) -> DriveItem:
    """Like `resolve_folder_path`, creating missing levels when `create`.

    With `create=False` a missing level raises DriveError naming the exact
    part that's missing -- the safer default for the language/genre levels,
    where a typo should surface as an error rather than as a new stray
    folder in the corpus tree.
    """
    current = DriveItem(id=root_id, name="", mime_type=FOLDER_MIME_TYPE)
    walked: List[str] = []
    for part in parts:
        walked.append(part)
        found = store.find_folder(part, current.id)
        if found is None:
            if not create:
                raise DriveError(f"Drive folder {'/'.join(walked)!r} not found (and creation is disabled)")
            found = store.create_folder(part, current.id)
            logger.info("created Drive folder %s", "/".join(walked))
        current = found
    return current


class GoogleDriveStore:
    """Real Drive API-backed implementation of DriveStore."""

    def __init__(self, credentials_path: Path, token_path: Path, scopes: List[str]):
        self._credentials_path = credentials_path
        self._token_path = token_path
        self._scopes = scopes
        
        # Folder lookups repeat constantly across rows of one run (every
        # Tamil/news row resolves the same two folders), and folders are
        # only ever created by this process, so caching them is safe
        # within a run and saves a Drive round trip per row.
        self._folder_cache: Dict[tuple, DriveItem] = {}
        
        import threading
        self._local = threading.local()

    @property
    def _service(self):
        """Lazy, thread-local Google API service.
        
        The underlying httplib2.Http object is strictly not thread-safe and 
        will cause segmentation faults or SSL corruption if shared across threads.
        """
        if not hasattr(self._local, "service"):
            from src.integrations.google_auth import build_service
            self._local.service = build_service("drive", "v3", self._credentials_path, self._token_path, self._scopes)
        return self._local.service

    @staticmethod
    def _query_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")

    @staticmethod
    def _item(payload: Dict[str, Any]) -> DriveItem:
        return DriveItem(
            id=payload["id"],
            name=payload.get("name", ""),
            mime_type=payload.get("mimeType", ""),
            size=int(payload.get("size") or 0),
            web_view_link=payload.get("webViewLink", ""),
        )

    def get_item(self, file_id: str) -> DriveItem:
        try:
            payload = (
                self._service.files()
                .get(fileId=file_id, fields="id,name,mimeType,size,webViewLink")
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise DriveError(f"failed to read Drive file {file_id}: {exc}") from exc
        return self._item(payload)

    def download_file(self, file_id: str, dest_path: Path) -> None:
        MediaIoBaseDownload = _media_class("MediaIoBaseDownload")

        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            request = self._service.files().get_media(fileId=file_id)
            with io.FileIO(str(dest_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
        except Exception as exc:
            # A partial file left behind would sail through stage2 as a
            # "corrupt" drop instead of an honest download failure.
            if dest_path.exists():
                dest_path.unlink()
            raise DriveError(f"failed to download Drive file {file_id}: {exc}") from exc

    def _iter_children(self, folder_id: str, extra_query: str = "") -> Iterator[Dict[str, Any]]:
        query = f"'{self._query_value(folder_id)}' in parents and trashed = false"
        if extra_query:
            query = f"{query} and {extra_query}"

        page_token = None
        while True:
            try:
                response = (
                    self._service.files()
                    .list(
                        q=query,
                        fields="nextPageToken, files(id, name, mimeType, size, webViewLink)",
                        pageToken=page_token,
                        pageSize=1000,
                    )
                    .execute(num_retries=API_RETRIES)
                )
            except Exception as exc:
                raise DriveError(f"failed to list Drive folder {folder_id}: {exc}") from exc

            yield from response.get("files", [])
            page_token = response.get("nextPageToken")
            if not page_token:
                return

    def list_children(self, folder_id: str) -> List[DriveItem]:
        return [self._item(payload) for payload in self._iter_children(folder_id)]

    def find_folder(self, name: str, parent_id: str) -> Optional[DriveItem]:
        cache_key = (parent_id, normalize_folder_name(name))
        cached = self._folder_cache.get(cache_key)
        if cached is not None:
            return cached

        subfolders = [
            self._item(payload)
            for payload in self._iter_children(parent_id, f"mimeType = '{FOLDER_MIME_TYPE}'")
        ]
        found = match_folder(subfolders, name)
        if found is not None:
            self._folder_cache[cache_key] = found
        return found

    def create_folder(self, name: str, parent_id: str) -> DriveItem:
        try:
            payload = (
                self._service.files()
                .create(
                    body={"name": name, "mimeType": FOLDER_MIME_TYPE, "parents": [parent_id]},
                    fields="id,name,mimeType,webViewLink",
                )
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise DriveError(f"failed to create Drive folder {name!r} under {parent_id}: {exc}") from exc

        item = self._item(payload)
        self._folder_cache[(parent_id, normalize_folder_name(name))] = item
        return item

    def upload_file(self, local_path: Path, name: str, parent_id: str) -> DriveItem:
        MediaFileUpload = _media_class("MediaFileUpload")

        local_path = Path(local_path)
        try:
            media = MediaFileUpload(str(local_path), resumable=True)
            payload = (
                self._service.files()
                .create(
                    body={"name": name, "parents": [parent_id]},
                    media_body=media,
                    fields="id,name,mimeType,size,webViewLink",
                )
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise DriveError(f"failed to upload {local_path} to Drive folder {parent_id}: {exc}") from exc
        return self._item(payload)

    def update_file(self, local_path: Path, file_id: str) -> DriveItem:
        """Replace an existing Drive file's content in place, keeping its id.

        Used for the metadata sidecar, which a resumed run needs to
        *refresh* rather than upload a second copy of -- Drive happily
        allows two files with the same name in one folder, so an
        upload-only path would leave the folder holding two conflicting
        `clips.jsonl` files.
        """
        MediaFileUpload = _media_class("MediaFileUpload")

        local_path = Path(local_path)
        try:
            media = MediaFileUpload(str(local_path), resumable=True)
            payload = (
                self._service.files()
                .update(fileId=file_id, media_body=media, fields="id,name,mimeType,size,webViewLink")
                .execute(num_retries=API_RETRIES)
            )
        except Exception as exc:
            raise DriveError(f"failed to update Drive file {file_id} from {local_path}: {exc}") from exc
        return self._item(payload)
