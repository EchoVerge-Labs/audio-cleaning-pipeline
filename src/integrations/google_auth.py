"""OAuth credential loading shared by every Google-backed stage.

Stage 1 originally owned this (and still re-exports `get_credentials` for
backwards compatibility), but stage0/stage10 need the same token with a
wider scope set -- reading the tracking spreadsheet and *writing* audio
back into Drive, not just `drive.readonly`. Keeping one loader in one
place means one token file, minted once, that every stage can use.

`google-*` packages are imported inside function bodies only, so this
module stays importable without the `gdrive` extra installed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, List

logger = logging.getLogger(__name__)

# Full Drive (not drive.readonly) is required because stage10 uploads
# processed clips into folders that were created outside this app --
# drive.file only grants access to files the app itself created, so it
# can't see, let alone write into, the existing "Pre Processed Data"
# tree.
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"
SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
DEFAULT_SCOPES: List[str] = [DRIVE_SCOPE, SHEETS_SCOPE]


class GoogleAuthError(Exception):
    """Raised when credentials can't be loaded or don't cover the needed scopes."""


# The `gdrive` extra's packages are imported lazily (see module docstring),
# which means a half-finished `poetry install` surfaces as a bare
# `ModuleNotFoundError` for some transitive dependency -- `pyparsing`,
# `requests_oauthlib`, `uritemplate` -- several frames deep, naming a
# package nobody asked for directly and giving no hint what to do. These
# helpers translate any of them into the one instruction that fixes it.
_INSTALL_HINT = (
    "The Google API client libraries aren't fully installed (missing {module!r}).\n"
    "Install the gdrive extra and its dependencies:\n"
    "    poetry install -E gdrive\n"
    "If you've already run that, the install was likely interrupted -- check with\n"
    "`poetry run pip check` and re-run the install to completion."
)


def _import_error(exc: ModuleNotFoundError) -> GoogleAuthError:
    return GoogleAuthError(_INSTALL_HINT.format(module=exc.name or "a Google API dependency"))


def _granted_scopes(token_path: Path) -> set[str]:
    """Scopes the cached token was actually minted with.

    `Credentials.from_authorized_user_file(path, scopes)` takes the caller's
    scope list at face value and doesn't check it against what the token
    file says was granted -- so a token minted for `drive.readonly` loads
    fine and only fails later, deep in a stage, as an opaque 403. Reading
    the file's own `scopes` key up front lets us re-consent instead.
    """
    try:
        data = json.loads(Path(token_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return set(data.get("scopes") or [])


def get_credentials(credentials_path: Path, token_path: Path, scopes: Iterable[str]) -> Any:
    """Load a cached OAuth token, refreshing it or running the installed-app
    consent flow (opens a browser) if needed. Caches the resulting token to
    `token_path` so later runs are non-interactive.

    Re-runs consent when the cached token doesn't cover every requested
    scope, so widening `scopes` (e.g. adding Sheets access) upgrades the
    token instead of failing at the first API call.
    """
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ModuleNotFoundError as exc:
        raise _import_error(exc) from exc

    credentials_path = Path(credentials_path)
    token_path = Path(token_path)
    scopes = list(scopes)

    creds = None
    if token_path.exists():
        if set(scopes).issubset(_granted_scopes(token_path)):
            creds = Credentials.from_authorized_user_file(str(token_path), scopes)
        else:
            logger.warning(
                "cached token at %s doesn't cover the requested scopes (%s); re-running consent",
                token_path,
                ", ".join(scopes),
            )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not credentials_path.exists():
                raise GoogleAuthError(
                    f"OAuth client secret not found at {credentials_path}. Download an OAuth "
                    'client ID (type "Desktop app") from Google Cloud Console and save it there.'
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), scopes)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return creds


def build_service(api: str, version: str, credentials_path: Path, token_path: Path, scopes: Iterable[str]) -> Any:
    try:
        from googleapiclient.discovery import build
    except ModuleNotFoundError as exc:
        raise _import_error(exc) from exc

    creds = get_credentials(Path(credentials_path), Path(token_path), scopes)
    # cache_discovery=False: the default file cache needs oauth2client,
    # which isn't a dependency here and only produces a noisy warning.
    return build(api, version, credentials=creds, cache_discovery=False)
