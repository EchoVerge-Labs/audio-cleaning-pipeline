"""One-time Google OAuth setup for the sheet-driven pipeline.

    python scripts/setup_google_auth.py

Opens a browser, asks you to log in, and caches the token to
secrets/drive_token.json so every later run is non-interactive.

Running this isn't strictly required -- stage 0/1/10 mint the token
themselves on first use -- but doing it up front means the browser
consent happens now rather than in the middle of a long run, and it
surfaces a missing/wrong client secret immediately.

Run it again after widening `scopes` in any configs/stage*.yaml: a
cached token that doesn't cover the requested scopes is detected and
re-consented, but doing it deliberately is less surprising.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.compat import prefer_ipv4  # noqa: E402
from src.integrations.google_auth import DEFAULT_SCOPES, GoogleAuthError, get_credentials  # noqa: E402

CLIENT_SECRET_PATH = Path("secrets/drive_client_secret.json")
TOKEN_PATH = Path("secrets/drive_token.json")


def main() -> int:
    if not CLIENT_SECRET_PATH.exists():
        print(f"ERROR: OAuth client secret not found at {CLIENT_SECRET_PATH}\n")
        print("To get it:")
        print("  1. Go to https://console.cloud.google.com")
        print("  2. Create (or select) a project")
        print("  3. Enable the Google Drive API and the Google Sheets API")
        print("  4. APIs & Services > Credentials > Create OAuth 2.0 Client ID (type: Desktop app)")
        print("  5. Download the JSON")
        print(f"  6. Save it as: {CLIENT_SECRET_PATH}")
        return 1

    print("Requesting scopes:")
    for scope in DEFAULT_SCOPES:
        print(f"  - {scope}")
    print("\nOpening a browser for consent. Log in with the account that owns the Drive folder.\n")

    try:
        get_credentials(CLIENT_SECRET_PATH, TOKEN_PATH, DEFAULT_SCOPES)
    except GoogleAuthError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Done. Token saved to {TOKEN_PATH}\n")
    print("Next:")
    print("  python -m src.stage0_sheet_intake --limit 1 --dry-run   # preflight one sheet row")
    print("  streamlit run app/streamlit_app.py                      # or drive it from the UI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
