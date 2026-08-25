"""Check the live spreadsheet against the configs, without writing anything.

    poetry run python scripts/verify_sheet.py

`verify_env.py` answers "do the libraries import"; this answers "does the
sheet still look the way the configs think it does". Both are preflights
for the same run, and this one exists because the tracking sheet is
hand-edited: a renamed header or a missing tab is a config problem that
would otherwise only surface at the very end of an expensive run, when
stage 10 tries to write and can't.

Every call here is a read. Nothing is downloaded, uploaded, or ticked.

Reports, per YouTube-<Language> tab:

- that stage 0 can find `source_url` and `preprocess_check` (without them
  it can't tell which rows are pending);
- which columns stage 10 would tick, and whether `preprocess_drive_link`
  still exists there (it's optional -- YouTube-Sinhala has dropped it);
- that the language maps to a Pre-Processed-* tab, and that every clip
  column resolves in it, including the `clip_row_key` a rerun needs;
- how many rows are pending right now.

Exits non-zero if anything a run would need is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.compat import prefer_ipv4  # noqa: E402
from src.integrations.google_auth import GoogleAuthError  # noqa: E402
from src.integrations.sheets_client import (  # noqa: E402
    GoogleSheetsClient,
    SheetsError,
    is_done,
    resolve_columns,
)
from src.stage0_sheet_intake.sheet_intake import REQUIRED_COLUMNS  # noqa: E402
from src.stage0_sheet_intake.sheet_intake import load_config as load_stage0_config  # noqa: E402
from src.stage10_publish.clip_rows import resolve_clip_tab  # noqa: E402
from src.stage10_publish.publish import WRITEBACK_REQUIRED  # noqa: E402
from src.stage10_publish.publish import load_config as load_stage10_config  # noqa: E402

OK = "  ok   "
BAD = "  FAIL "
NOTE = "  --   "


def main() -> int:
    stage0 = load_stage0_config(Path("configs/stage0.yaml"))
    stage10 = load_stage10_config(Path("configs/stage10.yaml"))

    spreadsheet_id = stage10.get("spreadsheet_id") or stage0.get("spreadsheet_id")
    if not spreadsheet_id:
        print("spreadsheet_id is empty in both configs/stage0.yaml and configs/stage10.yaml")
        return 1

    if stage0.get("prefer_ipv4", True):
        prefer_ipv4()

    try:
        client = GoogleSheetsClient(
            spreadsheet_id=spreadsheet_id,
            credentials_path=Path(stage0["credentials_path"]),
            token_path=Path(stage0["token_path"]),
            scopes=stage0["scopes"],
        )
        tabs = client.list_tabs()
    except (SheetsError, GoogleAuthError) as exc:
        print(f"couldn't open the spreadsheet: {exc}")
        print("run `poetry run python scripts/setup_google_auth.py` if this is a credentials problem")
        return 1

    print(f"spreadsheet {spreadsheet_id}")
    print(f"{len(tabs)} tab(s): {', '.join(tabs)}\n")

    # Empty sheet_tabs means "scan everything", which is legal but makes
    # this report unbounded; fall back to the tabs that actually exist.
    source_tabs = [t for t in (stage0.get("sheet_tabs") or []) if str(t).strip()] or tabs
    problems = 0

    for tab in source_tabs:
        if tab not in tabs:
            print(f"{BAD} {tab}: no such tab in this spreadsheet")
            problems += 1
            continue

        table = client.read_table(tab)
        if not table.headers:
            print(f"{NOTE} {tab}: empty, skipped")
            continue

        print(f"[{tab}]  {len(table.rows)} row(s)")

        try:
            stage0_resolved = resolve_columns(table, stage0["columns"], REQUIRED_COLUMNS)
        except SheetsError as exc:
            # Only fatal for a tab the config named on purpose; when
            # scanning everything, an overview or notes tab landing here
            # is expected and stage 0 skips it the same way.
            named = bool([t for t in (stage0.get("sheet_tabs") or []) if str(t).strip()])
            print(f"{BAD if named else NOTE} stage 0: {exc}")
            problems += int(named)
            continue

        print(f"{OK} stage 0 can read source_url + preprocess_check")

        writeback = resolve_columns(table, stage10["columns"], WRITEBACK_REQUIRED)
        has_link = "preprocess_drive_link" in writeback
        print(f"{OK} stage 10 ticks {writeback['preprocess_check']!r}")
        print(
            f"{OK if has_link else NOTE} preprocess_drive_link "
            f"{'present, will be written' if has_link else 'absent -- skipped, per-clip links go to the clip tab'}"
        )

        pending = sum(
            1
            for row in table.rows
            if any(row.values.values())
            and not is_done(row.values.get(stage0_resolved["preprocess_check"], ""), stage0["done_values"])
        )
        print(f"{NOTE} {pending} row(s) pending right now")

        # -- the clip tab this tab's rows publish into --------------------
        language = ""
        for candidate in (stage10.get("clip_sheet_tabs") or {}):
            if resolve_clip_tab(candidate, stage10["clip_sheet_tabs"]) and candidate.lower() in tab.lower():
                language = candidate
                break

        clip_tab_name = resolve_clip_tab(language, stage10.get("clip_sheet_tabs") or {})
        if not clip_tab_name:
            print(f"{BAD} no clip_sheet_tabs entry matches {tab!r} -- clip rows wouldn't be written")
            problems += 1
            print()
            continue
        if clip_tab_name not in tabs:
            print(f"{BAD} clip tab {clip_tab_name!r} doesn't exist in this spreadsheet")
            problems += 1
            print()
            continue

        clip_table = client.read_table(clip_tab_name)
        clip_resolved = resolve_columns(clip_table, stage10["clip_columns"], ())
        missing = sorted(set(stage10["clip_columns"]) - set(clip_resolved))
        key = str(stage10["clip_row_key"])

        print(f"{OK} clip rows -> [{clip_tab_name}]  ({len(clip_table.rows)} row(s) already there)")
        print(
            f"{OK if not missing else NOTE} "
            f"{len(clip_resolved)}/{len(stage10['clip_columns'])} clip columns resolve"
            + (f"; no column for: {', '.join(missing)}" if missing else "")
        )
        if key in clip_resolved:
            print(f"{OK} rerun key {key!r} present -- reruns won't duplicate rows")
        else:
            print(f"{BAD} rerun key {key!r} missing from {clip_tab_name!r} -- stage 10 would refuse to append")
            problems += 1

        # Inheriting a column needs it on *both* tabs; one that's only on
        # the clip tab is a derived-only field, which is fine and common.
        inheritable = resolve_columns(table, stage10["clip_columns"], ())
        not_inheritable = sorted(
            set(stage10.get("clip_inherited_columns") or []) - set(inheritable)
        )
        if not_inheritable:
            print(f"{NOTE} inherited but not on this tab, will be blank: {', '.join(not_inheritable)}")

        print()

    if problems:
        print(f"{problems} problem(s) -- fix these before a live run")
        return 1

    print("sheet looks consistent with the configs; nothing was written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
