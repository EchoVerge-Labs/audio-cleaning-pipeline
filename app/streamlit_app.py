"""Streamlit frontend for the Sinhala/Tamil audio-cleaning pipeline.

Run with: streamlit run app/streamlit_app.py

Takes one of three inputs:

- the tracking spreadsheet (stage0 picks every row whose preprocess_check
  is unset -> stage2 ... stage9 -> stage10 uploads each video's clips to
  Pre Processed Data/<Language>/<Genre>/, appends a row per clip to
  Pre-Processed-<Language>, and ticks the source row);
- a Google Drive folder link (stage1 dedup -> stage2 ... stage9);
- a zip of audio files (stage1 is skipped -- its dedup keys off scraped
  Drive filenames, which a zip upload has no reason to follow -- straight
  into stage2 ... stage9).

Each pipeline stage is shown live as pending, running, completed, skipped,
or failed. Stages that don't apply to the chosen input are shown skipped
with the reason rather than hidden. The manual spot-check from CLAUDE.md
is still a human step and belongs before stage 10's publish; this app
doesn't automate it.

Each implemented stage also gets a "Rerun" button so a later stage (e.g.
stage4's segmentation config) can be re-tuned and continued from that
point against whatever the previous stage already wrote to disk, without
re-running Drive downloads or earlier stages every time. "Refresh"
re-syncs the displayed status of every stage with what's actually on disk
for the current run (e.g. if a stage was rerun, or run from the CLI
directly against the same run_dir).
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

# Add the project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.pipeline_runner import (
    STAGE0_CONFIG_PATH,
    STAGE_BY_KEY,
    STAGES,
    PipelineError,
    build_stage_configs,
    run_pipeline,
    stage_rerun_ready,
    stages_for,
)
from src.stage0_sheet_intake.sheet_intake import load_config as load_stage0_config

st.set_page_config(page_title="Audio Cleaning Pipeline", page_icon="🎧", layout="centered")

st.title("🎧 Sinhala/Tamil Audio Cleaning Pipeline")
st.caption("Clean scraped YouTube audio into a versioned corpus for self-supervised speech pretraining.")

youtube_tab, worldspeech_tab = st.tabs(["YouTube Pipeline", "WorldSpeech Import"])
with worldspeech_tab:
    from app.worldspeech_tab import render

    render()

with youtube_tab:
    if "run_state" not in st.session_state:
        st.session_state.run_state = None

    def _last_stage_for(input_kind: str):
        """The final stage this input kind actually reaches -- what the
        completion message names. A sheet run ends at stage 10's publish; a
        drive or zip run ends at stage 9."""
        return max(stages_for(input_kind), key=lambda s: s.number)


    def _pending_stage_status() -> dict:
        return {s.key: {"state": "pending", "summary": None, "message": None} for s in STAGES}


    # The form choices a run was started with, saved next to its outputs.
    # "Resume Run" must rebuild configs from these, not from the form: after a
    # page reload or app restart the form is back at its defaults (every tab,
    # every genre, 1 row per genre), and a stage 0 rerun on a resumed run would
    # otherwise silently intake a different set of rows than the run started
    # with -- rewriting the manifest while the first attempt's downloads stay
    # on disk.
    RUN_PARAMS_FILENAME = "run_params.json"


    def _save_run_params(run_dir: Path, params: dict) -> None:
        (run_dir / RUN_PARAMS_FILENAME).write_text(json.dumps(params, indent=2), encoding="utf-8")


    def _load_run_params(run_dir: Path) -> dict | None:
        path = run_dir / RUN_PARAMS_FILENAME
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


    def _count_jsonl(path: Path) -> int:
        if not path.exists():
            return 0
        return sum(1 for line in path.read_text().splitlines() if line.strip())


    def _stage_output_manifest_path(config: dict) -> Path:
        # stage1/stage2 write their output to "manifest_path" (they have no
        # upstream manifest); stage3+ read "manifest_path" as input and write
        # "output_manifest_path".
        key = "output_manifest_path" if "output_manifest_path" in config else "manifest_path"
        return Path(config[key])


    def _last_done_stage(run_state: dict):
        """The furthest-along implemented stage currently marked done, for the
        final-manifest preview -- so the preview always reflects the last
        stage actually implemented instead of a hardcoded stage number."""
        done = None
        for stage in STAGES:
            if stage.implemented and run_state["stage_status"][stage.key]["state"] == "done":
                done = stage
        return done


    def _sync_stage_status_from_disk(run_state: dict) -> None:
        """Overwrite each implemented stage's displayed status with whatever
        its output manifest/dropped-log on disk say right now."""
        for stage in STAGES:
            config = run_state["configs"].get(stage.key)
            if not stage.implemented or not config:
                continue
            manifest_path = _stage_output_manifest_path(config)
            if not manifest_path.exists():
                continue
            passed = _count_jsonl(manifest_path)
            dropped = _count_jsonl(Path(config["dropped_log_path"]))
            run_state["stage_status"][stage.key] = {
                "state": "done",
                "summary": {"passed": passed, "dropped": dropped, "total": passed + dropped},
                "message": None,
            }


    def _stage_line(stage, status: dict) -> str:
        if not stage.implemented:
            return f"🚧 **Stage {stage.number} — {stage.name}** (not yet implemented)  \n{stage.description}"

        state = status["state"]
        if state == "running":
            return f"🔄 **Stage {stage.number} — {stage.name}**: running…"
        if state == "done":
            s = status["summary"] or {}
            return (
                f"✅ **Stage {stage.number} — {stage.name}**: done — "
                f"{s.get('passed', '?')} passed, {s.get('dropped', '?')} dropped, {s.get('total', '?')} total"
            )
        if state == "skipped":
            return f"⏭️ **Stage {stage.number} — {stage.name}**: {status.get('message') or 'skipped'}"
        if state == "failed":
            return f"❌ **Stage {stage.number} — {stage.name}**: failed — {status.get('message')}"
        return f"⏳ **Stage {stage.number} — {stage.name}**  \n{stage.description}"


    # --- input area ---

    INPUT_LABELS = {
        "Tracking sheet": "sheet",
        "Google Drive folder": "drive",
        "Zip file upload": "zip",
    }

    input_kind_label = st.radio("Input source", list(INPUT_LABELS), horizontal=True)
    input_kind = INPUT_LABELS[input_kind_label]

    drive_folder_url = ""
    uploaded_zip = None
    sheet_tabs: list[str] = []
    allowed_genres: list[str] | None = None
    genre_max_rows: dict[str, int] | None = None

    # All genre folder names that exist under Sinhala/ and Tamil/ in Drive.
    from src.worldspeech.config import genres

    KNOWN_GENRES = genres()


    def _warn_missing_client_secret() -> None:
        if not Path("secrets/drive_client_secret.json").exists():
            st.warning(
                "No OAuth client secret found at `secrets/drive_client_secret.json`. Create an OAuth "
                "client ID (Desktop app type) in Google Cloud Console and save it there before running -- "
                "the first run will open a browser tab for consent."
            )


    if input_kind == "sheet":
        st.caption(
            "Reads the spreadsheet configured in `configs/stage0.yaml`, takes every row whose "
            "**preprocess_check** is still unset, and after cleaning uploads each video's clips to "
            "`Pre Processed Data/<Language>/<Genre>/` — then appends one row per clip to "
            "**Pre-Processed-<Language>** and ticks **preprocess_check** on the source row."
        )
        # Options come from configs/stage0.yaml's sheet_tabs rather than being
        # hardcoded here, so adding a language to the corpus is still a config
        # change. Free text stays allowed (accept_new_options) for a one-off
        # tab that isn't in the config yet.
        configured_tabs = [str(t) for t in (load_stage0_config(STAGE0_CONFIG_PATH).get("sheet_tabs") or [])]
        sheet_tabs = st.multiselect(
            "Tabs to read",
            options=configured_tabs,
            default=configured_tabs,
            help=(
                "Which language's tab this run takes rows from. Clearing the box reads every tab in the "
                "spreadsheet, which also means the ones that aren't tracking sheets."
            ),
            accept_new_options=True,
        )
        # Genre filter — default = all genres selected (same behaviour as before).
        # Deselect one or more to process only specific genres this run.
        selected_genres = st.multiselect(
            "Genres to process",
            options=KNOWN_GENRES,
            default=KNOWN_GENRES,
            help=(
                "Limit this run to specific genres. Only rows whose genre matches "
                "a selected entry will be downloaded and cleaned. Rows with other genres "
                "are skipped and logged to dropped.jsonl with reason 'genre_not_selected'. "
                "Leave all selected to process every genre (the default)."
            ),
        )
        # Pass None when everything is selected (no filtering needed) so the
        # stage 0 fast-path (no filter object to build) is preserved.
        allowed_genres = None if set(selected_genres) == set(KNOWN_GENRES) else selected_genres

        # Per-genre row limits.
        # Default is 1 per genre -- keeps the "safe thing is the easy thing"
        # principle: a first run against a live sheet processes 1 row per genre,
        # so a misconfigured genre or language shows up on a single video, not a
        # hundred.
        genres_to_show = selected_genres if selected_genres else KNOWN_GENRES
        st.markdown("**Rows to process per genre this run**")
        _genre_cols_per_row = 3
        _genre_rows: dict[str, int] = {}
        for _i in range(0, len(genres_to_show), _genre_cols_per_row):
            _batch = genres_to_show[_i : _i + _genre_cols_per_row]
            _cols = st.columns(_genre_cols_per_row)
            for _j, _genre in enumerate(_batch):
                _genre_rows[_genre] = _cols[_j].number_input(
                    _genre,
                    min_value=1,
                    value=1,
                    step=1,
                    key=f"genre_rows_{_genre}",
                    help=f"How many pending {_genre!r} rows to process this run.",
                )
        genre_max_rows = _genre_rows
        _warn_missing_client_secret()
    elif input_kind == "drive":
        drive_folder_url = st.text_input(
            "Google Drive folder URL", placeholder="https://drive.google.com/drive/folders/..."
        )
        st.caption(
            "Stage 10 (publish + sheet writeback) is skipped for folder runs: without a sheet row there's "
            "no language/genre, so there's no folder to publish the clips into."
        )
        _warn_missing_client_secret()
    else:
        uploaded_zip = st.file_uploader("Zip file of audio", type=["zip"])
        st.caption(
            "Stage 1 (video-level dedup) is skipped for zip uploads, since it dedups by parsing "
            "scraped Drive filenames -- processing starts at stage 2. Stage 10 is skipped too, for the "
            "same reason as a folder run."
        )

    if input_kind == "sheet":
        can_run = True
    elif input_kind == "drive":
        can_run = bool(drive_folder_url)
    else:
        can_run = uploaded_zip is not None

    # --- run / refresh, right after the URL/upload area ---

    run_col, refresh_col, resume_col1, resume_col2 = st.columns([2, 2, 2, 2])
    run_clicked = run_col.button("▶️ Run pipeline", type="primary", disabled=not can_run, use_container_width=True)
    refresh_clicked = refresh_col.button(
        "🔄 Refresh", disabled=st.session_state.run_state is None, use_container_width=True
    )
    with resume_col1:
        resume_id = st.text_input("Run ID", placeholder="e.g. 583ad96d", label_visibility="collapsed")
    with resume_col2:
        resume_clicked = st.button("Resume Run", disabled=not resume_id, use_container_width=True)

    dry_run = st.checkbox(
        "Dry run", value=False, help="Preview what each stage would do without moving, downloading, or writing files."
    )

    if resume_clicked and resume_id:
        run_dir = Path("data/runs") / resume_id
        if not run_dir.exists():
            st.error(f"Run directory {run_dir} not found")
        else:
            saved = _load_run_params(run_dir)
            if saved is not None:
                params = saved
                message = (
                    "success",
                    f"Resumed run {resume_id} with the settings it was started with "
                    f"(tabs: {params.get('sheet_tabs') or 'all'}, genres: {params.get('allowed_genres') or 'all'}, "
                    f"rows per genre: {params.get('genre_max_rows') or 'no limit'}) -- the form above is ignored. "
                    "Click Refresh to sync progress.",
                )
            else:
                # Runs started before the settings were saved: the form is all
                # there is, and it may not match what the run actually used.
                params = {
                    "input_kind": input_kind,
                    "drive_folder_url": drive_folder_url,
                    "sheet_tabs": sheet_tabs,
                    "allowed_genres": allowed_genres,
                    "genre_max_rows": genre_max_rows,
                }
                message = (
                    "warning",
                    f"Resumed run {resume_id}, but it has no saved {RUN_PARAMS_FILENAME}, so it's using the form's "
                    "current settings. Don't rerun stage 0 on it unless the form matches what the run was started with.",
                )
            st.session_state.run_state = {
                "run_id": resume_id,
                "run_dir": run_dir,
                "input_kind": params["input_kind"],
                "drive_folder_url": params["drive_folder_url"],
                "zip_path": run_dir / "upload.zip" if (run_dir / "upload.zip").exists() else None,
                "dry_run": dry_run,
                "configs": build_stage_configs(
                    run_dir,
                    params["drive_folder_url"],
                    input_kind=params["input_kind"],
                    sheet_tabs=params["sheet_tabs"],
                    allowed_genres=params["allowed_genres"],
                    genre_max_rows=params["genre_max_rows"],
                ),
                "stage_status": _pending_stage_status(),
                "last_message": message,
            }
            st.rerun()

    if run_clicked:
        run_id = uuid.uuid4().hex[:8]
        run_dir = Path("data/runs") / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        zip_path = None
        if uploaded_zip is not None:
            zip_path = run_dir / "upload.zip"
            zip_path.write_bytes(uploaded_zip.getvalue())

        _save_run_params(
            run_dir,
            {
                "input_kind": input_kind,
                "drive_folder_url": drive_folder_url,
                "sheet_tabs": sheet_tabs,
                "allowed_genres": allowed_genres,
                "genre_max_rows": genre_max_rows,
            },
        )

        st.session_state.run_state = {
            "run_id": run_id,
            "run_dir": run_dir,
            "input_kind": input_kind,
            "drive_folder_url": drive_folder_url,
            "zip_path": zip_path,
            "dry_run": dry_run,
            "configs": build_stage_configs(
                run_dir,
                drive_folder_url,
                input_kind=input_kind,
                sheet_tabs=sheet_tabs,
                allowed_genres=allowed_genres,
                genre_max_rows=genre_max_rows,
            ),
            "stage_status": _pending_stage_status(),
            "last_message": None,
        }
        st.info(f"Run ID: `{run_id}` — outputs under `{run_dir}`")
    elif refresh_clicked and st.session_state.run_state is not None:
        _sync_stage_status_from_disk(st.session_state.run_state)

    run_state = st.session_state.run_state

    if run_state is not None and run_state.get("last_message") is not None:
        kind, text = run_state["last_message"]
        getattr(st, kind)(text)
        run_state["last_message"] = None

    st.divider()
    st.subheader("Pipeline progress")

    placeholders = {}
    rerun_clicked_stage = None

    for stage in STAGES:
        status = run_state["stage_status"][stage.key] if run_state else {"state": "pending", "summary": None, "message": None}
        col_text, col_button = st.columns([5, 1])
        placeholders[stage.key] = col_text.empty()
        placeholders[stage.key].markdown(_stage_line(stage, status))

        if stage.implemented:
            ready = run_state is not None and stage_rerun_ready(
                stage.key, run_state["run_dir"], run_state["configs"], run_state["input_kind"]
            )
            if col_button.button("🔁 Rerun", key=f"rerun_{stage.key}", disabled=not ready, use_container_width=True):
                rerun_clicked_stage = stage.key

    if run_clicked:
        zip_path = run_state["zip_path"]

        def mark_running(key: str) -> None:
            run_state["stage_status"][key] = {"state": "running", "summary": None, "message": None}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        def mark_done(key: str, summary: dict) -> None:
            run_state["stage_status"][key] = {"state": "done", "summary": summary, "message": None}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        def mark_skipped(key: str, reason: str) -> None:
            run_state["stage_status"][key] = {"state": "skipped", "summary": None, "message": reason}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        try:
            with st.spinner("Running pipeline…"):
                run_pipeline(
                    run_dir=run_state["run_dir"],
                    input_kind=input_kind,
                    drive_folder_url=drive_folder_url,
                    zip_path=zip_path,
                    dry_run=dry_run,
                    # The configs built when the run started already carry the
                    # sheet/tab/row-limit choices, so reuse them instead of
                    # rebuilding and risking a different set mid-run.
                    configs=run_state["configs"],
                    on_stage_start=mark_running,
                    on_stage_done=mark_done,
                    on_stage_skipped=mark_skipped,
                )
        except PipelineError as exc:
            stage = STAGE_BY_KEY[exc.stage_key]
            run_state["stage_status"][exc.stage_key] = {"state": "failed", "summary": None, "message": str(exc)}
            run_state["last_message"] = ("error", f"Pipeline stopped at stage {stage.number} ({stage.name}): {exc}")
        else:
            last_stage = _last_stage_for(input_kind)
            run_state["last_message"] = (
                "success",
                f"Pipeline completed through stage {last_stage.number} ({last_stage.name})."
                + (" (dry run — nothing was written)" if dry_run else ""),
            )

        # Rerun immediately: the per-stage loop above computed each "Rerun"
        # button's enabled state (stage_rerun_ready) before this pipeline run
        # wrote anything to disk, so those buttons are still showing pre-run
        # state. A fresh script pass re-evaluates them against what's now
        # actually on disk.
        st.rerun()

    elif rerun_clicked_stage is not None:
        stage = STAGE_BY_KEY[rerun_clicked_stage]
        run_state["stage_status"][rerun_clicked_stage] = {"state": "running", "summary": None, "message": None}
        placeholders[rerun_clicked_stage].markdown(_stage_line(stage, run_state["stage_status"][rerun_clicked_stage]))

        def mark_running(key: str) -> None:
            run_state["stage_status"][key] = {"state": "running", "summary": None, "message": None}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        def mark_done(key: str, summary: dict) -> None:
            run_state["stage_status"][key] = {"state": "done", "summary": summary, "message": None}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        def mark_skipped(key: str, reason: str) -> None:
            run_state["stage_status"][key] = {"state": "skipped", "summary": None, "message": reason}
            placeholders[key].markdown(_stage_line(STAGE_BY_KEY[key], run_state["stage_status"][key]))

        try:
            with st.spinner(f"Continuing from stage {stage.number} — {stage.name}…"):
                run_pipeline(
                    run_dir=run_state["run_dir"],
                    input_kind=run_state["input_kind"],
                    drive_folder_url=run_state["drive_folder_url"],
                    zip_path=run_state["zip_path"],
                    dry_run=run_state["dry_run"],
                    configs=run_state["configs"],
                    start_stage_key=rerun_clicked_stage,
                    on_stage_start=mark_running,
                    on_stage_done=mark_done,
                    on_stage_skipped=mark_skipped,
                )
        except PipelineError as exc:
            failed_stage = STAGE_BY_KEY[exc.stage_key]
            run_state["stage_status"][exc.stage_key] = {"state": "failed", "summary": None, "message": str(exc)}
            run_state["last_message"] = (
                "error",
                f"Pipeline stopped at stage {failed_stage.number} ({failed_stage.name}): {exc}",
            )
        else:
            last_stage = _last_stage_for(run_state["input_kind"])
            run_state["last_message"] = (
                "success",
                f"Pipeline continued from stage {stage.number} through stage {last_stage.number} ({last_stage.name}).",
            )

        # Same reasoning as the full-pipeline-run branch above: force a fresh
        # pass so every stage's "Rerun" button re-evaluates against the disk
        # state this continued run just produced (e.g. a stage further down the list
        # becomes rerun-able the moment this one's output lands).
        st.rerun()

    # --- final-manifest preview, kept in sync with whatever's on disk for the current run ---

    if run_state is not None and not run_state["dry_run"]:
        preview_stage = _last_done_stage(run_state)
        if preview_stage is not None:
            preview_manifest = _stage_output_manifest_path(run_state["configs"][preview_stage.key])
            if preview_manifest.exists():
                records = [json.loads(line) for line in preview_manifest.read_text().splitlines() if line.strip()]
                if records:
                    with st.expander(
                        f"Preview: {len(records)} clip(s) in the stage {preview_stage.number} "
                        f"({preview_stage.name}) manifest"
                    ):
                        preview_records = [
                            {
                                **record,
                                "langid_top": str(record.get("langid_top") or ""),
                            }
                            for record in records[:50]
                        ]
                        st.dataframe(preview_records)
