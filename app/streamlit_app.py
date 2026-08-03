"""Streamlit frontend for the Sinhala/Tamil audio-cleaning pipeline.

Run with: streamlit run app/streamlit_app.py

Takes either a Google Drive folder link (stage1 dedup -> stage2 -> stage3
-> stage4) or a zip of audio files (stage1 is skipped -- its dedup keys
off scraped Drive filenames, which a zip upload has no reason to follow --
straight into stage2 -> stage3 -> stage4). Each pipeline stage is shown
live as pending, running, completed, skipped, or failed; stages 5-9 are
visible but marked not-yet-implemented, and stage 10 is the human
spot-check step, which this app doesn't automate.
"""

from __future__ import annotations

import json
import uuid
import sys
from pathlib import Path

# Add the project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.pipeline_runner import STAGE_BY_KEY, STAGES, PipelineError, run_pipeline

st.set_page_config(page_title="Audio Cleaning Pipeline", page_icon="🎧", layout="centered")

st.title("🎧 Sinhala/Tamil Audio Cleaning Pipeline")
st.caption("Clean scraped YouTube audio into a versioned corpus for self-supervised speech pretraining.")

input_kind_label = st.radio("Input source", ["Google Drive folder", "Zip file upload"], horizontal=True)
input_kind = "drive" if input_kind_label == "Google Drive folder" else "zip"

drive_folder_url = ""
uploaded_zip = None

if input_kind == "drive":
    drive_folder_url = st.text_input(
        "Google Drive folder URL", placeholder="https://drive.google.com/drive/folders/..."
    )
    creds_path = Path("secrets/drive_client_secret.json")
    if not creds_path.exists():
        st.warning(
            "No OAuth client secret found at `secrets/drive_client_secret.json`. Create an OAuth "
            "client ID (Desktop app type) in Google Cloud Console and save it there before running -- "
            "the first run will open a browser tab for consent."
        )
else:
    uploaded_zip = st.file_uploader("Zip file of audio", type=["zip"])
    st.caption(
        "Stage 1 (video-level dedup) is skipped for zip uploads, since it dedups by parsing "
        "scraped Drive filenames -- processing starts at stage 2."
    )

dry_run = st.checkbox(
    "Dry run", value=False, help="Preview what each stage would do without moving, downloading, or writing files."
)

can_run = bool(drive_folder_url) if input_kind == "drive" else uploaded_zip is not None

st.divider()
st.subheader("Pipeline progress")

placeholders = {}
for stage in STAGES:
    placeholders[stage.key] = st.empty()
    if stage.implemented:
        placeholders[stage.key].markdown(f"⏳ **Stage {stage.number} — {stage.name}**  \n{stage.description}")
    elif stage.number == 10:
        placeholders[stage.key].markdown(f"🧑‍💻 **Stage {stage.number} — {stage.name}** (manual, outside this app)  \n{stage.description}")
    else:
        placeholders[stage.key].markdown(f"🚧 **Stage {stage.number} — {stage.name}** (not yet implemented)  \n{stage.description}")

run_clicked = st.button("Run pipeline", type="primary", disabled=not can_run)

if run_clicked:
    run_id = uuid.uuid4().hex[:8]
    run_dir = Path("data/runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    st.info(f"Run ID: `{run_id}` — outputs under `{run_dir}`")

    zip_path = None
    if uploaded_zip is not None:
        zip_path = run_dir / "upload.zip"
        zip_path.write_bytes(uploaded_zip.getvalue())

    def mark_running(key: str) -> None:
        stage = STAGE_BY_KEY[key]
        placeholders[key].markdown(f"🔄 **Stage {stage.number} — {stage.name}**: running…")

    def mark_done(key: str, summary: dict) -> None:
        stage = STAGE_BY_KEY[key]
        placeholders[key].markdown(
            f"✅ **Stage {stage.number} — {stage.name}**: done — "
            f"{summary['passed']} passed, {summary['dropped']} dropped, {summary['total']} total"
        )

    def mark_skipped(key: str, reason: str) -> None:
        stage = STAGE_BY_KEY[key]
        placeholders[key].markdown(f"⏭️ **Stage {stage.number} — {stage.name}**: {reason}")

    try:
        with st.spinner("Running pipeline…"):
            results = run_pipeline(
                run_dir=run_dir,
                input_kind=input_kind,
                drive_folder_url=drive_folder_url,
                zip_path=zip_path,
                dry_run=dry_run,
                on_stage_start=mark_running,
                on_stage_done=mark_done,
                on_stage_skipped=mark_skipped,
            )
    except PipelineError as exc:
        stage = STAGE_BY_KEY[exc.stage_key]
        placeholders[exc.stage_key].markdown(f"❌ **Stage {stage.number} — {stage.name}**: failed — {exc}")
        st.error(f"Pipeline stopped at stage {stage.number} ({stage.name}): {exc}")
    else:
        st.success("Pipeline completed through stage 4." + (" (dry run — nothing was written)" if dry_run else ""))
        st.json(results)

        if not dry_run:
            stage4_manifest = run_dir / "manifests" / "stage4_manifest.jsonl"
            if stage4_manifest.exists():
                records = [json.loads(line) for line in stage4_manifest.read_text().splitlines() if line.strip()]
                if records:
                    with st.expander(f"Preview: {len(records)} clip(s) in the final manifest"):
                        st.dataframe(records[:50])
