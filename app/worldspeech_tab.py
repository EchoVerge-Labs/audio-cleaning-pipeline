"""WorldSpeech controls and explicit manual review, using existing Streamlit patterns."""

from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path

import streamlit as st
from yaml import YAMLError

from src.worldspeech.config import genres, load_config
from src.worldspeech.intake import inspect_dataset
from src.worldspeech.io import read_manifest
from src.worldspeech.pipeline import (
    enabled_stages,
    publish_approved,
    resolve_run_dir,
    run_pipeline,
)


def render():
    try:
        config = load_config()
    except (OSError, ValueError, KeyError, YAMLError) as exc:
        st.error(f"WorldSpeech configuration needs attention: {exc}")
        return
    st.subheader("WorldSpeech Import")
    st.caption("disco-eth/WorldSpeech · train · source segments stay intact")
    language = st.selectbox(
        "Language",
        list(config["dataset"]["languages"]),
        index=list(config["dataset"]["languages"]).index(config["dataset"]["language_config"]),
        format_func=lambda key: f"{config['dataset']['languages'][key]['language']} ({key})",
        key="ws_language",
    )
    config["dataset"]["language_config"] = language
    left, right = st.columns(2)
    config["selection"]["target_hours"] = left.number_input(
        "Target hours", min_value=0.001, value=float(config["selection"]["target_hours"]), key="ws_hours"
    )
    config["selection"]["random_seed"] = right.number_input(
        "Random seed", min_value=0, value=int(config["selection"]["random_seed"]), key="ws_seed"
    )
    cap = st.checkbox(
        "Limit source record count", value=config["selection"]["max_records"] is not None, key="ws_cap"
    )
    maximum = st.number_input(
        "Maximum records",
        min_value=1,
        value=config["selection"]["max_records"] or 1,
        disabled=not cap,
        key="ws_max",
    )
    config["selection"]["max_records"] = maximum if cap else None
    config["paths"]["working_dir"] = st.text_input(
        "Working directory", config["paths"]["working_dir"], key="ws_work"
    )
    config["paths"]["cache_dir"] = st.text_input(
        "Cache directory", config["paths"]["cache_dir"], key="ws_cache"
    )
    config["reuse_cache"] = st.checkbox("Reuse cached files", value=config["reuse_cache"], key="ws_reuse")
    vocabulary = genres(Path(config["paths"]["genre_config"]))
    config["publishing"]["genre"] = st.selectbox(
        "Final genre", vocabulary, index=vocabulary.index(config["publishing"]["genre"]), key="ws_genre"
    )
    with st.expander("Session/date filters (optional)"):
        for key, label in [("date_from", "From date (YYYY-MM-DD)"), ("date_to", "To date (YYYY-MM-DD)")]:
            config["selection"][key] = (
                st.text_input(label, value=str(config["selection"].get(key) or ""), key=f"ws_{key}").strip()
                or None
            )
        dates = st.text_input(
            "Session dates (comma separated YYYY-MM-DD)",
            value=", ".join(str(d) for d in config["selection"]["session_dates"]),
            key="ws_sessions",
        )
        config["selection"]["session_dates"] = [d.strip() for d in dates.split(",") if d.strip()]
    st.checkbox(
        "Format normalization · 16 kHz / mono / PCM16 WAV / project LUFS",
        value=True,
        disabled=True,
        key="ws_format",
    )
    config["speech_validation"] = st.checkbox(
        "Speech validation", value=config["speech_validation"], key="ws_speech"
    )
    config["speech"]["detect_gender"] = st.checkbox(
        "Detect speaker gender", value=config["speech"].get("detect_gender", False), key="ws_gender"
    )
    config["language_tagging"] = st.checkbox(
        "Language tagging", value=config["language_tagging"], key="ws_langid"
    )
    config["diarization"] = st.checkbox(
        "Speaker diarization", value=config.get("diarization", False), key="ws_diarization"
    )
    config["dedup"]["enabled"] = st.checkbox(
        "Segment deduplication", value=config["dedup"]["enabled"], key="ws_dedup"
    )
    scope = st.selectbox(
        "Compare against",
        ["Existing corpus + selected records", "Selected WorldSpeech records only"],
        index=0 if config["dedup"]["scope"] == "corpus" else 1,
        key="ws_scope",
    )
    config["dedup"]["scope"] = "corpus" if scope.startswith("Existing") else "selected"
    st.caption(
        "Corpus mode indexes existing processed Drive audio. First indexing can take time; fingerprints are cached. "
        "The shared fingerprint method detects similarly cut clips; different cut boundaries can be missed."
    )
    inspect_col, run_col = st.columns(2)
    if inspect_col.button("Inspect Dataset", key="ws_inspect"):
        try:
            with st.spinner("Inspecting selected train metadata…"):
                result = inspect_dataset(config)
            st.json(result)
        except Exception as exc:
            st.error(f"Dataset inspection failed: {exc}")
    run_clicked = run_col.button(
        "Run WorldSpeech Pipeline", type="primary", key="ws_run"
    )
    resume_value = st.text_input(
        "WorldSpeech run ID or directory",
        placeholder="e.g. a1b2c3d4e5f6",
        key="ws_resume",
    ).strip()
    restart_options = []
    if resume_value:
        try:
            saved_run = resolve_run_dir(resume_value, config["paths"]["working_dir"])
            restart_options = enabled_stages(load_config(saved_run / "config.yaml"))
        except (OSError, ValueError, KeyError, YAMLError):
            pass
    restart_from = st.selectbox(
        "Restart from stage", restart_options or ["intake"],
        disabled=not restart_options, key="ws_restart_stage",
    )
    st.caption("Restart reruns the selected stage and all later stages using saved settings, "
               "including completed runs. Earlier results are reused; review is rebuilt.")
    restart_clicked = st.button(
        "Restart from stage", disabled=not restart_options, key="ws_restart_run"
    )
    resume_col, review_col = st.columns(2)
    resume_clicked = resume_col.button(
        "Resume Run", disabled=not resume_value, key="ws_resume_run"
    )
    open_review = review_col.button(
        "Open review", disabled=not resume_value, key="ws_open_review"
    )
    selected_run = None
    if resume_clicked or restart_clicked or open_review:
        try:
            selected_run = resolve_run_dir(resume_value, config["paths"]["working_dir"])
            if resume_clicked or restart_clicked:
                config = load_config(selected_run / "config.yaml")
            elif (selected_run / "summary.json").is_file():
                st.session_state.ws_run_dir = str(selected_run)
            else:
                st.error(
                    "This run is unfinished. Use Resume Run to continue processing."
                )
        except (OSError, ValueError, KeyError, YAMLError) as exc:
            st.error(f"Cannot open WorldSpeech run: {exc}")
            resume_clicked = False
            restart_clicked = False
    if run_clicked or resume_clicked or restart_clicked:
        selected_run = (
            selected_run
            or (Path(config["paths"]["working_dir"]) / uuid.uuid4().hex[:12]).resolve()
        )
        st.session_state.ws_last_run_dir = str(selected_run)
        st.info(
            f"Run ID: `{selected_run.name}` — save this ID to resume after an interruption."
        )
        st.caption(str(selected_run))
        progress_bar = st.progress(0, text="Starting WorldSpeech pipeline...")
        stage_field, record_field, indexed_field, elapsed_field = st.columns(4)
        stage_value = stage_field.empty()
        record_value = record_field.empty()
        indexed_value = indexed_field.empty()
        elapsed_value = elapsed_field.empty()
        diagnostic_value = st.empty()
        started_at = time.monotonic()
        stage_order = ["intake", "format"]
        if config["speech_validation"]:
            stage_order.append("speech")
        if config["language_tagging"]:
            stage_order.append("language")
        if config.get("diarization"):
            stage_order.append("diarization")
        if config["dedup"]["enabled"]:
            stage_order.append("dedup")
        stage_labels = {
            "intake": "Dataset intake",
            "format": "Format + loudness",
            "speech": "Speech validation",
            "language": "Language tagging",
            "diarization": "Speaker diarization",
            "corpus_index": "Corpus indexing",
            "dedup": "Segment deduplication",
        }

        def update_progress(stage, values):
            current_stage = stage_labels.get(stage, stage.replace("_", " ").title())
            stage_field_value = f"{stage_order.index(stage) + 1} / {len(stage_order)}" if stage in stage_order else "-"
            stage_value.metric("Stage", current_stage, stage_field_value)
            record = values.get("record")
            records = values.get("records")
            record_value.metric("Records", record or records or 0)
            indexed_value.metric("Corpus indexed", values.get("records", 0) if stage == "corpus_index" else "-")
            elapsed_value.metric("Run elapsed", f"{time.monotonic() - started_at:.0f}s")
            details = values.get("diarization_details")
            if stage == "diarization" and details:
                with diagnostic_value.container():
                    device = details.get("device", "waiting for model")
                    phase = details.get("phase", "starting").replace("_", " ")
                    st.caption(f"Diarization device: {device} | {phase}")
                    if "backend_s" in details:
                        st.caption(
                            f"Model load: {details.get('model_load_s', 0):.2f}s | "
                            f"Last clip backend: {details['backend_s']:.2f}s | "
                            f"Checkpoint: {details.get('cache_s', 0):.3f}s | "
                            f"Audio seconds / processing second: {details.get('audio_seconds_per_second', 0):.2f}"
                        )
                    with st.expander("Diarization runtime details"):
                        st.json(details)
            elif stage != "diarization":
                diagnostic_value.empty()
            if stage in stage_order:
                stage_index = stage_order.index(stage)
                fraction = stage_index / len(stage_order)
                if record and config["selection"].get("max_records"):
                    fraction += min(record / config["selection"]["max_records"], 1) / len(stage_order)
                progress_bar.progress(min(fraction, 1.0), text=f"{current_stage} - record {record or records or 0}")
            else:
                progress_bar.progress(
                    stage_order.index("dedup") / len(stage_order) if "dedup" in stage_order else 0,
                    text=f"{current_stage} - {values.get('records', 0)} items",
                )

        try:
            with st.spinner("Processing WorldSpeech…"):
                result = run_pipeline(
                    config,
                    selected_run,
                    progress=update_progress,
                    resume=resume_clicked or restart_clicked,
                    restart_from=restart_from if restart_clicked else None,
                )
            progress_bar.progress(1.0, text="WorldSpeech pipeline complete")
            st.session_state.ws_run_dir = result["run_dir"]
            st.success("Processing complete. Spot-check the clips below before publishing.")
        except Exception as exc:
            progress_bar.progress(1.0, text="WorldSpeech pipeline stopped")
            st.error(f"WorldSpeech processing stopped: {exc}. Check the working directory and dropped log.")
    if st.session_state.get("ws_last_run_dir"):
        st.caption(
            f"Last processing run: {Path(st.session_state.ws_last_run_dir).name}"
        )
    if not st.session_state.get("ws_run_dir"):
        return
    run_dir = Path(st.session_state.ws_run_dir)
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        records = read_manifest(run_dir / "manifests" / "review.jsonl")
    except (OSError, ValueError) as exc:
        st.error(f"Cannot open review: {exc}")
        return
    st.markdown(f"Reviewing run `{run_dir}`")
    st.code(str(run_dir / "manifests" / "review.jsonl"))
    metrics = [
        ("Source records", summary["source_records"]),
        ("Original hours", summary["original_hours"]),
        ("Processed hours", summary["processed_hours"]),
        ("Dropped clips", summary["dropped_clips"]),
        ("Duplicates", summary["duplicate_clips"]),
        ("Final usable hours", summary["final_usable_hours"]),
    ]
    for start in (0, 3):
        for column, (label, value) in zip(st.columns(3), metrics[start : start + 3]):
            column.metric(label, round(value, 3) if isinstance(value, float) else value)
    st.dataframe(
        [
            {
                key: r.get(key)
                for key in (
                    "source_dataset_id",
                    "duration_s",
                    "matrix_language",
                    "code_mix",
                    "language_review_reason",
                    "detected_language",
                    "language_matches_source",
                    "dnsmos_ovr",
                )
            }
            for r in records
        ]
    )
    run_config = load_config(run_dir / "config.yaml")
    sample = random.Random(run_config["selection"]["random_seed"]).sample(
        records, min(len(records), run_config["review"]["sample_size"])
    )
    with st.expander("Manual spot-check audio"):
        for record in sample:
            st.caption(record["source_dataset_id"])
            st.audio(record["local_path"])
    rejected = st.multiselect(
        "Reject clips after review",
        [r["source_dataset_id"] for r in records],
        key=f"ws_reject_{run_dir.name}",
    )
    approved = st.checkbox(
        "I have spot-checked this run and approve publishing the remaining clips",
        key=f"ws_approve_{run_dir.name}",
    )
    if st.button("Publish Approved Clips", disabled=not approved or not records, key="ws_publish"):
        try:
            with st.spinner("Publishing approved clips to the existing corpus…"):
                result = publish_approved(run_dir, approved=True, rejected_ids=rejected)
            if result["dropped"]:
                st.error("Publishing is incomplete. See dropped.jsonl; retry this run to resume.")
            else:
                st.success("Approved clips published to the existing Drive corpus and processed sheet.")
            st.json(result)
        except Exception as exc:
            st.error(f"Publishing failed: {exc}")
