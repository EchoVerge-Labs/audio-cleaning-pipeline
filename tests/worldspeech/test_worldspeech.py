"""Offline contract tests: real ffmpeg/LUFS, mocked source rows and Google/model services."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.integrations.sheets_client import SheetsError
from src.stage8_dedup_segment.similarity import hamming_similarity
from src.stage10_publish.worldspeech import EXTRA_FIELDS
from src.worldspeech import dedup, intake, pipeline
from src.worldspeech.config import load_config, validate_config
from src.worldspeech.io import read_manifest
from src.worldspeech.manifest_adapter import adapt_record, filename
from tests.fakes import FakeDriveStore, FakeSheetsClient


@pytest.fixture
def config(tmp_path):
    config = load_config()
    config["paths"].update(
        working_dir=str(tmp_path / "runs"),
        cache_dir=str(tmp_path / "cache"),
        dropped_log_path=str(tmp_path / "logs" / "dropped.jsonl"),
    )
    config["dedup"].update(scope="selected", index_path=str(tmp_path / "index.sqlite"))
    config["selection"].update(target_hours=1, shuffle_buffer_size=2)
    return config


def audio_bytes(seconds=2, channels=2, seed=9, rate=24000):
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.03, (int(rate * seconds), channels))
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def source(identifier="lk:2020/001", seconds=2, seed=9):
    return {
        "segment_id": identifier,
        "duration": seconds,
        "session_date": "2020-01-03",
        "source_url": "https://parliament.lk/session/one",
        "source": "parliament_lk",
        "cer": 0.1,
        "snr": 12.0,
        "dnsmos_ovr": 3.0,
        "dnsmos_bak": 3.8,
        "source_start_s": 20,
        "source_end_s": 20 + seconds,
        "audio": {"bytes": audio_bytes(seconds, seed=seed), "path": None},
    }


class Speech:
    def __init__(self, spans=None):
        self.spans = spans or [("speech", 0, 2)]

    def segment(self, path):
        return self.spans


class Language:
    def __init__(self, scores=None):
        self.scores = scores or [("si", 0.7), ("en", 0.25)]

    def classify(self, path, top_k, include=None):
        return self.scores


class Diarization:
    def __init__(self, spans=None):
        self.spans = spans or [(0.0, 1.0, "SPEAKER_00"), (1.0, 2.0, "SPEAKER_01")]

    def diarize(self, path):
        return self.spans


def run(config, **kwargs):
    return pipeline.run_pipeline(
        config,
        rows=kwargs.pop("rows", [source()]),
        speech_backend=kwargs.pop("speech_backend", Speech()),
        langid_backend=kwargs.pop("langid_backend", Language()),
        diarization_backend=kwargs.pop("diarization_backend", Diarization()),
        **kwargs,
    )


def google(config, headers=None):
    drive = FakeDriveStore()
    root = drive.add_folder("Pre Processed Data")
    for language in ("Sinhala", "Tamil"):
        folder = drive.add_folder(language, root.id)
        drive.add_folder("political_speech", folder.id)
    from src.stage10_publish.clip_rows import DEFAULT_CLIP_COLUMNS

    headers = list(dict.fromkeys([*DEFAULT_CLIP_COLUMNS, *EXTRA_FIELDS])) if headers is None else headers
    sheets = FakeSheetsClient({f"Pre-Processed-{language}": [headers] for language in ("Sinhala", "Tamil")})
    return drive, sheets


def publish_settings(run_dir):
    import yaml

    path = Path(run_dir) / "stage_configs.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["publish"]["drive_root_folder_id"] = "root"
    settings["publish"]["spreadsheet_id"] = "fake"
    path.write_text(yaml.safe_dump(settings))


@pytest.mark.parametrize("language,expected", [("si_lk", "Sinhala"), ("ta_lk", "Tamil")])
def test_mapping_provenance_without_transcripts(config, tmp_path, language, expected):
    config["dataset"]["language_config"] = language
    row = source()
    record = adapt_record(row, tmp_path / "source.opus", config, 24000)
    assert record["source_dataset_id"] == row["segment_id"]
    assert record["source_type"] == "worldspeech"
    assert record["source_dataset"] == "disco-eth/WorldSpeech"
    assert record["source_split"] == "train"
    assert record["source_url"] == ""
    assert record["original_source_url"] == row["source_url"]
    assert record["language"] == expected
    assert record["original_sample_rate"] == 24000
    assert record["license"] == "cc-by-nc-4.0"
    assert record["dnsmos_bak"] == 3.8
    assert record["worldspeech_metadata"]["source_start_s"] == 20
    assert "matrix_language" not in record
    assert "speaker_count" not in record
    assert "consent" not in record


def test_filename_safe_stable_and_collision_resistant():
    one = filename({"segment_id": "a/b"}, "si_lk")
    assert one == filename({"segment_id": "a/b"}, "si_lk")
    assert one != filename({"segment_id": "a:b"}, "si_lk")
    assert one != filename({"segment_id": "a/b"}, "ta_lk")
    assert "/" not in one and ":" not in one and one.startswith("ws_si_")


def test_limits_seed_dates(config):
    rows = [{"segment_id": str(i), "duration": 30, "session_date": "2020-01-03"} for i in range(40)]
    config["selection"].update(target_hours=100 / 3600, max_records=2)
    selected = list(intake.selected_rows(rows, config))
    assert len(selected) == 2
    assert selected == list(intake.selected_rows(rows, config))
    config["selection"]["date_from"] = "2020-02-01"
    assert list(intake.selected_rows(rows, config)) == []


def test_invalid_selection_and_schema(config):
    for key, value in [("target_hours", float("nan")), ("max_records", 0)]:
        bad = copy.deepcopy(config)
        bad["selection"][key] = value
        with pytest.raises(ValueError):
            validate_config(bad)
    config["dataset"]["split"] = "test"
    with pytest.raises(ValueError):
        validate_config(config)


def test_cache_reused_without_mutating_source(config):
    row = source()
    path = intake.materialize_audio(row, config)
    before = path.read_bytes()
    assert path == intake.materialize_audio(row, config)
    config["reuse_cache"] = False
    assert path != intake.materialize_audio(row, config)
    assert path.read_bytes() == before


def test_real_30_second_normalization_and_tags(config):
    row = source(seconds=30)
    original = hashlib.sha256(row["audio"]["bytes"]).hexdigest()
    result = run(config, rows=[row])
    (record,) = read_manifest(Path(result["manifest"]))
    info = sf.info(record["local_path"])
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.subtype == "PCM_16" and info.format == "WAV"
    assert info.duration == pytest.approx(30)
    assert record["output_lufs"] == pytest.approx(-23, abs=0.1)
    assert hashlib.sha256(Path(record["original_local_path"]).read_bytes()).hexdigest() == original
    assert record["matrix_language"] == "si" and record["code_mix"] is True
    assert record["embedded_languages"] == ["en"]
    assert record["dnsmos_ovr"] == 3
    assert set(result["stages"]) == {"intake", "format", "speech", "language", "dedup"}


def test_optional_diarization_adds_speaker_count(config):
    config["diarization"] = True
    result = run(config)
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["speaker_count"] == 2
    assert record["overlap_flag"] is False
    assert "diarization" in result["stages"]


def test_gender_detection_is_opt_in(config):
    config["speech"]["detect_gender"] = True
    result = run(
        config,
        speech_backend=Speech([("male", 0, 1), ("female", 1, 2)]),
    )
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["male_speech_s"] == 1
    assert record["female_speech_s"] == 1


def test_shared_lufs_target_is_used(config, tmp_path):
    path = tmp_path / "stage3.yaml"
    path.write_text("target_lufs: -19.0\n")
    config["stages"]["format_config"] = str(path)
    result = run(config)
    assert read_manifest(Path(result["manifest"]))[0]["output_lufs"] == pytest.approx(-19, abs=0.1)


@pytest.mark.parametrize(
    "backend,expected_reason",
    [
        (Language([("en", 0.99)]), "off_target_language"),
    ],
)
def test_wrong_language_logs_dataset_id(config, backend, expected_reason):
    result = run(config, langid_backend=backend)
    assert read_manifest(Path(result["manifest"])) == []
    (drop,) = read_manifest(Path(config["paths"]["dropped_log_path"]))
    assert drop["stage"] == "stage6_language_id"
    assert drop["reason"] == expected_reason
    assert drop["source_dataset_id"] == "lk:2020/001"


def test_uncertain_language_kept_for_review(config):
    result = run(config, langid_backend=Language([("en", 0.3)]))
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["language_review_reason"] == "low_confidence"
    assert record["matrix_language"] == "si"  # the dataset's language, as for sheet clips
    assert record["langid_status"] == "review"
    assert record["language_matches_source"] is False


@pytest.mark.parametrize(
    "language_config,scores,reason",
    [
        ("ta_lk", [("kn", 0.69), ("ta", 0.13), ("te", 0.11)], "confusable_language"),
        ("ta_lk", [("kn", 0.99)], "confusable_language"),
        ("si_lk", [("ta", 0.9)], "other_target_language"),
        ("si_lk", [("en", 0.9), ("si", 0.06)], "expected_language_secondary"),
    ],
)
def test_doubtful_language_is_flagged_not_dropped(config, language_config, scores, reason):
    config["dataset"]["language_config"] = language_config
    result = run(config, langid_backend=Language(scores))
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["matrix_language"] == language_config[:2]
    assert record["langid_status"] == "review"
    assert record["language_review_reason"] == reason
    assert record["detected_language"] == scores[0][0]
    assert result["dropped_clips"] == 0


def test_confident_language_is_not_flagged(config):
    result = run(config, langid_backend=Language([("si", 0.9), ("en", 0.05)]))
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["langid_status"] == "confident"
    assert record["language_matches_source"] is True
    assert "language_review_reason" not in record


@pytest.mark.parametrize("scores,reason", [([("si", 0.3)], "low_confidence"), ([], "no_language_detected")])
def test_keep_uncertain_controls_undetermined_clips(config, scores, reason):
    backend = Language()
    backend.scores = scores
    result = run(config, langid_backend=backend)
    (record,) = read_manifest(Path(result["manifest"]))
    assert record["language_review_reason"] == reason
    config["language"]["keep_uncertain"] = False
    result = run(config, langid_backend=backend)
    assert read_manifest(Path(result["manifest"])) == []
    assert read_manifest(Path(config["paths"]["dropped_log_path"]))[-1]["reason"] == reason


def test_stated_language_is_always_scored(config):
    seen = []

    class Recording(Language):
        def classify(self, path, top_k, include=None):
            seen.append(include)
            return self.scores

    config["dataset"]["language_config"] = "ta_lk"
    run(config, langid_backend=Recording([("ta", 0.9)]))
    assert seen == [["ta"]]


@pytest.mark.parametrize(
    "spans,kept", [([("speech", 0, 0.2), ("noise", 0.2, 2)], True), ([("music", 0, 2)], False)]
)
def test_speech_validation_keeps_background_noise(config, spans, kept):
    result = run(config, speech_backend=Speech(spans))
    assert bool(read_manifest(Path(result["manifest"]))) == kept
    if not kept:
        (drop,) = read_manifest(Path(config["paths"]["dropped_log_path"]))
        assert drop["stage"] == "stage5_speech_music" and drop["reason"] == "music_only"


def test_corrupt_and_dead_audio_logged(config):
    corrupt, silent = source("corrupt"), source("silent")
    corrupt["audio"]["bytes"] = b"not audio"
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(24000), 24000, format="WAV")
    silent["audio"]["bytes"] = buffer.getvalue()
    result = run(config, rows=[corrupt, silent])
    assert result["final_usable_hours"] == 0
    drops = read_manifest(Path(config["paths"]["dropped_log_path"]))
    assert {d["source_dataset_id"] for d in drops} == {"corrupt", "silent"}
    assert all(d["stage"] == "stage3_format_loudness" for d in drops)


def test_selected_dedup(config):
    result = run(config, rows=[source("one"), source("two")])
    assert result["duplicate_clips"] == 1
    assert len(read_manifest(Path(result["manifest"]))) == 1


def test_cross_corpus_duplicate_existing_audio_never_changed(config, tmp_path):
    first = run(config)
    reference = Path(first["manifest"])
    path = Path(read_manifest(reference)[0]["local_path"])
    before = path.read_bytes()
    config["dedup"].update(scope="corpus", sync_drive=False, reference_manifests=[str(reference)])
    result = run(config, rows=[source("second-id")])
    assert result["duplicate_clips"] == 1
    assert read_manifest(Path(result["manifest"])) == []
    assert path.read_bytes() == before


def test_missing_reference_fails_closed(config):
    config["dedup"].update(scope="corpus", sync_drive=False, reference_manifests=["/does/not/exist.jsonl"])
    with pytest.raises(FileNotFoundError):
        run(config)


def test_vectorized_score_matches_existing_stage8(tmp_path):
    settings = dedup.stage8.load_config(None)
    index = dedup.FingerprintIndex(tmp_path / "fp.sqlite", settings, 16000)
    rng = np.random.default_rng(4)
    first = [int(v) for v in rng.integers(0, 2**32, size=30, dtype=np.uint32)]
    second = first[:28]
    second[5] ^= 0xFFFF
    index.add("reference", "", "Sinhala", first)
    found = index.duplicate(second, "Sinhala", {"reference"}, 10)
    assert found[1] == pytest.approx(hamming_similarity(first, second, 32))
    index.close()


def test_publish_mapping_existing_tabs_no_source_sheet(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    original_headers = copy.deepcopy(sheets.tabs)
    published = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert published["passed"] == 1 and published["clip_rows_written"] == 1
    tab, row = sheets.appends[0]
    assert tab == "Pre-Processed-Sinhala"
    assert row["source_url"] == ""
    assert row["preprocess_drive_link"].startswith("https://drive.google.com/file/d/")
    assert row["preprocess_check"] is True
    assert row["raw_duration_minutes"] == pytest.approx(2 / 60, abs=1e-6)
    assert row["usable_duration_minutes"] == pytest.approx(2 / 60, abs=1e-6)
    assert row["source_id"] == "lk:2020/001"
    assert row["source_type"] == "worldspeech"
    assert row.get("speaker_count", "") == row.get("speaker_gender", "") == row.get("consent", "") == ""
    assert row["code_switching"] == "sinhala-english"
    assert sheets.updates == []
    for tab in sheets.tabs:
        assert sheets.tabs[tab][0] == original_headers[tab][0]
    assert set(sheets.tabs) == set(original_headers)
    assert len(drive.uploaded) == 2  # one final WAV and clips.jsonl, no raw upload
    assert all(
        drive.path_of(item.id).startswith("Pre Processed Data/Sinhala/political_speech/worldspeech/")
        for item in drive.items.values()
        if not item.is_folder
    )


def test_missing_optional_headers_and_retry_idempotence(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config, ["name_in_drive", "source_url", "preprocess_drive_link"])
    for _ in range(2):
        summary = pipeline.publish_approved(
            Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
        )
        assert summary["dropped"] == 0
    assert len(sheets.appends) == 1
    assert len(drive.uploaded) == 2
    assert set(sheets.appends[0][1]) == {"name_in_drive", "source_url", "preprocess_drive_link"}


def test_sidecar_merges_across_runs(config):
    drive, sheets = google(config)
    for i in range(2):
        result = run(config, rows=[source(str(i), seed=i)])
        publish_settings(result["run_dir"])
        pipeline.publish_approved(
            Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
        )
    (sidecar,) = [item for item in drive.items.values() if item.name == "clips.jsonl"]
    rows = [json.loads(line) for line in drive.contents[sidecar.id].splitlines()]
    assert {r["source_dataset_id"] for r in rows} == {"0", "1"}
    assert len(sheets.appends) == 2


def test_publish_requires_review_and_detects_manifest_changes(config):
    result = run(config)
    with pytest.raises(ValueError, match="Spot-check"):
        pipeline.publish_approved(Path(result["run_dir"]))
    Path(result["manifest"]).write_text("\n")
    with pytest.raises(ValueError, match="changed"):
        pipeline.publish_approved(Path(result["run_dir"]), approved=True)


def test_failed_sheet_append_retry(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    append = sheets.append_rows

    def fail(*args):
        raise SheetsError("offline")

    sheets.append_rows = fail
    summary = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert summary["passed"] == 0 and summary["dropped"] == 1
    assert read_manifest(Path(result["run_dir"]) / "manifests" / "published.jsonl") == []
    sheets.append_rows = append
    summary = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert summary["passed"] == 1
    assert len(drive.uploaded) == 2


def test_dagster_worldspeech_is_separate():
    from src.orchestration.worldspeech import defs

    assert {job.name for job in defs.jobs} == {"worldspeech_import_job", "worldspeech_publish_job"}


def test_loader_requests_train_undecoded_and_metadata_projection(config, monkeypatch):
    import datasets
    import huggingface_hub

    calls = []

    class Stream:
        def cast_column(self, name, feature):
            assert name == "audio" and feature.decode is False
            return self

    class Api:
        def dataset_info(self, repo_id, revision):
            return type("Info", (), {"sha": "a" * 40})()

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return Stream()

    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    intake.open_dataset(config)
    intake.open_dataset(config, metadata_only=True)
    args, options = calls[0]
    assert args == ("disco-eth/WorldSpeech", "si_lk")
    assert options["split"] == "train" and options["streaming"] is True
    assert options["revision"] == "a" * 40
    assert "audio" not in calls[1][1]["columns"]


def test_selection_cache_avoids_streaming_again(config, tmp_path, monkeypatch):
    config["dataset"]["revision"] = "a" * 40
    calls = []

    def dataset(*args, **kwargs):
        calls.append(1)
        return [source()]

    monkeypatch.setattr(intake, "open_dataset", dataset)
    first = intake.process(config, tmp_path / "one")
    second = intake.process(config, tmp_path / "two")
    assert len(calls) == 1
    assert read_manifest(first)[0]["source_dataset_id"] == read_manifest(second)[0]["source_dataset_id"]


def test_drive_index_downloads_once_and_never_uploads(config):
    result = run(config)
    record = read_manifest(Path(result["manifest"]))[0]
    drive, _ = google(config)
    language = drive.find_folder("Sinhala", drive.find_folder("Pre Processed Data", "root").id)
    genre = drive.find_folder("political_speech", language.id)
    drive.add_file("existing.wav", genre.id, Path(record["local_path"]).read_bytes())
    calls = []
    download = drive.download_file

    def track(identifier, destination):
        calls.append(identifier)
        download(identifier, destination)

    drive.download_file = track
    config["dedup"].update(scope="corpus", sync_drive=True)
    settings, _, publishing = pipeline.stage_configs(config, Path(result["run_dir"]))
    publishing["drive_root_folder_id"] = "root"
    for _ in range(2):
        index = dedup.FingerprintIndex(
            Path(config["dedup"]["index_path"]), dedup.stage8.load_config(None), 16000
        )
        keys = dedup.sync_references(index, config, settings, publishing, "Sinhala", drive)
        assert len(keys) == 1
        index.close()
    assert len(calls) == 1 and drive.uploaded == []


def test_missing_tab_never_creates_or_uploads(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    del sheets.tabs["Pre-Processed-Sinhala"]
    published = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert published["dropped"] == 1
    assert "Pre-Processed-Sinhala" not in sheets.tabs
    assert drive.uploaded == []


def test_unknown_genre_does_not_create_folder_and_logs(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    for identifier, item in list(drive.items.items()):
        if item.name == "political_speech":
            del drive.items[identifier]
            del drive.parents[identifier]
    published = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert published["dropped"] == 1 and drive.uploaded == []
    assert not any(item.name == "political_speech" for item in drive.items.values())
    assert read_manifest(Path(config["paths"]["dropped_log_path"]))[-1]["source_dataset_id"] == "lk:2020/001"


def test_tamil_publishes_to_existing_tamil_tab(config):
    config["dataset"]["language_config"] = "ta_lk"
    result = run(config, langid_backend=Language([("ta", 0.8), ("en", 0.2)]))
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    summary = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert summary["passed"] == 1
    assert sheets.appends[0][0] == "Pre-Processed-Tamil"
    assert sheets.appends[0][1]["name_in_drive"].startswith("ws_ta_")


def test_reviewed_audio_changed_prevents_publish(config):
    result = run(config)
    record = read_manifest(Path(result["manifest"]))[0]
    Path(record["local_path"]).write_bytes(b"changed after review")
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    summary = pipeline.publish_approved(
        Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
    )
    assert summary["dropped"] == 1 and drive.uploaded == [] and sheets.appends == []


def test_manual_rejection_logs_without_upload(config):
    result = run(config)
    publish_settings(result["run_dir"])
    drive, sheets = google(config)
    summary = pipeline.publish_approved(
        Path(result["run_dir"]),
        approved=True,
        rejected_ids=["lk:2020/001"],
        drive_store=drive,
        sheets_client=sheets,
    )
    assert summary["total"] == 0 and drive.uploaded == []
    assert read_manifest(Path(config["paths"]["dropped_log_path"]))[-1]["reason"] == "manual_rejection"


def test_streamlit_tab_and_defaults():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path("app/streamlit_app.py").resolve())).run(timeout=30)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["YouTube Pipeline", "WorldSpeech Import"]
    assert app.number_input(key="ws_hours").value == 100
    app.selectbox(key="ws_language").select("ta_lk").run()
    assert not app.exception
    assert not any(button.label == "Publish Approved Clips" for button in app.button)


def test_invalid_worldspeech_config_leaves_youtube_ui_available(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from app import worldspeech_tab

    def invalid():
        raise ValueError("bad WorldSpeech configuration")

    monkeypatch.setattr(worldspeech_tab, "load_config", invalid)
    app = AppTest.from_file(str(Path("app/streamlit_app.py").resolve())).run(timeout=30)
    assert not app.exception
    assert any("configuration needs attention" in error.value for error in app.error)
    assert any(button.label == "▶️ Run pipeline" for button in app.button)


def test_stage10_sheet_disable_is_respected(config):
    import yaml
    from src.stage10_publish.publish import PublishError

    result = run(config)
    publish_settings(result["run_dir"])
    settings_path = Path(result["run_dir"]) / "stage_configs.yaml"
    settings = yaml.safe_load(settings_path.read_text())
    settings["publish"]["update_sheet"] = False
    settings_path.write_text(yaml.safe_dump(settings))
    drive, sheets = google(config)
    with pytest.raises(PublishError, match="Enable update_sheet"):
        pipeline.publish_approved(
            Path(result["run_dir"]), approved=True, drive_store=drive, sheets_client=sheets
        )
    assert drive.uploaded == sheets.appends == []


class InterruptedSpeech:
    def __init__(self, fail_at=3):
        self.calls = []
        self.fail_at = fail_at

    def segment(self, path):
        self.calls.append(str(path))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("simulated GPU failure")
        return [("music" if len(self.calls) == 1 else "speech", 0, 2)]


def test_resume_speech_reuses_predictions_and_saved_settings(
    config, tmp_path, monkeypatch
):
    directory = tmp_path / "runs" / "interrupted"
    backend = InterruptedSpeech()
    config["dedup"]["enabled"] = False
    with pytest.raises(RuntimeError, match="simulated GPU failure"):
        run(
            config,
            run_dir=directory,
            rows=[source(str(i), seed=i) for i in range(4)],
            speech_backend=backend,
        )
    assert (directory / "config.yaml").exists()
    assert not (directory / "manifests" / "speech.jsonl").exists()

    def forbidden(*args, **kwargs):
        pytest.fail("Completed stage was repeated")

    monkeypatch.setattr(pipeline.intake, "process", forbidden)
    monkeypatch.setattr(pipeline, "normalize", forbidden)
    resumed = InterruptedSpeech(fail_at=99)
    # New UI/config settings must never alter an existing run.
    config["speech_validation"] = False
    result = pipeline.run_pipeline(
        config,
        directory,
        resume=True,
        speech_backend=resumed,
        langid_backend=Language(),
    )
    assert (
        resumed.calls
        == [
            r["local_path"]
            for r in read_manifest(directory / "manifests" / "format.jsonl")
        ][2:]
    )
    assert "speech" in result["stages"]
    assert result["dropped_clips"] == 2
    assert len(read_manifest(directory / "dropped.jsonl")) == 2
    assert len(read_manifest(Path(config["paths"]["dropped_log_path"]))) == 2
    before = (directory / "summary.json").read_bytes()
    assert pipeline.resume_pipeline(directory) == result
    assert (directory / "summary.json").read_bytes() == before


def test_resume_language_skips_completed_speech(config, tmp_path, monkeypatch):
    directory = tmp_path / "language-run"
    config["dedup"]["enabled"] = False

    class InterruptedLanguage:
        calls = 0

        def classify(self, path, top_k, include=None):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("language interrupted")
            return [("si", 0.99)]

    with pytest.raises(RuntimeError, match="language interrupted"):
        run(
            config,
            run_dir=directory,
            rows=[source(str(i)) for i in range(2)],
            langid_backend=InterruptedLanguage(),
        )
    monkeypatch.setattr(
        pipeline, "validate_speech", lambda *a: pytest.fail("Repeated speech stage")
    )
    backend = InterruptedLanguage()
    result = pipeline.resume_pipeline(directory, langid_backend=backend)
    assert backend.calls == 1
    assert result["stages"]["language"]["records"] == 2


def test_resume_normalization_reuses_finished_audio(config, tmp_path, monkeypatch):
    directory = tmp_path / "format-run"
    config.update(speech_validation=False, language_tagging=False)
    config["dedup"]["enabled"] = False
    original = pipeline.stage3._ffmpeg_convert
    calls = []

    def interrupted(path, *args):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return original(path, *args)

    monkeypatch.setattr(pipeline.stage3, "_ffmpeg_convert", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config, run_dir=directory, rows=[source(str(i), seed=i) for i in range(3)])
    finished = next((directory / "audio").glob("*.wav"))
    stamp = finished.stat().st_mtime_ns
    calls.clear()

    def counted(path, *args):
        calls.append(path)
        return original(path, *args)

    monkeypatch.setattr(pipeline.stage3, "_ffmpeg_convert", counted)
    result = pipeline.resume_pipeline(directory)
    assert len(calls) == 2
    assert finished.stat().st_mtime_ns == stamp
    assert result["processed_hours"] > 0
    assert result["dropped_clips"] == 0


def test_resume_legacy_speech_run_without_checkpoints(config, tmp_path, monkeypatch):
    directory = tmp_path / "legacy-run"
    config["dedup"]["enabled"] = False
    with pytest.raises(RuntimeError):
        run(config, run_dir=directory, speech_backend=InterruptedSpeech(fail_at=1))
    (directory / "run_state.json").unlink()
    (directory / "checkpoints.sqlite3").unlink()
    monkeypatch.setattr(
        pipeline, "normalize", lambda *a: pytest.fail("Repeated legacy normalization")
    )
    result = pipeline.resume_pipeline(
        directory, speech_backend=Speech(), langid_backend=Language()
    )
    assert result["stages"]["speech"]["records"] == 1


def test_resume_rejects_modified_manifest_and_active_run(config, tmp_path):
    from filelock import FileLock

    directory = tmp_path / "protected-run"
    with pytest.raises(RuntimeError):
        run(config, run_dir=directory, speech_backend=InterruptedSpeech(fail_at=1))
    with (
        FileLock(str(directory / ".run.lock")),
        pytest.raises(RuntimeError, match="already running"),
    ):
        pipeline.resume_pipeline(directory)
    manifest = directory / "manifests" / "format.jsonl"
    manifest.write_text("")
    with pytest.raises(ValueError, match="manifest is missing or changed"):
        pipeline.resume_pipeline(directory)


def test_resume_after_abrupt_process_exit(config, tmp_path):
    import subprocess
    import sys

    directory = tmp_path / "aborted-run"
    config["dedup"]["enabled"] = False
    with pytest.raises(RuntimeError):
        run(
            config,
            run_dir=directory,
            rows=[source(str(i), seed=i) for i in range(4)],
            speech_backend=InterruptedSpeech(fail_at=1),
        )
    code = """
import os
import sys
from src.worldspeech.pipeline import resume_pipeline
class Speech:
    calls = 0
    def segment(self, path):
        self.calls += 1
        if self.calls == 3:
            os._exit(134)
        return [("speech", 0, 2)]
resume_pipeline(sys.argv[1], speech_backend=Speech())
"""
    process = subprocess.run(
        [sys.executable, "-c", code, str(directory)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert process.returncode == 134, process.stderr
    backend = InterruptedSpeech(fail_at=99)
    result = pipeline.resume_pipeline(
        directory, speech_backend=backend, langid_backend=Language()
    )
    assert len(backend.calls) == 2
    assert result["stages"]["speech"]["records"] == 3


def test_resume_cli_by_id(config, tmp_path, monkeypatch, capsys):
    from src.worldspeech import __main__ as cli

    calls = []
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(
        cli,
        "resume_pipeline",
        lambda identifier, **kw: calls.append((identifier, kw)) or {"ok": True},
    )
    assert cli.main(["resume", "--run-id", "saved-id"]) == 0
    assert calls == [("saved-id", {"working_dir": config["paths"]["working_dir"]})]
    assert json.loads(capsys.readouterr().out) == {"ok": True}
    with pytest.raises(SystemExit):
        cli.main(["resume"])


def test_resume_missing_run_does_not_create_directory(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="No saved WorldSpeech run"):
        pipeline.resume_pipeline(missing)
    assert not missing.exists()


def test_resume_diarization_ignores_partial_manifest(config, tmp_path):
    directory = tmp_path / "diarization-run"
    config.update(speech_validation=False, language_tagging=False, diarization=True)
    config["dedup"]["enabled"] = False

    class InterruptedDiarization:
        def __init__(self, fail_at):
            self.calls = 0
            self.fail_at = fail_at

        def diarize(self, path):
            self.calls += 1
            if self.calls == self.fail_at:
                raise KeyboardInterrupt()
            return [(0, 2, "SPEAKER_00")]

    with pytest.raises(KeyboardInterrupt):
        run(
            config,
            run_dir=directory,
            rows=[source(str(i)) for i in range(3)],
            diarization_backend=InterruptedDiarization(3),
        )
    assert not (directory / "manifests" / "diarization.jsonl").exists()
    # Simulate an older stage7 writer leaving a partial final manifest.
    (directory / "manifests" / "diarization.jsonl").write_text('{"partial":')
    backend = InterruptedDiarization(99)
    result = pipeline.resume_pipeline(directory, diarization_backend=backend)
    assert backend.calls == 1
    assert result["stages"]["diarization"]["records"] == 3
    assert all(r["speaker_count"] == 1 for r in read_manifest(Path(result["manifest"])))


def test_diarization_reports_backend_and_checkpoint_time_separately(tmp_path, monkeypatch):
    from src.worldspeech.checkpoints import RecordCache
    from src.worldspeech.io import write_manifest

    clock = [0.0]
    monkeypatch.setattr(pipeline, "perf_counter", lambda: clock[0])

    class SlowCache(RecordCache):
        def call(self, record, operation):
            clock[0] += 0.1
            result = super().call(record, operation)
            clock[0] += 0.2
            return result

    class Backend:
        runtime_details = {"device": "cuda", "gpu_name": "Test GPU"}
        calls = 0

        def diarize(self, path):
            self.calls += 1
            clock[0] += 2
            return [(0, 30, "speaker")]

    monkeypatch.setattr(pipeline, "RecordCache", SlowCache)
    audio = tmp_path / "clip.wav"
    audio.touch()
    manifest = write_manifest(tmp_path / "input.jsonl", [{"local_path": str(audio), "duration_s": 30}])
    settings = pipeline.stage7.load_config(None)
    settings.update(output_manifest_path=str(tmp_path / "out.jsonl"), dropped_log_path=str(tmp_path / "drops.jsonl"))
    events = []

    def report(stage, values):
        events.append(values)
        clock[0] += 0.5  # Slow UI/state write must not be counted as inference.

    backend = Backend()
    pipeline.diarize(manifest, {}, tmp_path, settings, backend=backend, progress=report)
    details = [event["diarization_details"] for event in events if "diarization_details" in event][-1]
    assert details["device"] == "cuda"
    assert details["backend_s"] == 2
    assert details["cache_s"] == pytest.approx(0.3)
    assert details["previous_progress_s"] == 0.5
    assert details["audio_seconds_per_second"] == 15
    events.clear()
    pipeline.diarize(manifest, {}, tmp_path, settings, backend=backend, progress=report)
    details = [event["diarization_details"] for event in events if "diarization_details" in event][-1]
    assert details["cache_hit"] is True
    assert details["backend_s"] == 0
    assert details["device"] == "not loaded"
    assert backend.calls == 1


def test_streamlit_shows_diarization_device_and_timings(config, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from app import worldspeech_tab

    monkeypatch.setattr(worldspeech_tab, "load_config", lambda: copy.deepcopy(config))

    def diagnostic_run(*args, progress, **kwargs):
        progress("diarization", {
            "record": 8, "state": "running", "diarization_details": {
                "device": "cuda:0", "phase": "complete", "model_load_s": 30,
                "backend_s": 0.25, "cache_s": 0.003, "audio_seconds_per_second": 120,
            },
        })
        raise RuntimeError("End of diagnostic test")

    monkeypatch.setattr(worldspeech_tab, "run_pipeline", diagnostic_run)
    app = AppTest.from_file(str(Path("app/streamlit_app.py").resolve())).run(timeout=30)
    app.checkbox(key="ws_diarization").check()
    app.button(key="ws_run").click().run(timeout=30)
    assert not app.exception
    assert any("Diarization device: cuda:0" in item.value for item in app.caption)
    assert any("Last clip backend: 0.25s" in item.value for item in app.caption)
    assert any(metric.label == "Run elapsed" for metric in app.metric)


def test_resume_dedup_rebuilds_comparisons_without_duplicate_drops(
    config, tmp_path, monkeypatch
):
    directory = tmp_path / "dedup-run"
    config.update(speech_validation=False, language_tagging=False)
    original = dedup.fingerprint
    calls = []

    def interrupted(path, *args):
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt()
        return original(path, *args)

    monkeypatch.setattr(dedup, "fingerprint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config, run_dir=directory, rows=[source(str(i)) for i in range(3)])
    calls.clear()
    result = pipeline.resume_pipeline(directory)
    assert len(calls) == 1
    assert result["duplicate_clips"] == 2
    assert result["stages"]["dedup"]["records"] == 1
    assert len(read_manifest(directory / "dropped.jsonl")) == 2
    assert len(read_manifest(Path(config["paths"]["dropped_log_path"]))) == 2


def test_resume_intake_replays_selection_and_reuses_inputs(
    config, tmp_path, monkeypatch
):
    directory = tmp_path / "intake-run"
    config.update(speech_validation=False, language_tagging=False)
    config["dedup"]["enabled"] = False
    original = intake.materialize_audio
    rows = [source(str(i)) for i in range(3)]
    count = 0

    def interrupted(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt()
        return original(*args)

    monkeypatch.setattr(intake, "materialize_audio", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config, run_dir=directory, rows=rows)
    assert (directory / "config.yaml").exists()
    finished = next((directory / "inputs").iterdir())
    stamp = finished.stat().st_mtime_ns
    result = pipeline.resume_pipeline(directory, rows=rows)
    assert result["source_records"] == 3
    assert finished.stat().st_mtime_ns == stamp


def test_streamlit_resume_button_uses_run_id_and_saved_config(
    config, tmp_path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    from app import worldspeech_tab

    directory = tmp_path / "runs" / "ui-run"
    config["dedup"]["enabled"] = False
    with pytest.raises(RuntimeError):
        run(config, run_dir=directory, speech_backend=InterruptedSpeech(fail_at=1))
    original_load = worldspeech_tab.load_config
    monkeypatch.setattr(
        worldspeech_tab,
        "load_config",
        lambda path=None: (
            copy.deepcopy(config) if path is None else original_load(path)
        ),
    )
    calls = []

    def resume(settings, run_dir, **kwargs):
        calls.append(
            (settings["dataset"]["language_config"], run_dir, kwargs["resume"])
        )
        return pipeline.run_pipeline(
            settings,
            run_dir,
            speech_backend=Speech(),
            langid_backend=Language(),
            **kwargs,
        )

    monkeypatch.setattr(worldspeech_tab, "run_pipeline", resume)
    app = AppTest.from_file(str(Path("app/streamlit_app.py").resolve())).run(timeout=30)
    assert app.button(key="ws_resume_run").disabled
    app.selectbox(key="ws_language").select("ta_lk")
    app.text_input(key="ws_resume").set_value("ui-run").run()
    app.button(key="ws_resume_run").click().run(timeout=30)
    assert not app.exception
    assert not app.error
    assert calls == [("si_lk", directory, True)]
    assert app.session_state.ws_run_dir == str(directory)
    assert any("Processing complete" in message.value for message in app.success)
    assert not (directory / "manifests" / "published.jsonl").exists()
    app.selectbox(key="ws_restart_stage").select("speech").run()
    app.button(key="ws_restart_run").click().run(timeout=30)
    assert not app.exception
    assert not app.error
    assert len(calls) == 2
    assert calls[-1] == ("si_lk", directory, True)
    assert not (directory / "manifests" / "published.jsonl").exists()


@pytest.mark.parametrize("restart_from", pipeline.STAGES)
def test_restart_completed_run_reruns_only_selected_suffix(config, monkeypatch, restart_from):
    config["diarization"] = True
    result = run(config)
    directory = Path(result["run_dir"])
    before = {name: (directory / "manifests" / f"{name}.jsonl").read_bytes()
              for name in pipeline.STAGES}
    calls = []
    operations = [(pipeline.intake, "process", "intake"),
                  (pipeline, "normalize", "format"),
                  (pipeline, "validate_speech", "speech"),
                  (pipeline, "tag_language", "language"),
                  (pipeline, "diarize", "diarization"),
                  (pipeline.dedup, "process", "dedup")]
    for module, attribute, stage in operations:
        original = getattr(module, attribute)
        def wrapped(*args, _original=original, _stage=stage, **kwargs):
            calls.append(_stage)
            return _original(*args, **kwargs)
        monkeypatch.setattr(module, attribute, wrapped)
    class OneSpeaker:
        def diarize(self, path):
            return [(0, 2, "one")]
    restarted = pipeline.resume_pipeline(
        directory, restart_from=restart_from, rows=[source()],
        speech_backend=Speech(), langid_backend=Language(), diarization_backend=OneSpeaker(),
    )
    index = pipeline.STAGES.index(restart_from)
    assert calls == list(pipeline.STAGES[index:])
    for name in pipeline.STAGES[:index]:
        assert (directory / "manifests" / f"{name}.jsonl").read_bytes() == before[name]
    record = read_manifest(Path(restarted["manifest"]))[0]
    assert record["speaker_count"] == (1 if index <= 4 else 2)
    assert pipeline.resume_pipeline(directory) == restarted


def test_restart_recovers_all_diarization_drops(config):
    config["diarization"] = True
    class MissingDependency:
        def diarize(self, path):
            raise ModuleNotFoundError("No module named 'pyannote.audio'")
    result = run(config, diarization_backend=MissingDependency())
    directory = Path(result["run_dir"])
    assert read_manifest(Path(result["manifest"])) == []
    assert pipeline.resume_pipeline(directory) == result
    restarted = pipeline.resume_pipeline(directory, restart_from="diarization",
                                         diarization_backend=Diarization())
    assert len(read_manifest(Path(restarted["manifest"]))) == 1
    assert restarted["stages"]["dedup"]["records"] == 1
    assert (directory / "diarization_dropped.jsonl").read_text() == ""


@pytest.mark.parametrize("stage", ["unknown", "diarization"])
def test_restart_invalid_stage_preserves_completed_run(config, stage):
    config["diarization"] = False
    result = run(config)
    directory = Path(result["run_dir"])
    with pytest.raises(ValueError, match="unknown or disabled"):
        pipeline.resume_pipeline(directory, restart_from=stage)
    assert pipeline.resume_pipeline(directory) == result


def test_restart_rejects_changed_upstream_before_reset(config):
    config["diarization"] = True
    result = run(config)
    directory = Path(result["run_dir"])
    summary = (directory / "summary.json").read_bytes()
    (directory / "manifests" / "format.jsonl").write_text("")
    with pytest.raises(ValueError, match="format stage is incomplete or changed"):
        pipeline.resume_pipeline(directory, restart_from="diarization")
    assert (directory / "summary.json").read_bytes() == summary


def test_restart_cli(config, monkeypatch):
    from src.worldspeech import __main__ as cli
    calls = []
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resume_pipeline", lambda *args, **kwargs: calls.append(kwargs) or {})
    assert cli.main(["resume", "--run-id", "saved-id", "--restart-from", "diarization"]) == 0
    assert calls[0]["restart_from"] == "diarization"


def test_resume_finishes_interrupted_restart_reset(config, monkeypatch):
    config["diarization"] = True
    result = run(config)
    directory = Path(result["run_dir"])
    original = pipeline.reset_stage_drops
    def interrupted(*args, **kwargs):
        raise RuntimeError("reset interrupted")
    monkeypatch.setattr(pipeline, "reset_stage_drops", interrupted)
    with pytest.raises(RuntimeError, match="reset interrupted"):
        pipeline.resume_pipeline(directory, restart_from="diarization")
    assert (directory / "restart_pending.json").exists()
    monkeypatch.setattr(pipeline, "reset_stage_drops", original)
    result = pipeline.resume_pipeline(directory, diarization_backend=Diarization())
    assert len(read_manifest(Path(result["manifest"]))) == 1
    assert not (directory / "restart_pending.json").exists()


def test_resume_after_restart_preserves_new_predictions(config):
    config["diarization"] = True
    result = run(config, rows=[source("first", seed=1), source("second", seed=2)])
    directory = Path(result["run_dir"])
    class InterruptedDiarization:
        def __init__(self):
            self.calls = 0
        def diarize(self, path):
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt()
            return [(0, 2, "one")]
    with pytest.raises(KeyboardInterrupt):
        pipeline.resume_pipeline(directory, restart_from="diarization",
                                 diarization_backend=InterruptedDiarization())
    class CountingDiarization(Diarization):
        calls = 0
        def diarize(self, path):
            self.calls += 1
            return super().diarize(path)
    backend = CountingDiarization()
    result = pipeline.resume_pipeline(directory, diarization_backend=backend)
    assert backend.calls == 1
    assert result["stages"]["diarization"]["records"] == 2
