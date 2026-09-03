"""Tests for app.pipeline_runner: zip-slip safety, run-scoped config
building, and stage-sequencing/hook behavior with the real stageN
`process()` functions monkeypatched out (no real Drive/audio I/O)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app import pipeline_runner
from app.pipeline_runner import (
    PipelineError,
    build_stage_configs,
    extract_uploaded_zip,
    run_pipeline,
    run_single_stage,
    stage_rerun_ready,
    uploaded_zip_path,
)


def _make_zip(tmp_path: Path, members: dict[str, bytes], name: str = "upload.zip") -> Path:
    zip_path = tmp_path / name
    with zipfile.ZipFile(zip_path, "w") as zf:
        for member_name, content in members.items():
            zf.writestr(member_name, content)
    return zip_path


class TestSafeExtractZip:
    def test_extracts_normal_files(self, tmp_path):
        zip_path = _make_zip(tmp_path, {"a.wav": b"data-a", "sub/b.wav": b"data-b"})
        dest = extract_uploaded_zip(zip_path, tmp_path / "run")

        assert (dest / "a.wav").read_bytes() == b"data-a"
        assert (dest / "sub" / "b.wav").read_bytes() == b"data-b"

    def test_rejects_parent_traversal(self, tmp_path):
        zip_path = _make_zip(tmp_path, {"../evil.txt": b"pwned"})
        with pytest.raises(ValueError):
            extract_uploaded_zip(zip_path, tmp_path / "run")

    def test_rejects_absolute_path_member(self, tmp_path):
        zip_path = _make_zip(tmp_path, {"/etc/evil.txt": b"pwned"})
        with pytest.raises(ValueError):
            extract_uploaded_zip(zip_path, tmp_path / "run")


class TestBuildStageConfigs:
    def test_paths_are_run_scoped(self, tmp_path):
        run_dir = tmp_path / "run-abc"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")

        assert configs["stage1"]["drive_folder_url"] == "https://drive.google.com/drive/folders/xyz"
        for stage_config in configs.values():
            for key in stage_config:
                if key.endswith("_path") or key.endswith("_dir"):
                    if "credentials" in key or "token" in key:
                        continue  # shared secrets, intentionally not run-scoped
                    assert str(run_dir) in stage_config[key], f"{key} not run-scoped: {stage_config[key]}"

    def test_stage_manifest_paths_chain(self, tmp_path):
        configs = build_stage_configs(tmp_path / "run")
        assert configs["stage3"]["manifest_path"] == configs["stage2"]["manifest_path"]
        assert configs["stage4"]["manifest_path"] == configs["stage3"]["output_manifest_path"]
        assert configs["stage5"]["manifest_path"] == configs["stage4"]["output_manifest_path"]
        assert configs["stage6"]["manifest_path"] == configs["stage5"]["output_manifest_path"]
        assert configs["stage7"]["manifest_path"] == configs["stage6"]["output_manifest_path"]
        assert configs["stage8"]["manifest_path"] == configs["stage7"]["output_manifest_path"]
        assert configs["stage9"]["manifest_path"] == configs["stage8"]["output_manifest_path"]

    def test_thresholds_from_yaml_are_preserved(self, tmp_path):
        configs = build_stage_configs(tmp_path / "run")
        assert configs["stage2"]["silence_rms_threshold"] == 0.001
        assert configs["stage3"]["target_lufs"] == -23.0
        assert configs["stage4"]["target_max_s"] == 20.0
        assert configs["stage5"]["min_speech_ratio"] == 0.5
        assert configs["stage6"]["min_confidence"] == 0.5
        assert configs["stage7"]["min_overlap_duration_s"] == 0.3
        assert configs["stage8"]["similarity_threshold"] == 0.95


class TestRunPipeline:
    def test_drive_flow_calls_hooks_in_order(self, tmp_path, monkeypatch):
        calls = []

        def fake_stage1(config, dry_run=False):
            calls.append(("stage1", dry_run))
            return {"passed": 2, "dropped": 1, "total": 3}

        def fake_stage2(audio_dir, config, dry_run=False):
            calls.append(("stage2", str(audio_dir), dry_run))
            return {"passed": 2, "dropped": 0, "total": 2}

        def fake_stage3(manifest_path, config, dry_run=False):
            calls.append(("stage3", dry_run))
            return {"passed": 2, "dropped": 0, "total": 2}

        def fake_stage4(manifest_path, config, dry_run=False):
            calls.append(("stage4", str(manifest_path), dry_run))
            return {"passed": 5, "dropped": 0, "total": 5, "total_files": 2}

        def fake_stage5(manifest_path, config, dry_run=False):
            calls.append(("stage5", str(manifest_path), dry_run))
            return {"passed": 4, "dropped": 1, "total": 5}

        def fake_stage6(manifest_path, config, dry_run=False):
            calls.append(("stage6", str(manifest_path), dry_run))
            return {"passed": 3, "dropped": 1, "total": 4}

        def fake_stage7(manifest_path, config, dry_run=False):
            calls.append(("stage7", str(manifest_path), dry_run))
            return {"passed": 3, "dropped": 0, "total": 3}

        def fake_stage8(manifest_path, config, dry_run=False):
            calls.append(("stage8", str(manifest_path), dry_run))
            return {"passed": 3, "dropped": 0, "total": 3}

        def fake_stage9(manifest_path, config, dry_run=False):
            calls.append(("stage9", str(manifest_path), dry_run))
            return {"passed": 3, "dropped": 0, "total": 3}

        monkeypatch.setattr(pipeline_runner, "run_stage1", fake_stage1)
        monkeypatch.setattr(pipeline_runner, "run_stage2", fake_stage2)
        monkeypatch.setattr(pipeline_runner, "run_stage3", fake_stage3)
        monkeypatch.setattr(pipeline_runner, "run_stage4", fake_stage4)
        monkeypatch.setattr(pipeline_runner, "run_stage5", fake_stage5)
        monkeypatch.setattr(pipeline_runner, "run_stage6", fake_stage6)
        monkeypatch.setattr(pipeline_runner, "run_stage7", fake_stage7)
        monkeypatch.setattr(pipeline_runner, "run_stage8", fake_stage8)
        monkeypatch.setattr(pipeline_runner, "run_stage9", fake_stage9)

        started, done, skipped = [], [], []
        results = run_pipeline(
            run_dir=tmp_path / "run",
            input_kind="drive",
            drive_folder_url="https://drive.google.com/drive/folders/xyz",
            on_stage_start=lambda key: started.append(key),
            on_stage_done=lambda key, summary: done.append((key, summary)),
            on_stage_skipped=lambda key, reason: skipped.append((key, reason)),
        )

        expected_order = ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7", "stage8", "stage9"]
        assert started == expected_order
        # Stages that exist but don't apply to a Drive-folder run are
        # reported skipped with a reason rather than silently omitted, so
        # the UI can show them greyed out instead of missing.
        assert [key for key, _ in skipped] == ["stage0", "stage10"]
        assert [key for key, _ in done] == expected_order
        assert results["stage1"]["passed"] == 2
        assert results["stage4"]["passed"] == 5
        assert results["stage5"]["passed"] == 4
        assert results["stage6"]["passed"] == 3
        assert results["stage7"]["passed"] == 3
        assert results["stage8"]["passed"] == 3
        assert results["stage9"]["passed"] == 3
        assert calls[0] == ("stage1", False)
        # stage2's audio_dir should be stage1's configured output_dir
        assert str(tmp_path / "run" / "raw" / "stage1") == calls[1][1]
        # stage4's manifest_path should be stage3's configured output manifest
        assert str(tmp_path / "run" / "manifests" / "stage3_manifest.jsonl") == calls[3][1]
        # stage5's manifest_path should be stage4's configured output manifest
        assert str(tmp_path / "run" / "manifests" / "stage4_manifest.jsonl") == calls[4][1]
        # stage6's manifest_path should be stage5's configured output manifest
        assert str(tmp_path / "run" / "manifests" / "stage5_manifest.jsonl") == calls[5][1]
        # stage7's manifest_path should be stage6's configured output manifest
        assert str(tmp_path / "run" / "manifests" / "stage6_manifest.jsonl") == calls[6][1]

    def test_zip_flow_skips_stage1_and_uses_extracted_dir(self, tmp_path, monkeypatch):
        zip_path = _make_zip(tmp_path, {"clip.wav": b"fake-bytes"})

        seen_audio_dir = {}

        def fake_stage2(audio_dir, config, dry_run=False):
            seen_audio_dir["path"] = Path(audio_dir)
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage3(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage4(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1, "total_files": 1}

        def fake_stage5(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage6(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage7(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage8(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        def fake_stage9(manifest_path, config, dry_run=False):
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage2", fake_stage2)
        monkeypatch.setattr(pipeline_runner, "run_stage3", fake_stage3)
        monkeypatch.setattr(pipeline_runner, "run_stage4", fake_stage4)
        monkeypatch.setattr(pipeline_runner, "run_stage5", fake_stage5)
        monkeypatch.setattr(pipeline_runner, "run_stage6", fake_stage6)
        monkeypatch.setattr(pipeline_runner, "run_stage7", fake_stage7)
        monkeypatch.setattr(pipeline_runner, "run_stage8", fake_stage8)
        monkeypatch.setattr(pipeline_runner, "run_stage9", fake_stage9)

        run_dir = tmp_path / "run"
        skipped = []
        results = run_pipeline(
            run_dir=run_dir,
            input_kind="zip",
            zip_path=zip_path,
            on_stage_skipped=lambda key, reason: skipped.append(key),
        )

        assert skipped == ["stage0", "stage1", "stage10"]
        assert "stage1" not in results
        assert "stage10" not in results
        assert seen_audio_dir["path"] == run_dir / "raw" / "uploaded"
        assert (seen_audio_dir["path"] / "clip.wav").read_bytes() == b"fake-bytes"

    def test_stage_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        def failing_stage1(config, dry_run=False):
            raise RuntimeError("boom")

        monkeypatch.setattr(pipeline_runner, "run_stage1", failing_stage1)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage1"

    def test_stage4_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage4(manifest_path, config, dry_run=False):
            raise RuntimeError("torch not installed")

        monkeypatch.setattr(pipeline_runner, "run_stage4", failing_stage4)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage4"

    def test_stage5_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage4", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage5(manifest_path, config, dry_run=False):
            raise RuntimeError("inaSpeechSegmenter not installed")

        monkeypatch.setattr(pipeline_runner, "run_stage5", failing_stage5)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage5"

    def test_stage6_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage4", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage5", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage6(manifest_path, config, dry_run=False):
            raise RuntimeError("speechbrain not installed")

        monkeypatch.setattr(pipeline_runner, "run_stage6", failing_stage6)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage6"

    def test_stage7_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage4", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage5", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage6", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage7(manifest_path, config, dry_run=False):
            raise RuntimeError("pyannote-audio not installed")

        monkeypatch.setattr(pipeline_runner, "run_stage7", failing_stage7)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage7"

    def test_stage8_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage4", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage5", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage6", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage7", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage8(manifest_path, config, dry_run=False):
            raise RuntimeError("boom")

        monkeypatch.setattr(pipeline_runner, "run_stage8", failing_stage8)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage8"

    def test_stage9_failure_raises_pipeline_error_with_stage_key(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage2", lambda audio_dir, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage3", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage4", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage5", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage6", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage7", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})
        monkeypatch.setattr(pipeline_runner, "run_stage8", lambda manifest_path, config, dry_run=False: {"passed": 1, "dropped": 0, "total": 1})

        def failing_stage9(manifest_path, config, dry_run=False):
            raise RuntimeError("boom")

        monkeypatch.setattr(pipeline_runner, "run_stage9", failing_stage9)

        with pytest.raises(PipelineError) as exc_info:
            run_pipeline(
                run_dir=tmp_path / "run",
                input_kind="drive",
                drive_folder_url="https://drive.google.com/drive/folders/xyz",
            )
        assert exc_info.value.stage_key == "stage9"

    def test_missing_zip_path_for_zip_input_raises(self, tmp_path):
        with pytest.raises(ValueError):
            run_pipeline(run_dir=tmp_path / "run", input_kind="zip", zip_path=None)

    def test_start_stage_continues_through_remaining_stages(self, tmp_path, monkeypatch):
        calls = []

        monkeypatch.setattr(
            pipeline_runner,
            "run_stage1",
            lambda config, dry_run=False: calls.append("stage1") or {"passed": 1, "dropped": 0, "total": 1},
        )
        monkeypatch.setattr(
            pipeline_runner,
            "run_stage2",
            lambda audio_dir, config, dry_run=False: calls.append("stage2") or {"passed": 1, "dropped": 0, "total": 1},
        )
        monkeypatch.setattr(
            pipeline_runner,
            "run_stage3",
            lambda manifest_path, config, dry_run=False: calls.append("stage3") or {"passed": 1, "dropped": 0, "total": 1},
        )
        for stage_key in ("stage4", "stage5", "stage6", "stage7", "stage8", "stage9"):
            monkeypatch.setattr(
                pipeline_runner,
                f"run_{stage_key}",
                lambda manifest_path, config, dry_run=False, stage_key=stage_key: calls.append(stage_key)
                or {"passed": 1, "dropped": 0, "total": 1},
            )

        started, done, skipped = [], [], []
        results = run_pipeline(
            run_dir=tmp_path / "run",
            input_kind="drive",
            drive_folder_url="https://drive.google.com/drive/folders/xyz",
            start_stage_key="stage4",
            on_stage_start=lambda key: started.append(key),
            on_stage_done=lambda key, summary: done.append(key),
            on_stage_skipped=lambda key, reason: skipped.append(key),
        )

        expected_order = ["stage4", "stage5", "stage6", "stage7", "stage8", "stage9"]
        assert calls == expected_order
        assert started == expected_order
        assert done == expected_order
        assert skipped == ["stage10"]
        assert list(results) == expected_order


class TestRunSingleStage:
    def test_reruns_stage4_alone_using_existing_stage3_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage3"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage3"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage4(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1, "total_files": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage4", fake_stage4)

        summary = run_single_stage("stage4", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage3"]["output_manifest_path"])

    def test_stage2_rerun_extracts_from_saved_zip_when_not_already_extracted(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        run_dir.mkdir(parents=True)
        zip_path = _make_zip(run_dir, {"clip.wav": b"fake-bytes"}, name="upload.zip")
        assert zip_path == uploaded_zip_path(run_dir)

        configs = build_stage_configs(run_dir)
        seen = {}

        def fake_stage2(audio_dir, config, dry_run=False):
            seen["audio_dir"] = Path(audio_dir)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage2", fake_stage2)

        summary = run_single_stage("stage2", run_dir, configs, input_kind="zip")

        assert summary["passed"] == 1
        assert seen["audio_dir"] == run_dir / "raw" / "uploaded"
        assert (seen["audio_dir"] / "clip.wav").read_bytes() == b"fake-bytes"

    def test_reruns_stage5_alone_using_existing_stage4_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage4"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage4"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage5(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage5", fake_stage5)

        summary = run_single_stage("stage5", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage4"]["output_manifest_path"])

    def test_reruns_stage6_alone_using_existing_stage5_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage5"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage5"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage6(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage6", fake_stage6)

        summary = run_single_stage("stage6", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage5"]["output_manifest_path"])

    def test_reruns_stage7_alone_using_existing_stage6_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage6"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage6"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage7(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage7", fake_stage7)

        summary = run_single_stage("stage7", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage6"]["output_manifest_path"])

    def test_reruns_stage8_alone_using_existing_stage7_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage7"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage7"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage8(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage8", fake_stage8)

        summary = run_single_stage("stage8", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage7"]["output_manifest_path"])

    def test_reruns_stage9_alone_using_existing_stage8_output(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        Path(configs["stage8"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage8"]["output_manifest_path"]).write_text('{"local_path": "a.wav"}\n')

        seen = {}

        def fake_stage9(manifest_path, config, dry_run=False):
            seen["manifest_path"] = Path(manifest_path)
            return {"passed": 1, "dropped": 0, "total": 1}

        monkeypatch.setattr(pipeline_runner, "run_stage9", fake_stage9)

        summary = run_single_stage("stage9", run_dir, configs, input_kind="drive")

        assert summary["passed"] == 1
        assert seen["manifest_path"] == Path(configs["stage8"]["output_manifest_path"])

    def test_unimplemented_stage_raises_pipeline_error(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")

        with pytest.raises(PipelineError) as exc_info:
            run_single_stage("stage10", run_dir, configs, input_kind="drive")
        assert exc_info.value.stage_key == "stage10"

    def test_stage_exception_is_wrapped_in_pipeline_error(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, drive_folder_url="https://drive.google.com/drive/folders/xyz")
        monkeypatch.setattr(pipeline_runner, "run_stage1", lambda config, dry_run=False: (_ for _ in ()).throw(RuntimeError("boom")))

        with pytest.raises(PipelineError) as exc_info:
            run_single_stage("stage1", run_dir, configs, input_kind="drive")
        assert exc_info.value.stage_key == "stage1"


class TestStageRerunReady:
    def test_stage1_ready_only_for_drive_input(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage1", run_dir, configs, "drive") is True
        assert stage_rerun_ready("stage1", run_dir, configs, "zip") is False

    def test_stage2_ready_for_drive_only_once_stage1_output_dir_has_files(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage2", run_dir, configs, "drive") is False

        stage1_out = Path(configs["stage1"]["output_dir"])
        stage1_out.mkdir(parents=True)
        assert stage_rerun_ready("stage2", run_dir, configs, "drive") is False  # empty dir

        (stage1_out / "clip.wav").write_bytes(b"x")
        assert stage_rerun_ready("stage2", run_dir, configs, "drive") is True

    def test_stage2_ready_for_zip_once_upload_or_extracted_dir_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage2", run_dir, configs, "zip") is False

        uploaded_zip_path(run_dir).parent.mkdir(parents=True, exist_ok=True)
        uploaded_zip_path(run_dir).write_bytes(b"pk\x03\x04")
        assert stage_rerun_ready("stage2", run_dir, configs, "zip") is True

    def test_stage3_and_stage4_ready_once_their_input_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage3", run_dir, configs, "drive") is False
        assert stage_rerun_ready("stage4", run_dir, configs, "drive") is False

        Path(configs["stage2"]["manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage2"]["manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage3", run_dir, configs, "drive") is True

        Path(configs["stage3"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage4", run_dir, configs, "drive") is True

    def test_stage5_ready_once_stage4_output_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage5", run_dir, configs, "drive") is False

        Path(configs["stage4"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage4"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage5", run_dir, configs, "drive") is True

    def test_stage6_ready_once_stage5_output_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage6", run_dir, configs, "drive") is False

        Path(configs["stage5"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage5"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage6", run_dir, configs, "drive") is True

    def test_stage7_ready_once_stage6_output_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage7", run_dir, configs, "drive") is False

        Path(configs["stage6"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage6"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage7", run_dir, configs, "drive") is True

    def test_stage8_ready_once_stage7_output_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage8", run_dir, configs, "drive") is False

        Path(configs["stage7"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage7"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage8", run_dir, configs, "drive") is True

    def test_stage9_ready_once_stage8_output_manifest_exists(self, tmp_path):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir)
        assert stage_rerun_ready("stage9", run_dir, configs, "drive") is False

        Path(configs["stage8"]["output_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(configs["stage8"]["output_manifest_path"]).write_text("{}\n")
        assert stage_rerun_ready("stage9", run_dir, configs, "drive") is True


class TestSheetFlow:
    """The sheet-driven loop: stage0 -> 2..9 -> stage10, with stage2 wired
    to rejoin stage0's metadata so language/genre reach the publish."""

    @pytest.fixture
    def stub_stages(self, monkeypatch):
        calls = {}

        def make(key, arity):
            def fake(*args, dry_run=False, **kwargs):
                calls[key] = {"args": [str(a) for a in args[:arity]], "kwargs": kwargs, "dry_run": dry_run}
                return {"passed": 1, "dropped": 0, "total": 1}

            return fake

        # stage0 takes (config); the rest take (input_path, config).
        monkeypatch.setattr(pipeline_runner, "run_stage0", make("stage0", 0))
        for number in range(2, 11):
            monkeypatch.setattr(pipeline_runner, f"run_stage{number}", make(f"stage{number}", 1))
        return calls

    def test_runs_stage0_through_stage10_in_order(self, tmp_path, stub_stages):
        started, done, skipped = [], [], []

        results = run_pipeline(
            run_dir=tmp_path / "run",
            input_kind="sheet",
            on_stage_start=started.append,
            on_stage_done=lambda key, summary: done.append(key),
            on_stage_skipped=lambda key, reason: skipped.append(key),
        )

        expected = ["stage0"] + [f"stage{n}" for n in range(2, 11)]
        assert started == expected
        assert done == expected
        assert skipped == ["stage1"]  # the Drive-folder front door isn't used here
        assert set(results) == set(expected)

    def test_stage2_globs_stage0_output_and_rejoins_its_manifest(self, tmp_path, stub_stages):
        run_dir = tmp_path / "run"
        configs = build_stage_configs(run_dir, input_kind="sheet")

        run_pipeline(run_dir=run_dir, input_kind="sheet", configs=configs)

        assert stub_stages["stage2"]["args"] == [str(run_dir / "raw" / "stage0")]
        # Without this, language/genre die at stage2's glob and stage10 has
        # nowhere to publish to.
        assert configs["stage2"]["upstream_manifest_path"] == str(
            run_dir / "manifests" / "stage0_manifest.jsonl"
        )

    def test_stage10_reads_the_stage9_manifest(self, tmp_path, stub_stages):
        run_dir = tmp_path / "run"
        run_pipeline(run_dir=run_dir, input_kind="sheet")

        assert stub_stages["stage10"]["args"] == [str(run_dir / "manifests" / "stage9_manifest.jsonl")]

    def test_row_limit_and_tabs_reach_stage0s_config(self, tmp_path):
        configs = build_stage_configs(
            tmp_path / "run", input_kind="sheet", sheet_tabs=["YouTube-Tamil"], max_rows=1
        )

        assert configs["stage0"]["sheet_tabs"] == ["YouTube-Tamil"]
        assert configs["stage0"]["max_rows"] == 1

    def test_a_blank_spreadsheet_id_does_not_clobber_the_configured_one(self, tmp_path):
        # An empty box in the UI should fall back to configs/stage0.yaml,
        # not blank out the spreadsheet the pipeline is pointed at.
        configs = build_stage_configs(tmp_path / "run", input_kind="sheet", spreadsheet_id="")
        from src.stage0_sheet_intake.sheet_intake import load_config as load_stage0_config

        assert configs["stage0"]["spreadsheet_id"] == load_stage0_config(
            pipeline_runner.STAGE0_CONFIG_PATH
        )["spreadsheet_id"]

    def test_drive_and_zip_runs_do_not_publish(self, tmp_path, stub_stages):
        monkey_configs = build_stage_configs(tmp_path / "d", input_kind="drive")
        with pytest.raises(PipelineError) as exc:
            run_single_stage("stage10", tmp_path / "d", monkey_configs, "drive")
        assert "only runs for tracking-sheet input" in str(exc.value)

    def test_zip_runs_leave_stage2s_upstream_manifest_unset(self, tmp_path):
        configs = build_stage_configs(tmp_path / "run", input_kind="zip")
        assert configs["stage2"]["upstream_manifest_path"] is None
