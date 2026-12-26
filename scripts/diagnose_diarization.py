"""Compare both diarization paths on the server using identical clips/model.

Run with: python scripts/diagnose_diarization.py --run-dir data/worldspeech/runs/ID
Uses saved settings and temporary outputs on the run's filesystem. Does not
change the run or publish anything. This is a fresh-process comparison, not a
measurement of an already-running Streamlit process.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage7_speaker_diarization import speaker_diarization as stage7
from src.worldspeech.checkpoints import atomic_text
from src.worldspeech.io import read_manifest, write_manifest
from src.worldspeech.pipeline import diarize


def emit(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def compare(manifest, settings, directory, backend, synchronize=lambda: None):
    class TimedBackend:
        def __init__(self):
            self.seconds = 0.0
            self.calls = 0

        def diarize(self, path):
            emit("clip_start", path=str(path))
            synchronize()
            started = perf_counter()
            try:
                return backend.diarize(path)
            finally:
                synchronize()
                elapsed = perf_counter() - started
                self.seconds += elapsed
                self.calls += 1
                emit("clip_end", seconds=elapsed)

    reports = []
    for name in ("youtube", "worldspeech", "worldspeech_cached"):
        output_dir = directory / ("youtube" if name == "youtube" else "worldspeech")
        output_dir.mkdir(exist_ok=True)
        config = {
            **settings,
            "output_manifest_path": str(output_dir / "diarization.jsonl"),
            "dropped_log_path": str(output_dir / "dropped.jsonl"),
        }
        timed = TimedBackend()
        emit("path_start", name=name)
        started = perf_counter()
        if name == "youtube":
            stage7.process(manifest, config, diarization_backend=timed)
        else:
            # Include the synchronous progress-file writes used by WorldSpeech.
            def progress(stage, values, output_dir=output_dir):
                atomic_text(
                    output_dir / "run_state.json",
                    json.dumps({"stage": stage, **values}),
                )

            diarize(manifest, {}, output_dir, config, backend=timed, progress=progress)
        elapsed = perf_counter() - started
        report = {
            "name": name,
            "total_seconds": elapsed,
            "backend_seconds": timed.seconds,
            "outside_backend_seconds": max(0.0, elapsed - timed.seconds),
            "backend_calls": timed.calls,
            "passed": len(read_manifest(Path(config["output_manifest_path"]))),
            "dropped": len(read_manifest(Path(config["dropped_log_path"]))),
        }
        reports.append(report)
        emit("path_result", **report)
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--clips", type=int, default=3)
    args = parser.parse_args(argv)
    if args.clips < 1:
        parser.error("--clips must be positive")

    import torch
    import yaml

    from src.stage7_speaker_diarization.diarization_backend import (
        PyannoteDiarizationBackend,
    )

    saved = yaml.safe_load((args.run_dir / "stage_configs.yaml").read_text())
    settings = saved["diarization"]
    manifest = next(
        (
            args.run_dir / "manifests" / f"{name}.jsonl"
            for name in ("language", "speech", "format")
            if (args.run_dir / "manifests" / f"{name}.jsonl").exists()
        ),
        None,
    )
    if manifest is None:
        parser.error("No completed pre-diarization manifest in this run")
    records = read_manifest(manifest)[: args.clips]
    if not records:
        parser.error("The pre-diarization manifest is empty")
    emit(
        "runtime",
        python=sys.executable,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        pyannote=version("pyannote.audio"),
        model=settings["model_source"],
        source_manifest=str(manifest),
        clips=len(records),
    )
    started = perf_counter()
    backend = PyannoteDiarizationBackend(
        model_source=settings["model_source"],
        hf_token_path=Path(settings["hf_token_path"]),
    )
    device = backend._device
    emit(
        "model_loaded",
        device=str(device),
        pipeline_device=str(backend._pipeline.device),
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        seconds=perf_counter() - started,
    )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    emit("warmup_start")
    backend.diarize(Path(records[0]["local_path"]))
    synchronize()
    emit("warmup_end")
    with tempfile.TemporaryDirectory(
        prefix="diarization-check-", dir=args.run_dir.parent
    ) as temporary:
        directory = Path(temporary)
        selected = write_manifest(directory / "input.jsonl", records)
        reports = compare(selected, settings, directory, backend, synchronize)
    return int(
        any(report["dropped"] or report["passed"] != len(records) for report in reports)
    )


if __name__ == "__main__":
    raise SystemExit(main())
