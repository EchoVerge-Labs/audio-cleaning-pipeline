"""Exercise real spawned workers without downloading speech models."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from src.worldspeech import workers
from src.worldspeech.checkpoints import RecordCache


class Language:
    def classify(self, path, top_k):
        if path.stem == "bad":
            raise RuntimeError("inference failed")
        return [(path.stem, os.getpid())]


def init_fake(stage, settings, cache):
    workers._init_worker(stage, settings, cache)
    workers._backend = Language()


def record(name):
    return {"source_dataset_id": name, "local_path": str(Path(name + ".wav"))}


def test_spawned_predictions_preserve_order_and_resume(tmp_path, monkeypatch):
    records = [record(str(index)) for index in range(8)]
    settings = {"workers": 2, "top_k": 3}
    cache = RecordCache(tmp_path, "language", settings)
    pools = []

    def pool(**kwargs):
        pools.append(kwargs)
        return ProcessPoolExecutor(**{**kwargs, "initializer": init_fake})

    monkeypatch.setattr(workers, "ProcessPoolExecutor", pool)
    progress = []
    results = list(
        workers.predictions(
            records,
            "language",
            settings,
            cache,
            progress=lambda stage, values: progress.append((stage, values)),
        )
    )
    assert pools[0]["max_workers"] == 2
    assert pools[0]["mp_context"].get_start_method() == "spawn"
    assert [item for item, _ in results] == records
    assert [scores[0][0] for _, scores in results] == [str(i) for i in range(8)]
    assert all(scores[0][1] != os.getpid() for _, scores in results)
    assert [values["record"] for _, values in progress] == list(range(1, 9))

    # Real production initializer, deliberately missing model settings: a
    # successful resume must read checkpoints without constructing a model.
    monkeypatch.setattr(workers, "ProcessPoolExecutor", ProcessPoolExecutor)
    resumed = list(workers.predictions(records, "language", settings, cache))
    assert json.dumps(resumed) == json.dumps(results)


def test_worker_failure_keeps_successful_checkpoints(tmp_path, monkeypatch):
    settings = {"workers": 2, "top_k": 3}
    cache = RecordCache(tmp_path, "language", settings)

    def pool(**kwargs):
        return ProcessPoolExecutor(**{**kwargs, "initializer": init_fake})

    monkeypatch.setattr(workers, "ProcessPoolExecutor", pool)
    with pytest.raises(RuntimeError, match="inference failed"):
        list(
            workers.predictions(
                [record("good"), record("bad"), record("also_good")],
                "language",
                settings,
                cache,
            )
        )
    for name in ("good", "also_good"):
        assert (
            cache.call(record(name), lambda: pytest.fail("Lost checkpoint"))[0][0]
            == name
        )
    # A failed prediction must be retried rather than cached.
    assert cache.call(record("bad"), lambda: "retried") == "retried"


def test_speech_workers_reuse_model_and_override_gender(tmp_path, monkeypatch):
    calls = []

    class Speech:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def segment(self, path):
            if path.stem == "bad":
                raise RuntimeError("model failed")
            return [("speech", 0, 2)]

    monkeypatch.setattr(workers, "InaSpeechMusicBackend", Speech)
    settings = {"vad_engine": "smn", "detect_gender": True}
    cache = RecordCache(tmp_path, "speech", settings)
    workers._init_worker("speech", settings, cache)
    assert workers._process_record(record("one")) == [("speech", 0, 2)]
    assert workers._process_record(record("two")) == [("speech", 0, 2)]
    assert calls == [{"vad_engine": "smn", "detect_gender": True, "use_torch_gpu": True}]
    with pytest.raises(
        RuntimeError, match="Speech validation failed for bad: model failed"
    ):
        list(
            workers.predictions(
                [record("bad")],
                "speech",
                settings,
                cache,
                backend=Speech(),
            )
        )
