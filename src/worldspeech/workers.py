"""Use YouTube's spawned model-worker pattern with WorldSpeech checkpoints."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.stage5_speech_music.segmenter_backend import InaSpeechMusicBackend
from src.stage6_language_id.langid_backend import VoxLingua107Backend

_backend = None
_stage = None
_settings = None
_cache = None


def _init_worker(stage, settings, cache):
    global _backend, _stage, _settings, _cache
    _backend = None
    _stage, _settings, _cache = stage, settings, cache


def _predict(record, stage, settings, backend):
    path = Path(record["local_path"])
    if stage == "speech":
        return backend.segment(path)
    # Always score the language the dataset states, even outside the top k.
    expected = record.get("expected_matrix_language")
    include = {"include": [expected]} if expected else {}
    return backend.classify(path, top_k=settings["top_k"], **include)


def _process_record(record):
    def infer():
        global _backend
        # Cached clips do not need to load a model. Each process reuses its
        # own model for all remaining clips, as in YouTube stages 5 and 6.
        if _backend is None:
            if _stage == "speech":
                _backend = InaSpeechMusicBackend(
                    vad_engine=_settings["vad_engine"],
                    detect_gender=_settings["detect_gender"],
                    use_torch_gpu=_settings.get("use_torch_gpu", True),
                )
            else:
                _backend = VoxLingua107Backend(
                    source=_settings["model_source"],
                    savedir=_settings["model_savedir"],
                    device=_settings.get("device", "auto"),
                )
        return _predict(record, _stage, _settings, _backend)

    # Each call opens its own SQLite connection and commits a successful
    # prediction immediately, even when another worker fails later.
    return _cache.call(record, infer)


def predictions(records, stage, settings, cache, backend=None, progress=None):
    """Yield predictions in input order so completion timing cannot affect dedup."""

    def resolve(index, record, operation):
        if progress:
            progress(
                stage,
                {
                    "record": index,
                    "source_dataset_id": record["source_dataset_id"],
                    "state": "running",
                },
            )
        try:
            return operation()
        except Exception as exc:
            if stage == "speech":
                raise RuntimeError(
                    f"Speech validation failed for {record['source_dataset_id']}: {exc}"
                ) from exc
            raise

    # Like YouTube, an explicitly supplied backend runs in the parent process.
    if backend is not None:
        for index, record in enumerate(records, start=1):
            yield (
                record,
                resolve(
                    index,
                    record,
                    lambda record=record: cache.call(
                        record, lambda: _predict(record, stage, settings, backend)
                    ),
                ),
            )
        return

    with ProcessPoolExecutor(
        max_workers=settings.get("workers", 5),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(stage, settings, cache),
    ) as executor:
        futures = [executor.submit(_process_record, record) for record in records]
        for index, (record, future) in enumerate(zip(records, futures), start=1):
            yield record, resolve(index, record, future.result)
