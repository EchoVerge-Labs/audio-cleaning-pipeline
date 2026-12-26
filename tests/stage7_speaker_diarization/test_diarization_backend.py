"""Tests for stage7's pyannote backend.

Two separate concerns:

- `_load_hf_token`: file-vs-env-var resolution for the gated pyannote
  models.
- the audio loading, which hands pyannote an in-memory waveform rather
  than a path. pyannote-audio 4.x decodes paths through torchcodec, whose
  native libraries need FFmpeg's *shared* DLLs; a static FFmpeg build (the
  usual Windows package-manager install) ships none, and every clip then
  fails with "Could not load libtorchcodec_core9.dll" -- a whole run
  dropped for a reason unrelated to the audio. soundfile already reads
  these clips, so passing the waveform removes the dependency instead of
  working around it.

Neither imports pyannote.audio (that only happens inside
PyannoteDiarizationBackend.__init__), so no `diarize` extra is required --
the audio tests drive a fake pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
torch = pytest.importorskip("torch")

from src.stage7_speaker_diarization.diarization_backend import (
    PyannoteDiarizationBackend,
    _load_hf_token,
)


class TestLoadHfToken:
    def test_reads_token_from_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"token": "hf_from_file"}))

        assert _load_hf_token(token_path) == "hf_from_file"

    def test_file_takes_priority_over_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"token": "hf_from_file"}))

        assert _load_hf_token(token_path) == "hf_from_file"

    def test_falls_back_to_env_var_when_file_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        missing_path = tmp_path / "does_not_exist.json"

        assert _load_hf_token(missing_path) == "hf_from_env"

    def test_falls_back_to_env_var_when_file_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text("")

        assert _load_hf_token(token_path) == "hf_from_env"

    def test_falls_back_to_env_var_when_file_has_no_token_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        token_path = tmp_path / "huggingface_secret.json"
        token_path.write_text(json.dumps({"note": "forgot to fill this in"}))

        assert _load_hf_token(token_path) == "hf_from_env"

    def test_returns_none_when_neither_source_has_a_token(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        missing_path = tmp_path / "does_not_exist.json"

        assert _load_hf_token(missing_path) is None


SAMPLE_RATE = 16000

pytest.importorskip("torch", reason="backend audio loading is torch-tensor based")


class FakeSegment:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class FakeAnnotation:
    def __init__(self, tracks):
        self._tracks = tracks

    def itertracks(self, yield_label=False):
        for start, end, speaker in self._tracks:
            yield FakeSegment(start, end), "_", speaker


class FakePipeline:
    """Records what it was called with, so the test can assert it got a
    waveform dict and never a path string."""

    def __init__(self, tracks=((0.0, 1.0, "SPEAKER_00"),)):
        self.calls = []
        self._tracks = tracks

    def __call__(self, audio):
        self.calls.append(audio)
        if isinstance(audio, (str, Path)):
            raise AssertionError(
                "pyannote was given a path -- that routes through torchcodec, "
                "which needs FFmpeg shared DLLs the pipeline shouldn't depend on"
            )
        return FakeAnnotation(self._tracks)


def _backend(pipeline) -> PyannoteDiarizationBackend:
    """Build the backend without running __init__ (which imports pyannote)."""
    backend = object.__new__(PyannoteDiarizationBackend)
    backend._pipeline = pipeline
    backend._device = torch.device("cpu")  # __init__ is bypassed, so set what it would
    return backend


@pytest.fixture
def clip(tmp_path) -> Path:
    path = tmp_path / "clip_000.wav"
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 2, 2 * SAMPLE_RATE, endpoint=False))).astype("float32")
    sf.write(str(path), tone, SAMPLE_RATE)
    return path


def test_pipeline_receives_a_waveform_not_a_path(clip):
    pipeline = FakePipeline()

    _backend(pipeline).diarize(clip)

    (audio,) = pipeline.calls
    assert set(audio) == {"waveform", "sample_rate"}
    assert audio["sample_rate"] == SAMPLE_RATE


def test_waveform_is_channel_first(clip):
    # soundfile hands back (time, channel); pyannote wants (channel, time).
    # Getting this backwards makes a 2 second clip look like a 2 sample one.
    pipeline = FakePipeline()

    _backend(pipeline).diarize(clip)

    waveform = pipeline.calls[0]["waveform"]
    assert waveform.shape == (1, 2 * SAMPLE_RATE)


def test_returns_speaker_spans(clip):
    pipeline = FakePipeline(tracks=((0.0, 1.5, "SPEAKER_00"), (1.4, 2.0, "SPEAKER_01")))

    spans = _backend(pipeline).diarize(clip)

    assert spans == [(0.0, 1.5, "SPEAKER_00"), (1.4, 2.0, "SPEAKER_01")]


def test_supports_the_4x_diarizeoutput_wrapper(clip):
    class Wrapped:
        speaker_diarization = FakeAnnotation([(0.0, 1.0, "SPEAKER_00")])

    class WrappingPipeline(FakePipeline):
        def __call__(self, audio):
            super().__call__(audio)
            return Wrapped()

    # 3.x returns the Annotation directly, 4.x wraps it -- both must work.
    assert _backend(WrappingPipeline()).diarize(clip) == [(0.0, 1.0, "SPEAKER_00")]


def test_timing_separates_audio_loading_from_inference(clip, monkeypatch):
    from src.stage7_speaker_diarization import diarization_backend as module

    clock = iter([1.0, 3.0, 8.0])
    monkeypatch.setattr(module, "perf_counter", lambda: next(clock))
    backend = _backend(FakePipeline())
    backend.diarize(clip)
    assert backend.last_timing == {
        "audio_load_s": 2.0, "audio_duration_s": 2.0, "inference_s": 5.0,
    }


@pytest.mark.parametrize("cuda,mps,expected", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_reports_the_device_actually_selected(cuda, mps, expected, monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch

    from src import compat

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def to(self, device):
            self.device = device
            self._segmentation = SimpleNamespace(device=device)
            self._embedding = SimpleNamespace(device=device)
            return self

    module = ModuleType("pyannote.audio")
    module.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", module)
    monkeypatch.setattr(compat, "evict_unloadable_module_proxies", lambda: None)
    monkeypatch.setattr(compat, "neutralize_speechbrain_lazy_dunders", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Test GPU")
    backend = PyannoteDiarizationBackend(hf_token_path=tmp_path / "missing.json")
    assert str(backend._device) == expected
    for key in ("device", "pipeline_device", "segmentation_device", "embedding_device"):
        assert backend.runtime_details[key] == expected
    assert backend.runtime_details["python"] == sys.executable
