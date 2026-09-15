"""pyannote-audio backend for stage7.

Exposed behind the `DiarizationBackend` protocol so
`speaker_diarization.process()` can be unit-tested with an in-memory fake
instead of loading the real (torch-based) model. `pyannote.audio` is only
imported inside `PyannoteDiarizationBackend.__init__` (not at module
scope), so this module stays importable without the `diarize` optional
dependency group installed -- mirrors stage4/5/6's lazy-import pattern.

pyannote's pretrained diarization pipelines are gated on the Hugging Face
Hub: accept the model's license at its model page (and at
pyannote/segmentation-3.0's, which the pipeline loads internally), then
put a token in `secrets/huggingface_secret.json` -- mirrors stage1's
credentials_path/token_path convention, everything under secrets/ is
gitignored.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import List, Optional, Protocol, Tuple


class DiarizationBackend(Protocol):
    def diarize(self, path: Path) -> List[Tuple[float, float, str]]:
        """Return (start_s, end_s, speaker_label) for every speaker turn
        pyannote detected in the clip."""
        ...


def _load_hf_token(hf_token_path: Path) -> Optional[str]:
    """Read `{"token": "hf_..."}` from `hf_token_path`, falling back to the
    `HF_TOKEN` environment variable if the file doesn't exist or has no
    token in it. Returns None if neither source has a token -- pyannote
    will then only be able to load ungated models."""
    if hf_token_path.exists():
        data = json.loads(hf_token_path.read_text(encoding="utf-8") or "{}")
        token = data.get("token")
        if token:
            return token
    return os.environ.get("HF_TOKEN")


class PyannoteDiarizationBackend:
    """Real pyannote-audio-backed implementation of DiarizationBackend."""

    def __init__(
        self,
        model_source: str = "pyannote/speaker-diarization-3.1",
        hf_token_path: Path = Path("secrets/huggingface_secret.json"),
    ):
        # pyannote's import walks sys.modules (via inspect.getmodule),
        # which crashes on the lazy proxies SpeechBrain leaves behind if
        # stage 6 ran earlier in this process. Stage 6 already cleans up
        # after itself; this repeats it because *this* is the import that
        # dies, and a standalone stage 7 rerun after a stage 6 one should
        # not depend on that ordering. No-op when SpeechBrain was never
        # imported. See src/compat.py.
        from src.compat import evict_unloadable_module_proxies, neutralize_speechbrain_lazy_dunders

        evict_unloadable_module_proxies()

        from pyannote.audio import Pipeline

        # Again, *after* the import: pyannote pulls SpeechBrain in itself,
        # which re-registers the proxies the eviction above just cleared.
        # Patching the class (rather than the module table) is what makes
        # it stick through Pipeline.from_pretrained, where lightning calls
        # inspect.stack() and would otherwise trip on them.
        neutralize_speechbrain_lazy_dunders()

        # pyannote-audio 4.x renamed from_pretrained's auth kwarg from
        # use_auth_token to token (following huggingface_hub's own
        # deprecation of use_auth_token).
        self._pipeline = Pipeline.from_pretrained(model_source, token=_load_hf_token(Path(hf_token_path)))

        # Move the pipeline to the best available device: CUDA > MPS (Apple
        # Silicon GPU) > CPU.  pyannote-audio 3.x/4.x pipelines expose
        # .to(device) just like a torch.nn.Module.
        import torch

        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        self._pipeline = self._pipeline.to(device)
        self._device = device
        self.runtime_details = {
            "device": str(device),
            "pipeline_device": str(self._pipeline.device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "python": sys.executable,
            "torch_version": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "model_source": model_source,
            "segmentation_device": str(getattr(getattr(self._pipeline, "_segmentation", None), "device", "unknown")),
            "embedding_device": str(getattr(getattr(self._pipeline, "_embedding", None), "device", "unknown")),
            "segmentation_batch_size": getattr(self._pipeline, "segmentation_batch_size", None),
            "embedding_batch_size": getattr(self._pipeline, "embedding_batch_size", None),
        }

    def _load_audio(self, path: Path) -> dict:
        """Read a clip into the in-memory form pyannote accepts.

        Deliberately not passing the path: pyannote-audio 4.x decodes files
        through torchcodec, whose native libraries need FFmpeg's *shared*
        DLLs (avcodec/avformat). A static FFmpeg build -- what Windows
        package managers usually install, and what's on PATH here -- ships
        `ffmpeg.exe` but none of those, so every clip fails with

            Could not load libtorchcodec ... libtorchcodec_core9.dll

        and the stage drops the whole run for a reason that has nothing to
        do with the audio. soundfile already decodes these clips (stage 3
        wrote them), so reading them here removes the dependency entirely
        and skips a redundant decode.

        pyannote wants (channel, time); soundfile gives (time, channel).
        The waveform is moved to the same device as the pipeline so MPS/CUDA
        inference works without a host-device copy mid-call.
        """
        import soundfile as sf
        import torch

        signal, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        device = getattr(self, "_device", torch.device("cpu"))
        waveform = torch.from_numpy(signal.T).to(device)
        return {"waveform": waveform, "sample_rate": sample_rate}

    def diarize(self, path: Path) -> List[Tuple[float, float, str]]:
        self.last_timing = {}
        started = perf_counter()
        audio = self._load_audio(path)
        loaded = perf_counter()
        self.last_timing.update(
            audio_load_s=loaded - started,
            audio_duration_s=audio["waveform"].shape[-1] / audio["sample_rate"],
        )
        output = self._pipeline(audio)
        # pyannote-audio 4.x wraps the Annotation in a DiarizeOutput
        # dataclass (`.speaker_diarization`); 3.x returns the Annotation
        # directly. Support both so this backend works across versions.
        annotation = getattr(output, "speaker_diarization", output)
        spans = [
            (float(segment.start), float(segment.end), str(speaker))
            for segment, _track, speaker in annotation.itertracks(yield_label=True)
        ]
        # pyannote returns CPU annotations; this measures wall time through
        # materialized results, including its CPU work, not GPU kernel time.
        self.last_timing["inference_s"] = perf_counter() - loaded
        return spans
