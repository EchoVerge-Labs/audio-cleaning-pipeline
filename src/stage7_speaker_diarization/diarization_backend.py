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
from pathlib import Path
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
        from pyannote.audio import Pipeline

        # pyannote-audio 4.x renamed from_pretrained's auth kwarg from
        # use_auth_token to token (following huggingface_hub's own
        # deprecation of use_auth_token).
        self._pipeline = Pipeline.from_pretrained(model_source, token=_load_hf_token(Path(hf_token_path)))

    def diarize(self, path: Path) -> List[Tuple[float, float, str]]:
        output = self._pipeline(str(path))
        # pyannote-audio 4.x wraps the Annotation in a DiarizeOutput
        # dataclass (`.speaker_diarization`); 3.x returns the Annotation
        # directly. Support both so this backend works across versions.
        annotation = getattr(output, "speaker_diarization", output)
        return [
            (float(segment.start), float(segment.end), str(speaker))
            for segment, _track, speaker in annotation.itertracks(yield_label=True)
        ]
