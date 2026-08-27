"""Silero VAD backend for stage4.

Exposed behind the `VadBackend` protocol so `vad_segment.process()` can be
unit-tested with an in-memory fake instead of loading the real model.
`torch`/`silero-vad` are only imported inside `SileroVadBackend.__init__`
(not at module scope), so this module stays importable without the `torch`
optional dependency group installed -- mirrors stage1's drive_client.py
lazy-import pattern.
"""

from __future__ import annotations

from typing import List, Protocol, Tuple

import numpy as np

# Silero VAD only supports these two sample rates.
SUPPORTED_SAMPLE_RATES = (8000, 16000)


class VadBackend(Protocol):
    def get_speech_timestamps(self, audio: np.ndarray, sample_rate: int) -> List[Tuple[float, float]]: ...


class SileroVadBackend:
    """Real Silero VAD-backed implementation of VadBackend."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 300,
        speech_pad_ms: int = 30,
    ):
        from silero_vad import get_speech_timestamps, load_silero_vad

        self._model = load_silero_vad()
        self._get_speech_timestamps = get_speech_timestamps
        self._threshold = threshold
        self._min_speech_duration_ms = min_speech_duration_ms
        self._min_silence_duration_ms = min_silence_duration_ms
        self._speech_pad_ms = speech_pad_ms
        
        import torch
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
            
        self._model = self._model.to(self._device)

    def get_speech_timestamps(self, audio: np.ndarray, sample_rate: int) -> List[Tuple[float, float]]:
        import torch

        tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32)).to(self._device)
        spans = self._get_speech_timestamps(
            tensor,
            self._model,
            sampling_rate=sample_rate,
            threshold=self._threshold,
            min_speech_duration_ms=self._min_speech_duration_ms,
            min_silence_duration_ms=self._min_silence_duration_ms,
            speech_pad_ms=self._speech_pad_ms,
            return_seconds=True,
        )
        return [(float(s["start"]), float(s["end"])) for s in spans]
