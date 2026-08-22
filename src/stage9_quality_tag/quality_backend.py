"""DNSMOS backend for stage9, via the `speechmos` package (a thin wrapper
around Microsoft's pretrained DNSMOS P.835 ONNX models -- no torch/
TensorFlow needed, just onnxruntime).

Exposed behind the `QualityBackend` protocol so `quality_tag.process()` can
be unit-tested with an in-memory fake instead of loading the real model.
`speechmos` is only imported inside `DNSMOSBackend.score` (not at module
scope), so this module stays importable without the `quality` optional
dependency group installed -- mirrors stage4-7's lazy-import pattern.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class QualityBackend(Protocol):
    def score(self, path: Path, sample_rate: int) -> float:
        """Return an overall (OVRL) DNSMOS quality score, roughly in [1, 5]."""
        ...


class DNSMOSBackend:
    """Real DNSMOS (via the `speechmos` package)-backed implementation of QualityBackend."""

    def score(self, path: Path, sample_rate: int) -> float:
        from speechmos import dnsmos

        # dnsmos.run() only accepts 16kHz audio (raises ValueError
        # otherwise) and returns a plain dict -- keyed "ovrl_mos"/
        # "sig_mos"/"bak_mos"/"p808_mos" -- for a single file path input.
        result = dnsmos.run(str(path), sr=sample_rate)
        return float(result["ovrl_mos"])
