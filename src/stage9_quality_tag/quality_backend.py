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
from typing import Dict, Protocol

# DNSMOS P.835 returns four scores and the pipeline wants three of them:
#
#   ovrl  overall perceptual quality -- the corpus's `quality_score`
#   bak   *background* quality: 5 = no audible noise behind the speech,
#         1 = intrusive. The only thing in the stack that measures how
#         clean a clip's background is, which is what stage 10 renders
#         into `acoustic_condition`.
#   sig   speech-signal quality on its own, distortion aside from noise
#   p808  the single-number P.808 estimate; kept for completeness
#
# Scoring is one model pass, so returning all four costs nothing over
# returning one -- the earlier version simply discarded three.
SCORE_KEYS = {"ovrl_mos": "ovrl", "sig_mos": "sig", "bak_mos": "bak", "p808_mos": "p808"}


class QualityBackend(Protocol):
    def score(self, path: Path, sample_rate: int) -> Dict[str, float]:
        """Return DNSMOS scores keyed `ovrl`/`sig`/`bak`/`p808`, each roughly [1, 5].

        `ovrl` is required; a backend that can't produce the others may
        omit them, and the stage records whatever it gets.
        """
        ...


class DNSMOSBackend:
    """Real DNSMOS (via the `speechmos` package)-backed implementation of QualityBackend."""

    def __init__(self):
        # Force onnxruntime to prioritize GPU providers, as speechmos doesn't 
        # expose a way to pass the `providers` argument to InferenceSession.
        import onnxruntime as ort
        self._original_init = ort.InferenceSession.__init__
        
        def _gpu_init(_self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            if providers is None:
                providers = ['CUDAExecutionProvider', 'CoreMLExecutionProvider', 'CPUExecutionProvider']
            self._original_init(_self, path_or_bytes, sess_options=sess_options, providers=providers, provider_options=provider_options, **kwargs)
            
        ort.InferenceSession.__init__ = _gpu_init

    def score(self, path: Path, sample_rate: int) -> Dict[str, float]:
        from speechmos import dnsmos

        # dnsmos.run() only accepts 16kHz audio (raises ValueError
        # otherwise) and returns a plain dict for a single file path input.
        result = dnsmos.run(str(path), sr=sample_rate)
        return {name: float(result[key]) for key, name in SCORE_KEYS.items() if key in result}
