"""SpeechBrain VoxLingua107 backend for stage6.

Exposed behind the `LanguageIdBackend` protocol so `language_id.process()`
can be unit-tested with an in-memory fake instead of loading the real
(torch-based) model. `speechbrain` is only imported inside
`VoxLingua107Backend.__init__` (not at module scope), so this module stays
importable without the `langid` optional dependency group installed --
mirrors stage4/stage5's lazy-import pattern.

VoxLingua107's label set encodes each class as "<code>: <language name>"
(e.g. "si: Sinhala"); classify() strips that down to the bare language
code so callers only ever see e.g. "si"/"ta"/"en".
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Protocol, Tuple


class LanguageIdBackend(Protocol):
    def classify(self, path: Path, top_k: int) -> List[Tuple[str, float]]:
        """Return up to `top_k` (language_code, probability) pairs, sorted
        by probability descending."""
        ...


def _parse_lang_code(label: str) -> str:
    return label.split(":", 1)[0].strip()


class VoxLingua107Backend:
    """Real SpeechBrain VoxLingua107-backed implementation of LanguageIdBackend."""

    def __init__(
        self,
        source: str = "speechbrain/lang-id-voxlingua107-ecapa",
        savedir: str = "pretrained_models/lang-id-voxlingua107-ecapa",
    ):
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier

        self._torch = torch
        self._classifier = EncoderClassifier.from_hparams(source=source, savedir=savedir)

    def classify(self, path: Path, top_k: int) -> List[Tuple[str, float]]:
        signal = self._classifier.load_audio(str(path))
        out_prob, _score, _index, _text_lab = self._classifier.classify_batch(signal.unsqueeze(0))
        # classify_batch's out_prob is log-softmax output (the VoxLingua107
        # classifier head is trained with NLLLoss), not raw probabilities --
        # exponentiate before comparing against min_confidence/
        # embedded_language_ratio, both of which are genuine [0, 1] fractions.
        probs = out_prob.exp().squeeze(0)
        k = min(top_k, probs.shape[-1])
        top_probs, top_indices = self._torch.topk(probs, k)

        label_encoder = self._classifier.hparams.label_encoder
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            label = label_encoder.decode_ndim(idx)
            results.append((_parse_lang_code(label), float(prob)))
        return results
