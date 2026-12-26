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
from typing import Dict, Iterable, List, Optional, Protocol, Tuple

from src.device import resolve_device


class LanguageIdBackend(Protocol):
    def classify(
        self, path: Path, top_k: int, include: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, float]]:
        """Return up to `top_k` (language_code, probability) pairs, sorted
        by probability descending.

        Any language code in `include` that didn't make the top k is
        appended after them with its own probability -- how stage 6 learns
        how much weight the sheet's expected language got even when some
        other language won. Appending keeps the list sorted: a language
        outside the top k can't outscore anything inside it.
        """
        ...


def _parse_lang_code(label: str) -> str:
    return label.split(":", 1)[0].strip()


def _local_strategy():
    """SpeechBrain's file-fetch strategy: copy rather than symlink.

    Imported lazily like everything else SpeechBrain, and tolerant of the
    name moving between versions -- returning None just falls back to
    SpeechBrain's own default.
    """
    try:
        from speechbrain.utils.fetching import LocalStrategy

        return LocalStrategy.COPY
    except (ImportError, AttributeError):  # pragma: no cover - version drift
        return None


class VoxLingua107Backend:
    """Real SpeechBrain VoxLingua107-backed implementation of LanguageIdBackend."""

    def __init__(
        self,
        source: str = "speechbrain/lang-id-voxlingua107-ecapa",
        savedir: str = "pretrained_models/lang-id-voxlingua107-ecapa",
        device: str = "auto",
        empty_cache_every: int = 50,
    ):
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier

        # SpeechBrain leaves lazy proxies for its optional integrations in
        # sys.modules that raise ImportError on any attribute access,
        # which breaks anything that later walks the module table --
        # notably stage 7's pyannote import, in the same process. Clean
        # up here, at the source, right after the import that creates
        # them. See src/compat.py for the full story.
        from src.compat import evict_unloadable_module_proxies, neutralize_speechbrain_lazy_dunders

        neutralize_speechbrain_lazy_dunders()
        evict_unloadable_module_proxies()

        self._torch = torch
        device = resolve_device(device)
        # Variable-length inputs fragment the CUDA caching allocator; handing
        # the cached blocks back every N clips keeps VRAM bounded. Cheap
        # (one device sync) next to the model call itself.
        self._empty_cache_every = empty_cache_every if str(device).startswith("cuda") else 0
        self._calls = 0
        # local_strategy=COPY because SpeechBrain's default is SYMLINK, and
        # creating a symlink on Windows needs either Developer Mode or an
        # elevated process. Without it, fetching the model dies with
        # "OSError: [WinError 1314] A required privilege is not held by the
        # client" -- after the download has already succeeded, which makes
        # it look like a network problem rather than a permissions one.
        # COPY costs one extra copy of the weights on disk and works
        # everywhere.
        strategy = _local_strategy()
        extra = {"local_strategy": strategy} if strategy is not None else {}
        # run_opts is how SpeechBrain places the modules; _load_audio then
        # follows self._classifier.device, so the input tensor lands on the
        # same device without a second config read.
        self._classifier = EncoderClassifier.from_hparams(
            source=source, savedir=savedir, run_opts={"device": device}, **extra
        )

        # Manually set the device attribute because SpeechBrain models usually use this internally 
        # (specifically EncoderClassifier uses it to place input tensors).
        self._classifier.device = torch.device(device)
        self._code_index: Optional[Dict[str, int]] = None

    def _load_audio(self, path: Path):
        """Read a local clip into the tensor `classify_batch` expects.

        Deliberately not `EncoderClassifier.load_audio`: that runs the path
        through SpeechBrain's `split_path`/`fetch` pair, which exists to
        resolve HuggingFace repo sources and mangles a Windows absolute
        path on the way -- `E:\\FYP\\...` comes back as `E:FYP\\...`
        (os.path.join("E:", rest) is drive-*relative*), and every clip then
        fails to open. For a file already on disk that round trip buys
        nothing.

        The normalization it did do still matters, so `audio_normalizer`
        is applied directly -- that's what resamples to the model's rate
        and downmixes to mono.
        """
        import soundfile as sf

        signal, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        tensor = self._torch.from_numpy(signal).to(self._classifier.device)
        return self._classifier.audio_normalizer(tensor, sample_rate)

    def _code_to_index(self) -> Dict[str, int]:
        """VoxLingua107 language code -> output index, built once."""
        if getattr(self, "_code_index", None) is None:
            lab2ind = getattr(self._classifier.hparams.label_encoder, "lab2ind", {}) or {}
            self._code_index = {_parse_lang_code(str(label)): int(idx) for label, idx in lab2ind.items()}
        return self._code_index

    def classify(
        self, path: Path, top_k: int, include: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, float]]:
        signal = self._load_audio(path)
        # inference_mode is not optional on a GPU: SpeechBrain's
        # classify_batch (unlike pyannote's Inference) wraps nothing, so
        # every call builds an autograd graph. On CPU that is merely
        # wasteful; on a 6 GB card the activations accumulate until VRAM
        # saturates and the driver fails the context with an illegal
        # memory access -- after which *every* later clip fails too.
        with self._torch.inference_mode():
            out_prob, _score, _index, _text_lab = self._classifier.classify_batch(signal.unsqueeze(0))
        # classify_batch's out_prob is log-softmax output (the VoxLingua107
        # classifier head is trained with NLLLoss), not raw probabilities --
        # exponentiate before comparing against min_confidence/
        # embedded_language_ratio, both of which are genuine [0, 1] fractions.
        self._calls += 1
        if self._empty_cache_every and self._calls % self._empty_cache_every == 0:
            self._torch.cuda.empty_cache()

        probs = out_prob.exp().squeeze(0)
        k = min(top_k, probs.shape[-1])
        top_probs, top_indices = self._torch.topk(probs, k)

        label_encoder = self._classifier.hparams.label_encoder
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            label = label_encoder.decode_ndim(idx)
            results.append((_parse_lang_code(label), float(prob)))

        present = {code for code, _ in results}
        for code in include or ():
            if code in present:
                continue
            idx = self._code_to_index().get(code)
            if idx is not None:
                results.append((code, float(probs[idx].item())))
                present.add(code)
        return results
