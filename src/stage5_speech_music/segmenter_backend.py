"""inaSpeechSegmenter backend for stage5.

Exposed behind the `SpeechMusicBackend` protocol so `speech_music.process()`
can be unit-tested with an in-memory fake instead of loading the real
(TensorFlow-based) model. `inaSpeechSegmenter` is only imported inside
`InaSpeechMusicBackend.__init__` (not at module scope), so this module
stays importable without the `inaseg` optional dependency group installed
-- mirrors stage4's vad_backend.py lazy-import pattern.

Unlike stage4's VadBackend (which takes a decoded numpy array),
inaSpeechSegmenter decodes media itself, so this backend takes a file path.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Protocol, Tuple

# Labels inaSpeechSegmenter can emit under vad_engine="smn" (speech/music/
# noise/no-energy). With detect_gender=True, speech is split into "male"/
# "female" instead of "speech" -- included here so speech-ratio scoring
# stays correct regardless of that setting.
SPEECH_LABELS = frozenset({"speech", "male", "female"})


class SpeechMusicBackend(Protocol):
    def segment(self, path: Path) -> List[Tuple[str, float, float]]: ...


class InaSpeechMusicBackend:
    """Real inaSpeechSegmenter-backed implementation of SpeechMusicBackend."""

    def __init__(self, vad_engine: str = "smn", detect_gender: bool = False):
        import os

        # inaSpeechSegmenter 0.7.6 was built for Keras 2. Under Keras 3
        # (bundled with TF >=2.16) its Sequential models fail with an
        # input-shape mismatch.  Setting this env var before import forces
        # TF to use the tf-keras compat package (Keras 2 API) instead.
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        # Streamlit keeps the model alive in a long-running script process.
        # Limiting TensorFlow's CPU pools avoids an occasional macOS thread
        # pool deadlock on the first inference in that process.
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")

        # inaSpeechSegmenter calls `numpy.lib.pad()` which was removed in
        # NumPy 2.0 (it was always just an alias for `numpy.pad`).  Shim it
        # back in before the import so the library works without downgrading.
        import numpy as _np

        if not hasattr(_np.lib, "pad"):
            _np.lib.pad = _np.pad  # type: ignore[attr-defined]

        from src.compat import neutralize_keras_lazy_loader_recursion
        neutralize_keras_lazy_loader_recursion()

        from inaSpeechSegmenter import Segmenter
        
        # Configure TensorFlow to use GPU memory growth if a GPU is available.
        # Note: On Apple Silicon, this requires `tensorflow-metal` to be installed.
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass

        self._segmenter = Segmenter(vad_engine=vad_engine, detect_gender=detect_gender)

    def segment(self, path: Path) -> List[Tuple[str, float, float]]:
        spans = self._segmenter(str(path))
        return [(label, float(start), float(end)) for label, start, end in spans]
