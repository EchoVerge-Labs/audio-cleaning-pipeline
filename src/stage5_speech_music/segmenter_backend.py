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

    def __init__(self, vad_engine: str = "smn", detect_gender: bool = False, use_torch_gpu: bool = True):
        import os

        # inaSpeechSegmenter 0.7.6 was built for Keras 2. Under Keras 3
        # (bundled with TF >=2.16) its Sequential models fail with an
        # input-shape mismatch.  Setting this env var before import forces
        # TF to use the tf-keras compat package (Keras 2 API) instead.
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        # Keras 3 (the standalone `keras` package) on the torch backend is what
        # lets the networks run on the GPU: the TensorFlow wheel for this
        # platform is CPU-only. Must be set before `keras` is first imported.
        if use_torch_gpu:
            os.environ.setdefault("KERAS_BACKEND", "torch")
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

        #if not hasattr(_np.lib, "pad"):
            #_np.lib.pad = _np.pad  # type: ignore[attr-defined]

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
        self.nn_device = "cpu (tensorflow)"
        if use_torch_gpu:
            self._move_networks_to_torch_gpu()

    def _move_networks_to_torch_gpu(self) -> None:
        """Re-load each of inaSpeechSegmenter's Keras networks on the torch
        backend so inference runs on the GPU.

        Only the neural-network forward pass moves; mel features, Viterbi
        smoothing and ffmpeg decoding stay on CPU, so expect ~1.5-2x on the
        stage overall, not the 20-30x a pure-GPU stage gets. Output was
        checked identical to the stock TensorFlow path on real clips.

        Falls back to the stock networks (with a warning) when there is no
        CUDA device, or Keras was already imported on another backend --
        stage 5 must never fail just because the fast path is unavailable.
        """
        import logging

        import numpy as np

        log = logging.getLogger(__name__)
        try:
            import torch

            if not torch.cuda.is_available():
                log.warning("stage5: no CUDA device -- keeping inaSpeechSegmenter's networks on CPU")
                return
            import keras

            if keras.backend.backend() != "torch":
                log.warning("stage5: Keras backend is %r, not torch -- keeping networks on CPU", keras.backend.backend())
                return
            from inaSpeechSegmenter.remote_utils import get_remote

            class _TorchNN:
                run_eagerly = False

                def __init__(self, path):
                    self._model = keras.models.load_model(path, compile=False)

                def predict(self, batch, batch_size=32, verbose=0):
                    return np.asarray(self._model.predict(batch, batch_size=batch_size, verbose=0))

            swapped = []
            for attr in ("vad", "gender"):
                dnn = getattr(self._segmenter, attr, None)
                if dnn is not None and hasattr(dnn, "model_fname"):
                    dnn.nn = _TorchNN(get_remote(dnn.model_fname))
                    swapped.append(attr)
            self.nn_device = f"cuda (torch backend; {', '.join(swapped)})"
        except Exception as exc:  # noqa: BLE001 -- fast path is optional
            log.warning("stage5: GPU path unavailable (%s) -- keeping networks on CPU", exc)

    def segment(self, path: Path) -> List[Tuple[str, float, float]]:
        spans = self._segmenter(str(path))
        return [(label, float(start), float(end)) for label, start, end in spans]
