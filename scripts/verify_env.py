"""Check that every pipeline stage's dependencies actually import.

    poetry run python scripts/verify_env.py

Faster and more honest than `pip check`, which reports *declared* metadata
rather than what works: on Windows it permanently complains that
inaSpeechSegmenter wants `tensorflow[and-cuda]` (a Linux-only CUDA stack
the package never imports), while staying quiet about a library that's
installed but broken. This imports what each stage really imports.

Exits non-zero if any stage is unusable, so it works in a shell chain.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.compat import evict_unloadable_module_proxies  # noqa: E402

# (label, modules, the extra that provides them) in pipeline order.
STAGES = [
    ("0/1/10  sheet intake, dedup, publish", ["googleapiclient.discovery", "google_auth_oauthlib.flow"], "gdrive"),
    ("2       sanity + corruption check", ["soundfile", "numpy"], "(core)"),
    ("3       format + loudness", ["pyloudnorm"], "(core)"),
    ("4       VAD + segmentation", ["torch", "torchaudio", "silero_vad"], "torch"),
    ("5       speech vs music/noise", ["inaSpeechSegmenter", "tensorflow"], "inaseg"),
    ("6       language tagging", ["speechbrain.inference.classifiers"], "langid"),
    ("7       speaker diarization", ["pyannote.audio"], "diarize"),
    ("9       quality tag", ["speechmos", "onnxruntime"], "quality"),
    ("app     Streamlit frontend", ["streamlit"], "app"),
    ("orch    Dagster assets", ["dagster"], "dagster"),
]


def main() -> int:
    broken = []

    for label, modules, extra in STAGES:
        missing = []
        for module in modules:
            try:
                importlib.import_module(module)
            except Exception as exc:
                missing.append(f"{module} [{type(exc).__name__}]")
            # SpeechBrain parks proxies that make any later sys.modules
            # walk explode -- including pyannote's import, checked next.
            # Same cleanup the stages themselves do; see src/compat.py.
            evict_unloadable_module_proxies()

        if missing:
            broken.append((label, extra, missing))
            print(f"BROKEN   {label}\n           missing: {', '.join(missing)}   (extra: {extra})")
        else:
            print(f"ok       {label}")

    if not broken:
        print("\nAll stages importable.")
        return 0

    print(f"\n{len(broken)} stage(s) unusable. Install the extras they name:")
    print("    poetry install " + " ".join(f"-E {e}" for _, e, _ in broken if e not in ("(core)", "dagster")))
    print("See the Troubleshooting section of README.md if an install fails on Windows.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
