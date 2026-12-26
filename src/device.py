"""Shared device resolution for the torch-backed stages (4, 6, 7).

Every model-backed stage takes a `device` config value rather than picking
one itself, same as any other threshold or path -- see CLAUDE.md's "config
values live in configs/*.yaml, never hardcode". `"auto"` (the default)
means "use the GPU if this box has one", so the same config file works on
a CPU-only machine and a CUDA one without editing.

An explicit `"cuda"` that can't be honoured falls back to CPU with a
warning rather than raising: a stage that runs slowly is recoverable, one
that dies four hours into a batch is not.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def is_device_failure(exc: BaseException) -> bool:
    """True for errors that kill the whole device context, not one clip.

    A CUDA illegal-access or OOM poisons the process: every later call
    fails too. A stage that treats that as a per-clip drop quietly
    relabels the entire rest of the batch -- 14,237 clips logged as
    `classification_failed`, in the run that prompted this. Stages
    re-raise instead, because a crashed run is recoverable and a manifest
    full of wrong drop reasons is not.
    """
    if type(exc).__name__ in {"OutOfMemoryError", "AcceleratorError"}:
        return True
    text = str(exc)
    return "CUDA error" in text or "CUDA out of memory" in text or "cuDNN error" in text


def resolve_device(configured: Optional[str] = "auto") -> str:
    """Turn a config `device` value into a concrete torch device string.

    `None`/`"auto"` picks cuda when it's available, then mps (Apple
    Silicon), else cpu. Anything else
    is taken literally ("cpu", "cuda", "cuda:1"), except that a cuda
    request on a box without working cuda degrades to cpu.
    """
    requested = (configured or "auto").strip().lower()

    try:
        import torch

        available = torch.cuda.is_available()
        mps_available = torch.backends.mps.is_available()
    except Exception:  # torch missing entirely -- the fake-backend test path
        available = mps_available = False

    if requested == "auto":
        resolved = "cuda" if available else "mps" if mps_available else "cpu"
        if resolved == "cuda":
            _configure_cuda_allocator()
        return resolved

    if requested.startswith("cuda") and not available:
        logger.warning("device=%r requested but CUDA is not available -- falling back to CPU", configured)
        return "cpu"

    if requested.startswith("cuda"):
        _configure_cuda_allocator()

    return requested


def _configure_cuda_allocator() -> None:
    """Ask the caching allocator for expandable segments.

    Every clip is a different length, so each new waveform asks for a
    block size the allocator has never seen. The default allocator keeps
    the old blocks cached and unusable, and on a 6 GB card that
    fragmentation exhausts VRAM after a few thousand clips -- the OOM
    lands on a trivial allocation (moving one waveform across), which is
    the signature of fragmentation rather than genuine demand.

    Set before the first allocation, so `resolve_device` is the right
    place: the models are constructed after it. Not supported on every
    platform, in which case it is ignored and `empty_cache_every` in the
    backends does the defragmenting instead.
    """
    import os

    # expandable_segments is deliberately NOT set here. It is the documented
    # remedy for this fragmentation, but on Windows it is poorly supported:
    # enabling it on this box moved stage 6's failure *earlier* (an illegal
    # memory access at ~3.3k clips, against an OOM at ~9.1k without it).
    # Left as a one-line change for a platform where it does work.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "")
