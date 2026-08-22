"""Spectral fingerprinting for stage8: a compact, per-frame bit signature
computed from relative band-energy comparisons (the same core idea
Chromaprint/Shazam-style fingerprints use), so exact/near-duplicate clips
-- reused intros, jingles -- produce near-identical fingerprints even
across a small gain difference, while unrelated speech does not.

Pure numpy, no external binary or model needed -- unlike stage1's
video-level dedup (which has no audio signal to work from at all, just
filenames), this is audio-content-based and catches reused *segments*
stage1 can't (e.g. the same jingle reused across many different videos on
one channel).

Gain-invariance holds exactly in theory (scaling every sample by a
constant scales every band's energy by that same constant, so relative
comparisons are unaffected) but degrades for near-silent bands once real
16-bit PCM audio is involved: quantization noise is a roughly *fixed*
absolute floor, so it perturbs relative comparisons more on a quieter
copy of the same clip than a louder one. This mainly bites content with
most of its energy concentrated in one or two bands (e.g. a pure sine
tone, where every other band is quantization noise); real speech/music
jingles spread energy across enough bands that this hasn't shown up in
testing against broadband synthetic audio.
"""

from __future__ import annotations

from typing import List

import numpy as np


def compute_fingerprint(
    audio: np.ndarray,
    frame_size: int = 2048,
    hop_size: int = 1024,
    num_bands: int = 33,
) -> List[int]:
    """Return one signature per analysis frame: bit `b` is 1 if band `b`'s
    magnitude energy exceeds band `b+1`'s, for `num_bands` log-spaced
    frequency bands (giving `num_bands - 1` bits per frame). Relative (not
    absolute) band comparisons keep the fingerprint stable across small
    loudness/gain differences between two copies of the same reused clip.

    Returns an empty list if `audio` is shorter than one frame.
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    n = len(audio)
    if n < frame_size:
        return []

    window = np.hanning(frame_size)
    n_fft_bins = frame_size // 2 + 1
    band_edges = np.unique(np.geomspace(1, n_fft_bins - 1, num=num_bands + 1).astype(int))
    if len(band_edges) < num_bands + 1:
        # geomspace can collapse to duplicate ints when frame_size/num_bands
        # is small (mostly a test-fixture concern) -- fall back to
        # evenly-spaced edges rather than silently under-filling bands.
        band_edges = np.linspace(1, n_fft_bins - 1, num=num_bands + 1).astype(int)

    fingerprint: List[int] = []
    for start in range(0, n - frame_size + 1, hop_size):
        frame = audio[start : start + frame_size] * window
        spectrum = np.abs(np.fft.rfft(frame))
        band_energy = [spectrum[band_edges[i] : band_edges[i + 1]].sum() for i in range(num_bands)]

        code = 0
        for b in range(num_bands - 1):
            code = (code << 1) | int(band_energy[b] > band_energy[b + 1])
        fingerprint.append(code)

    return fingerprint
