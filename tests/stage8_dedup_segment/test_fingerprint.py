"""Tests for compute_fingerprint's spectral-signature logic, exercised
against synthetic sine waves (no real speech audio needed)."""

from __future__ import annotations

import numpy as np

from src.stage8_dedup_segment.fingerprint import compute_fingerprint

FRAME_SIZE = 512
HOP_SIZE = 256
NUM_BANDS = 9  # -> 8 bits per frame
SAMPLE_RATE = 16000


def _sine(freq_hz: float, duration_s: float = 1.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    return np.sin(2 * np.pi * freq_hz * t)


class TestComputeFingerprint:
    def test_short_audio_returns_empty(self):
        audio = np.zeros(FRAME_SIZE - 1)
        assert compute_fingerprint(audio, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS) == []

    def test_identical_audio_produces_identical_fingerprint(self):
        audio = _sine(440)
        fp_a = compute_fingerprint(audio, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        fp_b = compute_fingerprint(audio.copy(), frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        assert fp_a == fp_b
        assert len(fp_a) > 0

    def test_gain_scaling_does_not_change_fingerprint(self):
        # Relative band-energy comparisons are invariant to uniform
        # positive scaling -- this is what makes the fingerprint robust to
        # small loudness/gain differences between two copies of a reused clip.
        audio = _sine(440)
        fp_full = compute_fingerprint(audio, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        fp_quiet = compute_fingerprint(audio * 0.3, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        assert fp_full == fp_quiet

    def test_different_frequencies_produce_different_fingerprints(self):
        fp_low = compute_fingerprint(_sine(220), frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        fp_high = compute_fingerprint(_sine(4000), frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        assert fp_low != fp_high

    def test_stereo_input_is_averaged_to_mono(self):
        mono = _sine(440)
        stereo = np.stack([mono, mono], axis=-1)
        fp_mono = compute_fingerprint(mono, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        fp_stereo = compute_fingerprint(stereo, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        assert fp_mono == fp_stereo

    def test_frame_count_matches_hop_size(self):
        audio = np.zeros(FRAME_SIZE + 3 * HOP_SIZE)
        fp = compute_fingerprint(audio, frame_size=FRAME_SIZE, hop_size=HOP_SIZE, num_bands=NUM_BANDS)
        assert len(fp) == 4  # frames at offsets 0, HOP, 2*HOP, 3*HOP
