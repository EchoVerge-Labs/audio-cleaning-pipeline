"""Tests for hamming_similarity's pure bit-comparison logic -- no audio or
FFT involved."""

from __future__ import annotations

from src.stage8_dedup_segment.similarity import hamming_similarity


class TestHammingSimilarity:
    def test_identical_fingerprints_are_fully_similar(self):
        fp = [0b1010, 0b0110, 0b1111]
        assert hamming_similarity(fp, list(fp), num_bits=4) == 1.0

    def test_completely_inverted_fingerprints_are_fully_dissimilar(self):
        fp_a = [0b0000]
        fp_b = [0b1111]
        assert hamming_similarity(fp_a, fp_b, num_bits=4) == 0.0

    def test_partial_bit_match(self):
        # 0b1010 ^ 0b1000 = 0b0010 -- 1 differing bit out of 4.
        assert hamming_similarity([0b1010], [0b1000], num_bits=4) == 0.75

    def test_compares_over_overlapping_prefix_only(self):
        fp_a = [0b1111, 0b1111, 0b1111]
        fp_b = [0b1111, 0b1111]
        assert hamming_similarity(fp_a, fp_b, num_bits=4, max_length_diff_ratio=0.5) == 1.0

    def test_length_diff_beyond_ratio_returns_none(self):
        fp_a = list(range(10))
        fp_b = list(range(4))  # diff/longer = 6/10 = 0.6
        assert hamming_similarity(fp_a, fp_b, num_bits=4, max_length_diff_ratio=0.1) is None

    def test_length_diff_within_ratio_is_compared(self):
        fp_a = [0b1111] * 10
        fp_b = [0b1111] * 9  # diff/longer = 1/10 = 0.1, not > 0.1
        assert hamming_similarity(fp_a, fp_b, num_bits=4, max_length_diff_ratio=0.1) == 1.0

    def test_empty_fingerprint_returns_none(self):
        assert hamming_similarity([], [0b1111], num_bits=4) is None
        assert hamming_similarity([0b1111], [], num_bits=4) is None
