"""Pure fingerprint-comparison logic for stage8: no audio, FFT, or model
involved, so this stays fully unit-testable with synthetic int fingerprints.
The signal-processing side lives in fingerprint.py.
"""

from __future__ import annotations

from typing import List, Optional


def hamming_similarity(
    fp_a: List[int], fp_b: List[int], num_bits: int, max_length_diff_ratio: float = 0.1
) -> Optional[float]:
    """Compare two fingerprints (lists of `num_bits`-bit ints, one per
    analysis frame) and return their similarity as a fraction of matching
    bits in [0.0, 1.0], or None if their lengths differ by more than
    `max_length_diff_ratio` of the longer one -- clips of very different
    duration can't be the same reused segment, so there's no point
    comparing bits at all.

    Comparison is over the overlapping prefix (min(len(fp_a), len(fp_b))
    frames), since a reused intro/jingle produces near-identical *leading*
    frames even if what follows differs.
    """
    if not fp_a or not fp_b:
        return None

    len_a, len_b = len(fp_a), len(fp_b)
    longer = max(len_a, len_b)
    if longer and abs(len_a - len_b) / longer > max_length_diff_ratio:
        return None

    n = min(len_a, len_b)
    total_bits = n * num_bits
    if total_bits == 0:
        return None

    differing_bits = sum(bin(fp_a[i] ^ fp_b[i]).count("1") for i in range(n))
    return 1.0 - (differing_bits / total_bits)
