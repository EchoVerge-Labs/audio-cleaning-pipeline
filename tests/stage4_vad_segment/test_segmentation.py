"""Tests for stage4's segmentation logic, using synthetic (start_s, end_s)
span lists -- no audio, no VAD model -- so packing/cut decisions are fully
deterministic."""

from __future__ import annotations

from src.stage4_vad_segment.segmentation import Clip, pack_segments

TARGET_MIN_S = 10.0
TARGET_MAX_S = 20.0
HARD_PAUSE_MS = 2000
SOFT_PAUSE_MS = 300
SEARCH_WINDOW_S = 5.0
MIN_CLIP_S = 1.0
PAD_MS = 125
MAX_EDGE_SILENCE_MS = 500


def _pack(spans, audio_duration_s, **overrides):
    kwargs = dict(
        target_min_s=TARGET_MIN_S,
        target_max_s=TARGET_MAX_S,
        hard_pause_ms=HARD_PAUSE_MS,
        soft_pause_ms=SOFT_PAUSE_MS,
        search_window_s=SEARCH_WINDOW_S,
        min_clip_s=MIN_CLIP_S,
        pad_ms=PAD_MS,
        max_edge_silence_ms=MAX_EDGE_SILENCE_MS,
    )
    kwargs.update(overrides)
    return pack_segments(spans, audio_duration_s, **kwargs)


class TestPackSegments:
    def test_empty_spans_produce_nothing(self):
        clips, dropped = _pack([], 5.0)
        assert clips == []
        assert dropped == []

    def test_short_pauses_are_absorbed_into_one_clip(self):
        # Three sentences with small gaps between them (0.5s, 0.4s), well
        # under target_max_s -- these should pack into a single clip rather
        # than one clip per sentence.
        spans = [(0.0, 3.0), (3.5, 6.0), (6.4, 9.0)]
        clips, dropped = _pack(spans, audio_duration_s=10.0)

        assert dropped == []
        assert len(clips) == 1
        clip = clips[0]
        assert clip.cut_reason == "end_of_region"
        # 9s buffer, still under target_min_s -- flagged, not force-merged.
        assert clip.short_flag is True
        assert clip.start_s == 0.0
        assert clip.end_s == 9.125  # padded by pad_ms into trailing silence

    def test_hard_pause_forces_close_even_under_target_min(self):
        spans = [(0.0, 3.0), (5.5, 8.5)]  # 2.5s gap >= hard_pause_ms
        clips, dropped = _pack(spans, audio_duration_s=9.0)

        assert dropped == []
        assert len(clips) == 2
        assert clips[0] == Clip(0.0, 3.125, "hard_pause", True)
        assert clips[1] == Clip(5.375, 8.625, "end_of_region", True)
        # No overlap across the hard-pause boundary.
        assert clips[0].end_s < clips[1].start_s

    def test_max_duration_cut_picks_longest_pause_in_window_not_closest(self):
        # A=(0,10), then three short sentences with pauses of increasing
        # then non-monotonic duration landing around the 15-20s window,
        # then a long span E that would push the buffer to 25s if merged.
        spans = [
            (0.0, 10.0),  # A
            (10.4, 14.9),  # B, gap A->B = 0.4s (outside the [15,20] window)
            (15.2, 16.5),  # C, gap B->C = 0.3s @ ~15.05s (in window, weak)
            (17.4, 19.0),  # D, gap C->D = 0.9s @ ~16.95s (in window, strongest)
            (19.5, 25.0),  # E, gap D->E = 0.5s @ ~19.25s (in window, weaker)
        ]
        clips, dropped = _pack(spans, audio_duration_s=26.0)

        assert dropped == []
        assert len(clips) == 2

        first, second = clips
        assert first.cut_reason == "max_duration"
        # Cut landed at the 0.9s C->D pause, not the pause closest to 20s.
        assert first.end_s == 16.5 + 0.125
        assert first.short_flag is False  # 16.5s buffer, over target_min_s

        assert second.cut_reason == "end_of_region"
        assert second.start_s == 17.4 - 0.125
        assert second.end_s == 25.0 + 0.125
        assert second.short_flag is True  # 7.6s buffer, under target_min_s

    def test_unsplittable_long_span_is_emitted_whole(self):
        # A single VAD span with no internal pause can't be cut without
        # landing mid-word -- it's emitted as-is even though it overshoots
        # target_max_s, rather than forcing a bad cut.
        spans = [(0.0, 30.0)]
        clips, dropped = _pack(spans, audio_duration_s=30.0)

        assert dropped == []
        assert len(clips) == 1
        assert clips[0].cut_reason == "end_of_region"
        assert clips[0].duration_s == 30.0
        assert clips[0].duration_s > TARGET_MAX_S

    def test_short_group_merges_forward_into_next_clip(self):
        spans = [(0.0, 0.5), (3.0, 13.0), (13.5, 15.0)]
        clips, dropped = _pack(spans, audio_duration_s=16.0)

        assert dropped == []
        assert len(clips) == 1
        clip = clips[0]
        assert clip.cut_reason == "merged_short"
        assert clip.start_s == 0.0
        assert clip.end_s == 15.125
        assert clip.short_flag is False  # 15s merged buffer, over target_min_s

    def test_trailing_short_group_with_nothing_to_merge_into_is_dropped(self):
        spans = [(0.0, 10.0), (12.5, 13.0)]  # 2.5s hard pause, then a 0.5s tail
        clips, dropped = _pack(spans, audio_duration_s=14.0)

        assert dropped == [(12.5, 13.0)]
        assert len(clips) == 1
        assert clips[0] == Clip(0.0, 10.125, "hard_pause", False)

    def test_padding_is_capped_by_max_edge_silence_ms(self):
        spans = [(5.0, 10.0)]
        clips, dropped = _pack(
            spans,
            audio_duration_s=20.0,
            target_max_s=100.0,
            target_min_s=1.0,
            pad_ms=1000,
            max_edge_silence_ms=200,
        )

        assert dropped == []
        clip = clips[0]
        # Plenty of silence on both sides, but the cap wins over pad_ms.
        assert clip.start_s == 5.0 - 0.2
        assert clip.end_s == 10.0 + 0.2

    def test_padding_splits_the_gap_at_its_midpoint_without_overlap(self):
        spans = [(0.0, 5.0), (7.0, 10.0)]  # 2.0s gap == hard_pause_ms
        clips, dropped = _pack(
            spans,
            audio_duration_s=12.0,
            target_max_s=100.0,
            target_min_s=1.0,
            pad_ms=1500,
            max_edge_silence_ms=5000,
        )

        assert dropped == []
        assert len(clips) == 2
        # pad_ms (1.5s) exceeds half the 2.0s gap, so each side is capped
        # at the midpoint -- clips meet exactly there, no overlap, no gap.
        assert clips[0].end_s == 6.0
        assert clips[1].start_s == 6.0
