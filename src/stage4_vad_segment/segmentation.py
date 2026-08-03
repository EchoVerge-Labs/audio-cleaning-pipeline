"""Segmentation logic for stage4: pack VAD speech spans into multi-sentence
clips targeting [target_min_s, target_max_s], instead of emitting one clip
per detected utterance.

Pure timestamp math, no audio/model involved -- the model lives behind
VadBackend in vad_backend.py, kept separate so this stays fully
unit-testable with synthetic span lists. This module deliberately doesn't
touch the audio samples at all: it trusts the (start_s, end_s) speech spans
handed to it (produced by Silero with `min_silence_duration_ms` set to
`soft_pause_ms`, so every gap between spans is already a real,
duration-scored pause candidate -- not a re-derived energy heuristic).

Tuning note: target_max_s=20 is a starting point, not a law. If spot-checks
(stage 10) show clips running consistently short (the search window keeps
missing a good pause before 20s) or consistently mid-sentence-feeling long,
adjust target_max_s and search_window_s together -- keep search_window_s
roughly a quarter of target_max_s so the "best pause" search has a
meaningful range to choose from without drifting far from the target.
hard_pause_ms is the more corpus-sensitive knob: lower it for
fast-turn-taking interview/conversation sources (more, shorter clips at
speaker changes), raise it for monologue/lecture sources (fewer forced
breaks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

Span = Tuple[float, float]


@dataclass
class Clip:
    start_s: float
    end_s: float
    cut_reason: str = "end_of_region"
    short_flag: bool = False

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class _Group:
    start_idx: int
    end_idx: int
    cut_reason: str
    short_flag: bool = False


def _pack_groups(
    spans: List[Span],
    target_max_s: float,
    hard_pause_ms: float,
    soft_pause_ms: float,
    search_window_s: float,
) -> List[_Group]:
    """Greedily accumulate consecutive spans into groups, closing a group on
    a hard pause, on reaching target_max_s (cutting at the best-scoring
    pause in the trailing search window), or at end of the span list."""
    hard_pause_s = hard_pause_ms / 1000.0
    soft_pause_s = soft_pause_ms / 1000.0
    n = len(spans)
    groups: List[_Group] = []
    i = 0
    while i < n:
        buffer_start = spans[i][0]
        j = i
        cut_reason = "end_of_region"
        while True:
            next_idx = j + 1
            if next_idx >= n:
                cut_reason = "end_of_region"
                break

            gap = spans[next_idx][0] - spans[j][1]
            if gap >= hard_pause_s:
                cut_reason = "hard_pause"
                break

            prospective_end = spans[next_idx][1]
            if prospective_end - buffer_start <= target_max_s:
                j = next_idx
                continue

            # Including the next span would overshoot target_max_s: find the
            # best pause (longest, ties broken by closeness to target_max_s)
            # among candidates in the trailing search window and cut there.
            cut_reason = "max_duration"
            window_hi = buffer_start + target_max_s
            window_lo = window_hi - search_window_s
            best_k: Optional[int] = None
            best_score: Optional[Tuple[float, float]] = None
            for k in range(i + 1, next_idx + 1):
                gap_start = spans[k - 1][1]
                gap_end = spans[k][0]
                gap_dur = gap_end - gap_start
                if gap_dur < soft_pause_s:
                    continue
                mid = (gap_start + gap_end) / 2.0
                if not (window_lo <= mid <= window_hi):
                    continue
                score = (gap_dur, -abs(mid - window_hi))
                if best_score is None or score > best_score:
                    best_score = score
                    best_k = k
            if best_k is not None:
                j = best_k - 1
            # No candidate in the window: fall back to closing at the
            # current j (the last span that still fits under target_max_s)
            # rather than forcing a cut with no real pause backing it.
            break

        groups.append(_Group(i, j, cut_reason))
        i = j + 1

    return groups


def _merge_short_groups(
    groups: List[_Group], spans: List[Span], min_clip_s: float
) -> Tuple[List[_Group], List[Span]]:
    """Fold any group under min_clip_s forward into the following group
    (re-tagged "merged_short"); a trailing short group with no following
    group to merge into is dropped instead."""
    merged: List[_Group] = []
    dropped: List[Span] = []
    pending: Optional[_Group] = None
    n = len(groups)

    for idx, g in enumerate(groups):
        if pending is not None:
            g = _Group(pending.start_idx, g.end_idx, "merged_short")
            pending = None

        duration = spans[g.end_idx][1] - spans[g.start_idx][0]
        if duration < min_clip_s:
            if idx == n - 1:
                dropped.append((spans[g.start_idx][0], spans[g.end_idx][1]))
            else:
                pending = g
            continue

        merged.append(g)

    return merged, dropped


def _apply_padding(
    groups: List[_Group],
    spans: List[Span],
    audio_duration_s: float,
    pad_ms: float,
    max_edge_silence_ms: float,
) -> List[Clip]:
    """Pad each clip edge out into the surrounding silence by pad_ms
    (capped at max_edge_silence_ms), splitting the gap to a neighboring
    clip at its midpoint so padding never overlaps into the neighbor."""
    pad_s = pad_ms / 1000.0
    cap_s = max_edge_silence_ms / 1000.0
    n = len(groups)
    clips: List[Clip] = []

    for idx, g in enumerate(groups):
        raw_start = spans[g.start_idx][0]
        raw_end = spans[g.end_idx][1]

        if idx == 0:
            lead_room = raw_start
        else:
            prev_end = spans[groups[idx - 1].end_idx][1]
            lead_room = (raw_start - prev_end) / 2.0
        lead_pad = min(pad_s, cap_s, max(lead_room, 0.0))

        if idx == n - 1:
            trail_room = audio_duration_s - raw_end
        else:
            next_start = spans[groups[idx + 1].start_idx][0]
            trail_room = (next_start - raw_end) / 2.0
        trail_pad = min(pad_s, cap_s, max(trail_room, 0.0))

        clips.append(
            Clip(
                start_s=raw_start - lead_pad,
                end_s=raw_end + trail_pad,
                cut_reason=g.cut_reason,
                short_flag=g.short_flag,
            )
        )

    return clips


def pack_segments(
    spans: List[Span],
    audio_duration_s: float,
    target_min_s: float,
    target_max_s: float,
    hard_pause_ms: float,
    soft_pause_ms: float,
    search_window_s: float,
    min_clip_s: float,
    pad_ms: float,
    max_edge_silence_ms: float,
) -> Tuple[List[Clip], List[Span]]:
    """Turn raw VAD speech spans into multi-sentence clips targeting
    [target_min_s, target_max_s].

    Spans are greedily accumulated (short pauses between them included in
    the buffer) until a hard pause (>= hard_pause_ms) forces a close, the
    buffer would overshoot target_max_s (closed at the best pause in the
    trailing search_window_s), or the spans run out. A close under
    target_min_s is still honored (never force-merge across a hard pause
    just to hit the minimum) but flagged via Clip.short_flag. Groups left
    under min_clip_s after that are merged forward into the next clip
    (cut_reason="merged_short") or dropped if there's no next clip.

    Returns (clips, dropped_short_spans) -- dropped_short_spans is for the
    caller's dropped-log, mirroring the pre-merge (start_s, end_s) range of
    what got discarded.
    """
    if not spans:
        return [], []

    sorted_spans = sorted(spans)
    groups = _pack_groups(sorted_spans, target_max_s, hard_pause_ms, soft_pause_ms, search_window_s)
    groups, dropped = _merge_short_groups(groups, sorted_spans, min_clip_s)

    for g in groups:
        duration = sorted_spans[g.end_idx][1] - sorted_spans[g.start_idx][0]
        g.short_flag = duration < target_min_s

    clips = _apply_padding(groups, sorted_spans, audio_duration_s, pad_ms, max_edge_silence_ms)
    return clips, dropped
