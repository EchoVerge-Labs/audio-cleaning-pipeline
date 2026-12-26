"""Parsing for stage1 filenames.

Scraped filenames follow `{upload_date}_{title}_{channel}.{ext}`, where
title and channel use hyphens in place of spaces and the segments are
joined with underscores, e.g.:

    2021-04-30_How-to-improve-your-small-business-banking-relationship-Suje_Business-Advisor.mp3

There is no YouTube video ID in the name, so stage1 derives a stable
dedup key by hashing the normalized channel+title -- this is what lets two
separately-downloaded copies of the same video collide as duplicates even
though nothing in the filename identifies the video directly.

That key is *only* a dedup key. It is not a file identity: two different
videos can legitimately share a channel and title (a weekly show called
"Press Briefing"), so the pipeline's `source_video_id` is the Drive file
id instead -- see stage 0 and stage 1.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_WHITESPACE_RE = re.compile(r"\s+")


class FilenameParseError(Exception):
    """Raised when a filename doesn't contain at least a title and a channel segment."""


@dataclass
class ParsedName:
    title: str
    channel: str
    upload_date: Optional[str]


def parse_filename(filename: str) -> ParsedName:
    """Split `{date}_{title}_{channel}.ext` into its components.

    The date prefix is optional (dropped only if the leading `_`-delimited
    segment matches YYYY-MM-DD); title and channel are required. Hyphens
    within a segment are treated as space stand-ins.
    """
    stem = Path(filename).stem
    parts = [p for p in stem.split("_") if p != ""]

    upload_date = None
    if parts and _DATE_RE.match(parts[0]):
        upload_date = parts[0]
        parts = parts[1:]

    if len(parts) < 2:
        raise FilenameParseError(f"can't find both a title and a channel in {filename!r}")

    channel_raw = parts[-1]
    title_raw = "_".join(parts[:-1])
    title = title_raw.replace("-", " ").strip()
    channel = channel_raw.replace("-", " ").strip()

    if not title or not channel:
        raise FilenameParseError(f"empty title or channel after parsing {filename!r}")

    return ParsedName(title=title, channel=channel, upload_date=upload_date)


def _keep_char(ch: str) -> bool:
    # Letters, combining marks and digits of *any* script. Sinhala and
    # Tamil vowel signs are combining marks (Mn/Mc), so keeping only
    # letters would still mangle them. Zero-width joiners (Cf) and
    # punctuation/emoji go. For ASCII input this keeps exactly [a-z0-9].
    return ch.isspace() or unicodedata.category(ch)[0] in ("L", "M", "N")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace -- for dedup-key comparison.

    Unicode-aware: a Sinhala or Tamil title keeps its own letters. This
    used to strip everything outside [a-z0-9], which turned every
    non-Latin title into "" and made unrelated videos from one channel
    hash to the same key.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(ch for ch in text if _keep_char(ch))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def compute_source_video_id(channel: str, title: str) -> str:
    """Reupload-dedup key for a video, derived from its normalized channel+title.

    Two files whose filenames parse to the same normalized channel+title
    get the same key -- how stage1 recognizes reuploads with no real
    YouTube video ID available. Despite the (historical) name this is not
    the manifest's `source_video_id` any more: that is the Drive file id,
    because this key can collide for genuinely different videos.
    """
    key = f"{normalize(channel)}|{normalize(title)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
