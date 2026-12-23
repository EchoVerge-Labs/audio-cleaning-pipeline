"""Parsing for stage1 filenames.

Scraped filenames follow `{upload_date}_{title}_{channel}.{ext}`, where
title and channel use hyphens in place of spaces and the segments are
joined with underscores, e.g.:

    2021-04-30_How-to-improve-your-small-business-banking-relationship-Suje_Business-Advisor.mp3

There is no YouTube video ID in the name, so stage1 derives a stable
`source_video_id` by hashing the normalized channel+title -- this is what
lets two separately-downloaded copies of the same video collide as
duplicates even though nothing in the filename identifies the video
directly.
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


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace -- for dedup-key comparison.

    Keeps letters, combining marks and digits of *any* script. The old
    `[^a-z0-9\\s]` filter deleted every Sinhala/Tamil character, so two
    different titles that differed only in Sinhala/Tamil text normalized to
    the same string and hashed to the same `source_video_id` -- distinct
    videos then overwrote each other's downloaded audio. Combining marks
    (category M*) are kept explicitly because Sinhala/Tamil vowel signs are
    marks, which `str.isalnum()` would drop. For pure-ASCII text the result
    is unchanged, so existing ids stay stable.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(ch for ch in text if ch.isspace() or unicodedata.category(ch)[0] in "LMN")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def compute_source_video_id(channel: str, title: str) -> str:
    """Stable id for a video derived from its normalized channel+title.

    Two files whose filenames parse to the same normalized channel+title
    get the same id -- how stage1 recognizes reuploads with no real
    YouTube video ID available.
    """
    key = f"{normalize(channel)}|{normalize(title)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
