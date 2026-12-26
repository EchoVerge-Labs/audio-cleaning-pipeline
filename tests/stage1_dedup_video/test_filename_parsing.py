"""Tests for stage1's filename parsing and dedup-key hashing."""

from __future__ import annotations

import pytest

from src.stage1_dedup_video.filename_parsing import (
    FilenameParseError,
    compute_source_video_id,
    normalize,
    parse_filename,
)


class TestParseFilename:
    def test_parses_date_title_channel(self):
        parsed = parse_filename(
            "2021-04-30_How-to-improve-your-small-business-banking-relationship-Suje_Business-Advisor.mp3"
        )
        assert parsed.upload_date == "2021-04-30"
        assert parsed.title == "How to improve your small business banking relationship Suje"
        assert parsed.channel == "Business Advisor"

    def test_missing_date_still_parses(self):
        parsed = parse_filename("How-to-improve-your-business_Business-Advisor.mp3")
        assert parsed.upload_date is None
        assert parsed.title == "How to improve your business"
        assert parsed.channel == "Business Advisor"

    def test_single_segment_raises(self):
        with pytest.raises(FilenameParseError):
            parse_filename("JustATitle.mp3")

    def test_date_only_raises(self):
        with pytest.raises(FilenameParseError):
            parse_filename("2021-04-30.mp3")

    def test_multiword_title_with_underscore_joins_correctly(self):
        # Only the *last* underscore-delimited segment is treated as the channel.
        parsed = parse_filename("2020-01-01_Part-One_Part-Two_My-Channel.wav")
        assert parsed.title == "Part One_Part Two"
        assert parsed.channel == "My Channel"


class TestNormalizeAndId:
    def test_normalize_strips_punctuation_and_case(self):
        assert normalize("Business Advisor!") == "business advisor"
        assert normalize("  Multiple   Spaces ") == "multiple spaces"

    def test_same_channel_and_title_produce_same_id(self):
        id_a = compute_source_video_id("Business Advisor", "How to improve your business")
        id_b = compute_source_video_id("business-advisor".replace("-", " "), "How To Improve Your Business!")
        assert id_a == id_b

    def test_different_title_produces_different_id(self):
        id_a = compute_source_video_id("Business Advisor", "How to improve your business")
        id_b = compute_source_video_id("Business Advisor", "How to grow your business")
        assert id_a != id_b

    def test_id_is_deterministic_and_fixed_length(self):
        id_a = compute_source_video_id("Channel", "Title")
        id_b = compute_source_video_id("Channel", "Title")
        assert id_a == id_b
        assert len(id_a) == 16


class TestNormalizeUnicode:
    def test_ascii_behaviour_is_unchanged(self):
        assert normalize("Grade 13 | 1st term | e-thaksalawa") == "grade 13 1st term ethaksalawa"

    def test_tamil_titles_stay_distinct(self):
        a = "Grade 13 | 1st term | இலக்கணம் புணரியல் | e-thaksalawa"
        b = "Grade 13 | 1st term | சங்கச் செய்யுள் அகநானூறு | e-thaksalawa"
        assert normalize(a) != normalize(b)
        assert compute_source_video_id("e-thaksalawa", a) != compute_source_video_id("e-thaksalawa", b)

    def test_sinhala_vowel_signs_are_kept(self):
        assert normalize("සිංහල!") == "සිංහල"


def test_normalize_keeps_sinhala_and_tamil_letters():
    from src.stage1_dedup_video.filename_parsing import normalize

    # Used to strip everything outside [a-z0-9], turning these into "".
    assert normalize("හදිසි නීතිය!") == "හදිසි නීතිය"
    assert normalize("கல்வி  செய்திகள் 😀") == "கல்வி செய்திகள்"
    assert normalize("How-To Improve!!") == "howto improve"


def test_different_non_latin_titles_get_different_dedup_keys():
    from src.stage1_dedup_video.filename_parsing import compute_source_video_id

    assert compute_source_video_id("SUDAA STUDIO", "හදිසි නීතිය") != compute_source_video_id(
        "SUDAA STUDIO", "දයාසිරිගේ රිලා"
    )
