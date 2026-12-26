"""Stage 10: building one `Pre-Processed-<Language>` row per clip.

A `YouTube-<Language>` row describes one scraped video; cleaning it
produces anything from one clip to several hundred, and the corpus needs
a row per *clip*, not per video. The `Pre-Processed-Sinhala` /
`Pre-Processed-Tamil` tabs hold those rows, and they deliberately mirror
the `YouTube-*` schema (minus `channel_name`, `consent`, and the
`preprocess_*` bookkeeping, with `raw_duration_minutes` collapsed to
`duration_minutes`) so the two can be read the same way.

Every value therefore comes from one of two places, and which one is a
per-column decision made in config, not in code:

- **inherited** -- copied verbatim off the video's `YouTube-*` row.
  Human judgement calls the pipeline can't measure (`speaking_style`,
  `speaker_gender`, `acoustic_condition`, `accent_or_region`, ...) are
  descriptions of the *source*, and stay true of every clip cut from it.
- **fallback** -- a column the sheet owns, filled by the pipeline only
  when the source row left it blank. `source_id` is the case that matters:
  it's empty on roughly 80% of the source rows, so inheriting alone leaves
  most clip rows with no way back to their video. The pipeline's
  `source_video_id` is a working join key, and a row that does carry a
  real `source_id` keeps it.
- **derived** -- measured for this specific clip by the run that produced
  it. `duration_minutes`, `size`, and `name_in_drive` are per-clip by
  definition; `source_url` is the clip's own Drive link (the video's link
  is on the `YouTube-*` row and would be the wrong thing to repeat here);
  and four columns are rendered from what stages 5-9 measured:

  | Column | Measured by | From |
  | --- | --- | --- |
  | `code_switching` | stage 6 | `matrix_language` + `embedded_languages` |
  | `speaker_gender` | stage 5 | seconds of `male`/`female` speech |
  | `speaker_count` | stage 7 | distinct diarized speakers |
  | `acoustic_condition` | stages 5 + 9 | `music_ratio`, `dnsmos_bak` |

The four appear in *both* lists, and the ordering matters: inherited
first, so a clip the pipeline couldn't measure keeps the source row's
answer, then overridden when it could, because a per-clip measurement
beats a per-video description. Overriding is a tag, not a filter --
consistent with stages 6, 7 and 9, nothing is ever dropped over one.

The measurement/label split is deliberate. The stages record numbers
(seconds, ratios, MOS); the sheet's wording ("both", "studio_clean") is
applied only here. So re-tuning where "studio_clean" ends and
"low_background_noise" begins is a config edit and a stage 10 rerun --
never a re-run of DNSMOS over the whole corpus.

Everything here is a pure function over dicts, so the column mapping can
be tested without a spreadsheet.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.integrations.drive_store import DriveItem, file_url
from src.integrations.sheets_client import SheetRow, SheetTable

logger = logging.getLogger(__name__)

# Logical field -> the header it lives under in a Pre-Processed-* tab.
# Overridable in configs/stage10.yaml; matching is case- and
# punctuation-insensitive either way, so `Name In Drive` still resolves.
DEFAULT_CLIP_COLUMNS: Dict[str, str] = {
    "source_id": "source_id",
    "source_url": "source_url",
    "language": "language",
    "title": "title",
    "genre": "genre",
    "speaking_style": "speaking_style",
    "speaker_count": "speaker_count",
    "speaker_gender": "speaker_gender",
    "acoustic_condition": "acoustic_condition",
    "language_formality": "language_formality",
    "accent_or_region": "accent_or_region",
    "code_switching": "code_switching",
    "duration_minutes": "duration_minutes",
    "uploaded_date": "uploaded_date",
    "name_in_drive": "name_in_drive",
    "size": "size",
    "stored_date": "stored_date",
}

# Copied straight off the video's YouTube-* row. `source_id` included on
# purpose: every clip cut from one video keeps that video's id, which is
# what makes "show me this row's clips" a lookup rather than a guess --
# the rows are told apart by `name_in_drive`, not by `source_id`.
DEFAULT_CLIP_INHERITED: List[str] = [
    "source_id",
    "language",
    "title",
    "genre",
    "speaking_style",
    "speaker_count",
    "speaker_gender",
    "acoustic_condition",
    "language_formality",
    "accent_or_region",
    "code_switching",
    "uploaded_date",
]

# Filled in *only when the inherited cell is blank* -- a third category
# between inherited and derived, for a column the sheet owns but often
# hasn't got round to. `source_id` is blank on ~80% of the source rows, so
# inheriting alone would leave most clip rows with no join key back to the
# video; the pipeline's own `source_video_id` (the raw file's Drive id,
# and the stem of every clip filename) is a working one. A row that *does*
# carry a source_id keeps it -- the sheet's value always wins.
DEFAULT_CLIP_FALLBACK: List[str] = ["source_id"]

# Measured for this clip by the run that produced it, overriding anything
# inherited under the same name.
DEFAULT_CLIP_DERIVED: List[str] = [
    "source_url",
    "name_in_drive",
    "duration_minutes",
    "size",
    "stored_date",
    "code_switching",
    "speaker_gender",
    "speaker_count",
    "acoustic_condition",
]

# VoxLingua107 returns ISO codes; the sheet's `code_switching` column is
# written in full lowercase language names (`sinhala-english`). An
# unmapped code falls through as itself rather than being dropped -- a
# readable `si-fr` beats silently losing the fact that something else was
# in there.
DEFAULT_LANGUAGE_CODE_NAMES: Dict[str, str] = {
    "si": "sinhala",
    "ta": "tamil",
    "en": "english",
    "hi": "hindi",
    "ml": "malayalam",
    "kn": "kannada",
    "te": "telugu",
    "ur": "urdu",
    "ar": "arabic",
}

# What goes in `code_switching` when stage 6 found no embedded language.
# The Tamil tab already spells this `no_code_switching` in 41 rows; the
# alternative (writing the matrix language alone, "tamil") would read as
# an unfinished answer rather than a negative one.
DEFAULT_NO_CODE_SWITCHING = "no_code_switching"

# Stage 7's speaker count -> the sheet's wording. Keys are compared as
# strings so a YAML override can write either `2:` or `"2":`.
DEFAULT_SPEAKER_COUNT_LABELS: Dict[str, str] = {"1": "single", "2": "two"}
DEFAULT_SPEAKER_COUNT_OTHER = "multiple"

# Stage 5's male/female speaking time -> the sheet's wording. A clip counts
# as "both" only when each gender holds at least `mixed_gender_min_ratio`
# of the speech: a single stray misclassified span in an otherwise
# single-speaker clip shouldn't relabel it.
DEFAULT_GENDER_LABELS: Dict[str, str] = {"male": "male", "female": "female", "both": "both"}
DEFAULT_MIXED_GENDER_MIN_RATIO = 0.2

# `acoustic_condition`, rendered from stage 9's background-quality MOS
# (`dnsmos_bak`, ~1-5, higher = cleaner background) and stage 5's
# `music_ratio`. Music wins when present: "background_music" says more
# about a clip than how quiet that music is.
#
# THESE THRESHOLDS ARE UNCALIBRATED. They're plausible DNSMOS BAK values,
# not values measured on Sinhala/Tamil YouTube audio, and they should be
# set from a real run's distribution -- see configs/stage10.yaml. Getting
# them wrong costs a re-render, not a re-scoring, which is why they live
# at this end of the pipeline.
DEFAULT_ACOUSTIC_THRESHOLDS: Dict[str, float] = {"studio_clean": 4.0, "low_background_noise": 3.0}
DEFAULT_ACOUSTIC_NOISY = "high_background_noise"
DEFAULT_ACOUSTIC_MUSIC = "background_music"
DEFAULT_MUSIC_RATIO = 0.15

# The column whose value tells two clip rows apart, and so decides what a
# rerun considers already written. `name_in_drive` is the clip filename,
# which stage 4 makes unique per video by construction.
DEFAULT_CLIP_ROW_KEY = "name_in_drive"


def language_name(code: str, names: Dict[str, str]) -> str:
    """`si` -> `sinhala`, leaving anything unmapped as-is (lowercased)."""
    key = str(code or "").strip().lower()
    return names.get(key, key)


def derive_code_switching(
    record: Dict[str, Any], names: Dict[str, str], none_value: str = DEFAULT_NO_CODE_SWITCHING
) -> str:
    """Stage 6's tags in the sheet's spelling: `sinhala-english`, or
    `no_code_switching` when stage 6 found no embedded language.

    Blank when stage 6 didn't tag this clip at all (a run that skipped
    stage 6, or an older manifest), which is the signal to keep whatever
    the source row said instead of overwriting it with a guess. That's a
    different answer from `no_code_switching`, which is a measurement.
    """
    matrix = str(record.get("matrix_language") or "").strip()
    if not matrix:
        return ""

    parts = [language_name(matrix, names)]
    for embedded in record.get("embedded_languages") or []:
        rendered = language_name(str(embedded), names)
        if rendered and rendered not in parts:
            parts.append(rendered)

    return "-".join(parts) if len(parts) > 1 else none_value


def derive_speaker_count(record: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Stage 7's distinct-speaker count in the sheet's wording.

    Blank when stage 7 didn't run, or when it heard nobody -- a 0 would
    be a diarization failure rather than a clip with no speakers in it,
    and inheriting the source row beats publishing "single" on a guess.
    """
    count = record.get("speaker_count")
    if count in (None, ""):
        return ""
    try:
        count = int(count)
    except (TypeError, ValueError):
        return ""
    if count <= 0:
        return ""

    labels = {**DEFAULT_SPEAKER_COUNT_LABELS, **{str(k): v for k, v in (config.get("speaker_count_labels") or {}).items()}}
    return labels.get(str(count), str(config.get("speaker_count_other") or DEFAULT_SPEAKER_COUNT_OTHER))


def derive_speaker_gender(record: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Stage 5's male/female speaking time in the sheet's wording.

    Blank unless stage 5 ran with `detect_gender` on -- with it off the
    fields are absent (not zero), so this can tell "not measured" from
    "no female speech in this clip".
    """
    male = record.get("male_speech_s")
    female = record.get("female_speech_s")
    if male is None and female is None:
        return ""

    try:
        male_s = float(male or 0.0)
        female_s = float(female or 0.0)
    except (TypeError, ValueError):
        return ""

    total = male_s + female_s
    if total <= 0:
        return ""

    labels = {**DEFAULT_GENDER_LABELS, **(config.get("gender_labels") or {})}
    min_ratio = float(config.get("mixed_gender_min_ratio", DEFAULT_MIXED_GENDER_MIN_RATIO))
    if min(male_s, female_s) / total >= min_ratio:
        return str(labels["both"])
    return str(labels["male"] if male_s >= female_s else labels["female"])


def derive_acoustic_condition(record: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Stage 5's music ratio and stage 9's background MOS, as one label.

    Music first: a clip with a bed of music under the speech is described
    by that, not by how quiet the music is. Otherwise the background
    quality score picks a band. Blank when neither stage measured
    anything, so the source row's value survives.
    """
    music_ratio = record.get("music_ratio")
    if music_ratio not in (None, ""):
        try:
            if float(music_ratio) >= float(config.get("music_ratio_threshold", DEFAULT_MUSIC_RATIO)):
                return str(config.get("acoustic_condition_music") or DEFAULT_ACOUSTIC_MUSIC)
        except (TypeError, ValueError):
            pass

    bak = record.get("dnsmos_bak")
    if bak in (None, ""):
        return ""
    try:
        bak = float(bak)
    except (TypeError, ValueError):
        return ""

    thresholds = config.get("acoustic_condition_thresholds") or DEFAULT_ACOUSTIC_THRESHOLDS
    # Highest threshold first, so the bands read top-down however the
    # config happened to order them.
    for label, minimum in sorted(thresholds.items(), key=lambda kv: float(kv[1]), reverse=True):
        if bak >= float(minimum):
            return str(label)
    return str(config.get("acoustic_condition_noisy") or DEFAULT_ACOUSTIC_NOISY)


def clip_drive_link(drive_item: Optional[DriveItem]) -> str:
    """The clip's own Drive link, falling back to the `/file/d/<id>/` form."""
    if drive_item is None:
        return ""
    return drive_item.web_view_link or file_url(drive_item.id)


def derived_values(
    record: Dict[str, Any],
    drive_item: Optional[DriveItem],
    config: Dict[str, Any],
    stored_date: str = "",
) -> Dict[str, Any]:
    """Everything this run measured about one clip, by logical field name.

    A field is omitted (not blanked) when the run has nothing to say about
    it, so an inherited value survives rather than being overwritten with
    an empty cell.
    """
    values: Dict[str, Any] = {}

    link = clip_drive_link(drive_item)
    if link:
        values["source_url"] = link

    source_video_id = str(record.get("source_video_id") or "").strip()
    if source_video_id:
        values["source_id"] = source_video_id

    clip_path = Path(str(record.get("local_path") or ""))
    if clip_path.name:
        values["name_in_drive"] = clip_path.name
        if clip_path.exists():
            values["size"] = clip_path.stat().st_size

    duration_s = record.get("duration_s")
    if duration_s not in (None, ""):
        try:
            values["duration_minutes"] = round(float(duration_s) / 60.0, 4)
        except (TypeError, ValueError):
            logger.debug("clip %s has an unparseable duration_s %r", clip_path.name, duration_s)

    if stored_date:
        values["stored_date"] = stored_date

    # Each of these is blank when the stage that measures it didn't run,
    # and a blank is left out of `values` entirely -- that's what lets the
    # inherited value survive instead of being overwritten with an empty
    # cell. See the module docstring.
    rendered = {
        "code_switching": derive_code_switching(
            record,
            {**DEFAULT_LANGUAGE_CODE_NAMES, **(config.get("language_code_names") or {})},
            str(config.get("no_code_switching_value") or DEFAULT_NO_CODE_SWITCHING),
        ),
        "speaker_count": derive_speaker_count(record, config),
        "speaker_gender": derive_speaker_gender(record, config),
        "acoustic_condition": derive_acoustic_condition(record, config),
    }
    values.update({key: value for key, value in rendered.items() if value})

    return values


def build_clip_row(
    record: Dict[str, Any],
    parent_row: Optional[SheetRow],
    clip_resolved: Dict[str, str],
    parent_resolved: Dict[str, str],
    drive_item: Optional[DriveItem],
    config: Dict[str, Any],
    stored_date: str = "",
) -> Dict[str, Any]:
    """One clip -> `{Pre-Processed header: value}`, ready to append.

    `clip_resolved` and `parent_resolved` are the same logical->header
    mapping resolved against the two different tabs, so a column renamed
    in one of them still lands in the right place. A logical field the
    Pre-Processed tab doesn't have a column for is skipped entirely --
    adding columns to that tab is the user's call, not this stage's.
    """
    inherited = config.get("clip_inherited_columns") or DEFAULT_CLIP_INHERITED
    derived_fields = config.get("clip_derived_columns") or DEFAULT_CLIP_DERIVED
    measured = derived_values(record, drive_item, config, stored_date)

    row: Dict[str, Any] = {}

    for logical in inherited:
        header = clip_resolved.get(logical)
        if header is None or parent_row is None:
            continue
        parent_header = parent_resolved.get(logical)
        if parent_header is None:
            continue
        row[header] = parent_row.values.get(parent_header, "")

    for logical in derived_fields:
        header = clip_resolved.get(logical)
        if header is None or logical not in measured:
            continue
        row[header] = measured[logical]

    # Last: fill only what's still empty, so the sheet's own value always
    # wins over the pipeline's stand-in.
    for logical in config.get("clip_fallback_columns") or DEFAULT_CLIP_FALLBACK:
        header = clip_resolved.get(logical)
        if header is None or row.get(header) or logical not in measured:
            continue
        row[header] = measured[logical]

    return row


def existing_row_keys(table: SheetTable, key_header: Optional[str]) -> set:
    """The key-column values already present in a Pre-Processed tab.

    What makes a rerun resume rather than duplicate: a clip whose key is
    already in the tab is one a previous run got as far as writing, so
    this run appends only what's missing. Blank cells are ignored -- the
    tabs ship with a placeholder row, and treating its empty key as
    "already written" would swallow a real clip.
    """
    if not key_header:
        return set()
    return {row.values.get(key_header, "") for row in table.rows if row.values.get(key_header, "")}


def new_rows(rows: List[Dict[str, Any]], key_header: Optional[str], seen: set) -> List[Dict[str, Any]]:
    """Filter `rows` down to the ones `seen` doesn't already have.

    Deliberately does *not* mutate `seen`: a key counts as written once
    the append actually succeeds, not once it's queued. The caller commits
    them afterwards, so a failed append leaves the tab's state as this run
    found it. A key repeated inside one batch is still only returned once.
    """
    if not key_header:
        return list(rows)

    fresh: List[Dict[str, Any]] = []
    batch = set(seen)
    for row in rows:
        key = str(row.get(key_header, ""))
        if not key or key in batch:
            continue
        batch.add(key)
        fresh.append(row)
    return fresh


def row_keys(rows: List[Dict[str, Any]], key_header: Optional[str]) -> set:
    """The key values `rows` carry -- what a successful append adds to `seen`."""
    if not key_header:
        return set()
    return {str(row.get(key_header, "")) for row in rows if row.get(key_header, "")}


def resolve_clip_tab(language: str, clip_sheet_tabs: Dict[str, str]) -> str:
    """The Pre-Processed tab a language's clip rows belong in, or "".

    Matched the same lenient way as Drive folder names, so a config key of
    `sinhala` finds the language `Sinhala` that stage 0 stamped.
    """
    from src.integrations.drive_store import normalize_folder_name

    target = normalize_folder_name(language)
    if not target:
        return ""
    for key, tab in (clip_sheet_tabs or {}).items():
        if normalize_folder_name(key) == target:
            return str(tab)
    return ""
