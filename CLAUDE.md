# audio-cleaning-pipeline

# si-ta-audio-pipeline

## Purpose
Clean scraped YouTube audio (Sinhala + Tamil) into a versioned corpus for 
self-supervised speech pretraining. Output is bulk unlabeled audio only — no transcripts, no labels.

## Pipeline stages (strict order, each stage reads/writes a manifest)
0. **sheet intake** (sheet-driven runs only) — read the tracking
   spreadsheet, take every row whose `preprocess_check` is unset, and
   download those raw files. Stamps each row's **language** and **genre**
   onto the manifest; nothing else in the pipeline knows them, and
   stage 10 needs them to pick an upload folder. Alternative front door
   to stage 1, not an addition: a run uses one or the other.
1. **video-level dedup** — id/title/channel hash, cheap pass BEFORE any 
   per-file audio processing. Purpose: avoid wasting compute on reuploads.
2. **sanity + corruption check** — soundfile/torchaudio. Drop corrupt or 
   dead-silent files.
3. **format + loudness** — ffmpeg + pyloudnorm. Normalize to consistent 
   LUFS target before VAD (stabilizes VAD thresholds across sources).
4. **VAD + segmentation** — Silero VAD. Bound output clips to 1-20s. 
   If VAD produces a longer span, sub-split at the nearest pause — 
   never hard-cut mid-word.
5. **speech vs music/noise** — inaSpeechSegmenter. Drop music/noise-only 
   segments before language ID.
6. **language tagging** — VoxLingua107 (SpeechBrain). This is a TAGGING 
   step, not a filter. Output `matrix_language` (si/ta) + `code_mix` 
   (bool) + `embedded_languages` (list). Only drop content that is 
   genuinely off-target (pure English, other languages, wrong-language 
   videos). NEVER drop Sinhala/Tamil audio just because it has 
   English words mixed in — that's normal usage and must stay in the 
   corpus, correctly labeled. When the sheet gives the clip's language, 
   that is the prior: ambiguous clips are kept with `matrix_language` 
   from the sheet and `langid_status: review` (also listed in 
   `stage6_review.jsonl`); only a confident, non-confusable other 
   language with ~no probability on the expected one is dropped. 
   VoxLingua107 confuses Sinhala↔Hindi and Tamil↔Malayalam.
7. **speaker diarization** — pyannote-audio. Flag overlapping speech 
   (`overlap_flag` bool). Do NOT drop — overlap is metadata, not a 
   filter condition. Full diarization only needed if building 
   speaker-task eval data separately.
8. **segment-level dedup** — chromaprint/embeddings. Catches repeated 
   intros/reused clips that stage 1's video-level dedup can't (e.g. 
   same jingle across 200 videos from one channel).
9. **quality tag (optional)** — DNSMOS/Brouhaha. TAG don't drop — 
   store `quality_score`, let downstream training decide whether to 
   filter or use quality-weighted sampling.
10. **manual spot-check** — ~20 random clips per source, human review, 
    before promoting to the clean corpus, then **publish**: upload each
    video's clips to `Pre Processed Data/<Language>/<Genre>/<video>/` in
    Drive, append one row per clip to the `Pre-Processed-<Language>` tab,
    and tick that video's `preprocess_check`. One video becomes many
    clips, so the writeback is split: `YouTube-<Language>` stays one row
    per video and only gets ticked, `Pre-Processed-<Language>` is one row
    per clip. The code half (`src/stage10_publish/`) automates the
    promotion, not the review — do the spot-check first.

## Non-negotiable conventions
- Every stage is a pure function over a manifest (jsonl): never mutate 
  audio files in place.
- Every dropped file gets logged to `data/logs/dropped.jsonl` with a 
  `stage` and `reason` field — nothing disappears silently.
- Per-clip metadata schema (carried through every stage):
  `source_video_id, channel, license, matrix_language, code_mix, 
  embedded_languages, overlap_flag, quality_score, duration_s`
- "Tag, don't drop" is the default for anything judgment-based 
  (language mixing, quality, overlap). Only drop for: corruption, 
  duplication, wrong language entirely, non-speech content.
- Config values (thresholds, paths, model checkpoints) live in 
  `configs/*.yaml` — never hardcode.
- A clip's **language and genre come from the sheet row**, never from the 
  audio. Stage 0 stamps them, stage 2's `upstream_manifest_path` rejoins 
  them after its glob, stages 3-9 carry them forward, stage 10 reads them. 
  If they're missing at stage 10, that's a drop with a reason — never 
  guess a folder to publish into.
- `source_video_id` is the raw file's **Drive file id** (stage 0/1), never 
  a title hash: titles are often pure Sinhala/Tamil and episodes share 
  titles, so a title hash collides and downloads overwrite each other. 
  The channel+title hash survives only as stage 1's reupload-dedup key.
- Sheet columns are addressed **by header name**, never by column letter: 
  the sheet is hand-edited and columns get inserted and renamed. Same for 
  Drive folders, matched leniently on name (`news` finds `News`).
- Only tick `preprocess_check` **after** every clip for that video has 
  uploaded *and* has its row in `Pre-Processed-<Language>`. A half-
  published video must stay visibly pending.
- A `Pre-Processed-*` row's fields are either **inherited** from the 
  video's `YouTube-*` row (source descriptions no model here can measure — 
  `speaking_style`, `language_formality`, `accent_or_region`) or 
  **derived** from the clip (`duration_minutes`, `size`, its own 
  `source_url`, plus `code_switching`/`speaker_gender`/`speaker_count`/
  `acoustic_condition` from stages 5-9). Which is which is config, not 
  code: `clip_inherited_columns` / `clip_derived_columns`. Clips share 
  their video's `source_id` and are told apart by `name_in_drive` — and 
  because `source_id` is blank on ~80% of the source rows, 
  `clip_fallback_columns` fills it from the pipeline's `source_video_id` 
  when, and only when, the sheet left it empty.
- Stages **measure**, stage 10 **renders**. A stage records numbers 
  (`male_speech_s`, `music_ratio`, `dnsmos_bak`, `speaker_count`); the 
  sheet's vocabulary (`both`, `studio_clean`, `multiple`) is applied only 
  in `clip_rows.py`. Keep it that way — a mislabelled threshold must cost 
  a stage 10 rerun, never a re-run of DNSMOS or diarization over the corpus.
- A derived field that its stage didn't measure renders **blank**, and a 
  blank leaves the inherited value alone. Distinguish "not measured" from 
  a measured negative: stage 5 omits the gender fields entirely when 
  `detect_gender` is off rather than writing 0.0, because a 0.0 would read 
  as "no female speech in this clip".
- Stage 10 never adds a column or a tab to the spreadsheet. A logical 
  field with no column in the `Pre-Processed-*` tab is skipped, and a 
  missing tab is an error — same reasoning as genre folders in Drive.
- Track final corpus + metadata with DVC, remote is DagsHub.

## Stack
- Python 3.11, dependency management via Poetry
- Each stage lives in `src/stageN_<name>/`, runnable standalone 
  (`python -m src.stage4_vad_segment --config configs/stage4.yaml`)
- `src/integrations/` is shared Google plumbing (one OAuth loader, a 
  header-addressed Sheets client, a read/write Drive client) — not a 
  stage, used by stages 0 and 10
- `src/orchestration/` wraps stages 0-10 as Dagster software-defined 
  assets for run history/observability (`dagster dev`) -- purely additive, 
  calls each stage's existing `load_config()`/`process()` unchanged
- Tests use small synthetic manifests, not real audio, unless testing 
  audio-processing logic directly

## What NOT to do
- Don't merge stages together for "efficiency" — keep them independently 
  runnable and testable, this is a research pipeline that will be 
  iterated on stage-by-stage.
- Don't silently change a tag-based stage (6, 7, 9) into a hard filter 
  — this was a deliberate design decision, ask before changing it.
- Don't let stage 10 create language or genre folders by default. An 
  unrecognized genre is a typo far more often than it's a new category, 
  and a stray folder in the corpus tree is harder to notice than a drop 
  in the log. `create_missing_genre_folders` exists for the deliberate case.
- Don't write per-clip detail onto the `YouTube-*` rows. Those are one 
  row per *video*; a video can produce hundreds of clips, and the whole 
  reason `Pre-Processed-Sinhala`/`Pre-Processed-Tamil` exist is to hold 
  the per-clip rows. `preprocess_drive_link` is the leftover of the old 
  one-link-per-video shape: write it only where the column still exists, 
  and never make it required.
- Don't have stage 2 read an upstream manifest *instead of* globbing — the 
  glob is what lets a plain zip of audio be an entry point. The 
  `upstream_manifest_path` join is additive and defaults off.
- Don't build ASR transcript collection into this pipeline — that's a 
  separate repo with its own alignment/QA requirements.