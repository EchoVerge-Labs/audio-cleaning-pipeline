# audio-cleaning-pipeline

# si-ta-audio-pipeline

## Purpose
Clean scraped YouTube audio (Sinhala + Tamil) into a versioned corpus for 
self-supervised speech pretraining. Output is bulk unlabeled audio only — no transcripts, no labels.

## Pipeline stages (strict order, each stage reads/writes a manifest)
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
   corpus, correctly labeled.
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
    before promoting to the clean corpus.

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
- Track final corpus + metadata with DVC, remote is DagsHub.

## Stack
- Python 3.11, dependency management via Poetry
- Each stage lives in `src/stageN_<name>/`, runnable standalone 
  (`python -m src.stage4_vad_segment --config configs/stage4.yaml`)
- `src/orchestration/` wraps stages 1-7 as Dagster software-defined assets
  for run history/observability (`dagster dev`) -- purely additive, calls
  each stage's existing `load_config()`/`process()` unchanged
- Tests use small synthetic manifests, not real audio, unless testing 
  audio-processing logic directly

## What NOT to do
- Don't merge stages together for "efficiency" — keep them independently 
  runnable and testable, this is a research pipeline that will be 
  iterated on stage-by-stage.
- Don't silently change a tag-based stage (6, 7, 9) into a hard filter 
  — this was a deliberate design decision, ask before changing it.
- Don't build ASR transcript collection into this pipeline — that's a 
  separate repo with its own alignment/QA requirements.