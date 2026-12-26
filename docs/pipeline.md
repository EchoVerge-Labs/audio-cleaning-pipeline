# Pipeline stages

What each stage does, what it removes, and what it records. The diagram is in the
[project README](../README.md#pipeline).

## Shared rules

- **Manifests in, manifests out.** A stage reads a JSON Lines manifest and writes a new one. It never
  edits audio in place.
- **Every drop is logged** with a `stage` and a `reason`, in `data/logs/` or, for app runs, in
  `data/runs/<run id>/logs/`.
- **Tag, don't drop.** Audio is removed only for corruption, duplication, a wrong language or
  non-speech content. A stage may also drop a clip it could not process, such as `scoring_failed`.
- **Settings live in `configs/stageN.yaml`**, never in code. The values below are the defaults.
- **Stages measure, stage 10 words it.** Stages store numbers, and stage 10 turns them into sheet
  labels such as `studio_clean`. Changing a label threshold means rerunning only stage 10.

## Which stages run

| Input | Stages | Published? |
|---|---|---|
| **Tracking sheet** | 0, then 2 to 10 | Yes, to Drive and the sheet |
| **Drive folder** | 1, then 2 to 9 | No |
| **Zip of audio** | 2 to 9 | No |

A clip's language and genre come from its sheet row and are never guessed from the audio. Stage 2
rejoins them to each file through `upstream_manifest_path`, and the later stages carry them along.

## The stages

### 0 · Sheet intake

Takes the rows whose `preprocess_check` is not marked done, and downloads each one's audio. Files are
named by their Drive file id, so two videos with the same title never overwrite each other. A row
whose language, genre or link can't be resolved is dropped before anything is downloaded.

### 1 · Video dedup

The starting point for a Drive folder. Hashes the normalized channel and title to skip re-uploads
before any audio is processed. Sheet runs leave this check off by default
(`dedup_by_source_video_id`), because the sheet already has one row per file.

### 2 · Sanity check

Drops files that are corrupt, empty or silent, and moves them to `data/quarantine/stage2`. In a sheet
or Drive run it also drops leftover files that aren't in the current batch (`no_upstream_record`).

### 3 · Format and loudness

Converts to 16 kHz mono WAV and normalizes to −23 LUFS, with a peak ceiling of 0.98. Consistent
loudness keeps the next stage's speech threshold reliable across sources.

### 4 · Segmentation

Finds speech with Silero VAD and packs it into clips of 10 to 20 s, cutting only at pauses. Silence of
2 s or more always ends a clip, so some are shorter. Spans under 1 s are merged or dropped. If there is
no pause to cut at, a clip may run past 20 s rather than be cut in the middle of a word.

### 5 · Speech check

Labels each clip's speech, music and noise with inaSpeechSegmenter. Drops clips that are less than half
speech, recording the reason as `music_only`, `noise_only`, `silence_only` or `insufficient_speech`. Kept
clips store `speech_ratio`, `music_ratio`, `noise_ratio`, and the seconds of male and female speech.

### 6 · Language

Identifies the language with VoxLingua107, using the sheet's language as the starting assumption:

| The model hears | Result |
|---|---|
| The expected language, at 50% or more | Kept, `langid_status: confident` |
| Anything doubtful: low confidence, the other target language, or one it often confuses with the expected language | Kept, `langid_status: review`, with a `langid_review_reason` |
| A clearly different language at 80% or more, with the expected one under 5% | Dropped as `off_target_language` |

Flagged clips are also listed in `stage6_review.jsonl`. English mixed into Sinhala or Tamil is normal
speech: it is recorded in `code_mix` and `embedded_languages` and never causes a drop. Clips with no
sheet language must be recognized as Sinhala or Tamil at 50% or more to be kept.

### 7 · Speakers

Runs pyannote speaker diarization. Stores `speaker_count`, and sets `overlap_flag` when two people talk
at once for at least 0.3 s. Removes nothing for overlap.

### 8 · Clip dedup

Compares spectral fingerprints within each channel and drops clips at least 95% similar with nearly the
same length. This catches reused intros and jingles that stage 1 can't see.

### 9 · Quality

Scores each clip with DNSMOS. Stores the overall score as `quality_score`, with the signal, background
and P.808 scores alongside. Training can then filter or weight by quality.

### Manual spot-check

Listen to about 20 random clips per source before publishing. This step is not automated.

### 10 · Publish

Uploads each video's clips to Drive, adds one row per clip to the sheet, then ticks the video. See
[Publishing](publishing.md).
