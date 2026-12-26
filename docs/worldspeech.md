# WorldSpeech import

Brings Sri Lankan parliamentary speech from
[disco-eth/WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech) into the same corpus.
The dataset is already cut into clips, so this path skips segmentation and quality scoring.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/worldspeech-dark.png">
  <img alt="WorldSpeech path: format and loudness, speech check, language tagging, dedup against the corpus, manual review, then publishing to Drive and the sheet." src="assets/worldspeech-light.png">
</picture>

## Getting started

Open the app with `scripts/run_app.sh` and
select **WorldSpeech Import**. Choose **Sinhala (si_lk)** or **Tamil (ta_lk)**,
set the source-hour budget (default **100 hours per run/language**), optionally
cap record count, and choose the existing `political_speech` genre. The genre
vocabulary is in `configs/genres.yaml`, shared with the YouTube pipeline.

Install the additional optional loader alongside the existing components:

```bash
poetry install -E worldspeech -E app -E gdrive -E inaseg -E langid -E torch
```

`ffmpeg` must be on PATH. Google credentials and corpus destinations continue
to come from `configs/stage10.yaml`. Language/model thresholds and the LUFS
target come from the existing stage YAML files. WorldSpeech-specific selection,
paths, provenance and review settings live in `configs/worldspeech.yaml`.

Speech validation and language tagging use the same spawned process pools as
YouTube: `workers` in `configs/stage5.yaml` and `configs/stage6.yaml` (default 5).
Each worker reuses its model and checkpoints successful predictions for resume.
Clip order is preserved. Language tagging trusts the dataset's stated language
the way YouTube runs trust the sheet: doubtful clips are kept and flagged in
`language_review_reason`, and only a clear off-target language is dropped.
Speech filtering is WorldSpeech-specific. Publishing already
shares YouTube's threaded uploads (`upload_workers` in `configs/stage10.yaml`,
default 5).

# Workflow

The workflow is **WorldSpeech train intake → format/LUFS → speech validation
→ language tagging → segment dedup → manual review → Stage 10 publishing**.
It never invokes YouTube intake, video dedup, VAD, duration splitting or
DNSMOS. Speaker diarization is available but off by default. Output is 16 kHz mono PCM16 WAV; 30-second segments
remain single clips. Original metadata (including existing DNSMOS scores,
CER/SNR, source offsets, source URL and session date) survives in the manifests.
Transcripts are neither required nor used in processing.

Use **Inspect Dataset** for metadata-only selection counts/hours. Then click
**Run WorldSpeech Pipeline**. Review the table and the audio in **Manual
spot-check audio**, optionally reject individual IDs, and explicitly approve
**Publish Approved Clips**. There is no automatic publishing. Clips flagged in
`language_review_reason` are published unless you reject them, and the audio
sample is random, so check that column in the table first. The run directory
and `manifests/review.jsonl` are shown; **Open review** reopens a completed run
after restarting Streamlit. Run settings are frozen for publishing, so changing
the language controls cannot retarget an already processed run.

# Resuming and restarting

**Resume an interrupted run:** save the Run ID shown when processing starts.
Enter it (or the full run directory) in **WorldSpeech run ID or directory** and
click **Resume Run**. IDs are looked up under the selected Working directory.
Resume uses the run's original saved settings, skips completed stages, and
reuses per-clip normalization results, speech/language/diarization predictions,
and dedup fingerprints. The unfinished clip is retried. It does not publish.

**Restart from any enabled stage (including completed runs):** enter the run ID,
select **Restart from stage**, then click **Restart from stage**. The selected
stage and every later stage rerun with their prediction caches cleared; earlier
completed stages and audio are reused. This also recovers a run where diarization
failed and dropped every clip. Fix the missing dependency first. Restart uses the
saved run settings, rebuilds the review, and does not publish or undo prior uploads.

```bash
poetry run python -m src.worldspeech resume --run-id 05b50ebd5f76 --restart-from diarization
```

CLI stages: `intake`, `format`, `speech`, `language`, `diarization`, `dedup`.
Disabled stages cannot be selected. Python callers can pass `restart_from` to
`resume_pipeline` or `run_pipeline`; Dagster import config exposes the same field.
If processing is interrupted after restart, use normal **Resume Run** to retain
new progress.

Keep the run directory, source/cache audio, and normalized audio on the same
machine at their original paths. `run_state.json` records the current stage
and progress; `checkpoints.sqlite3` holds committed clip results. Only one
process can run/resume a given run at a time. An interrupted intake replays its
saved selection settings and reuses available source files; dedup rebuilds
comparisons using cached fingerprints. Fix persistent GPU/runtime errors before
retrying: resume preserves work but does not repair the crashing library.

Older runs can reuse completed intake, format, speech, language, and dedup
manifests. If an older run crashed during speech validation, that speech stage
must restart once because it did not save per-clip results. Older unmarked
diarization manifests are rebuilt because they may contain only partial output.

# Command line

CLI equivalents, from the repository root:

```bash
# Inspect the intended selection without fetching the audio column.
poetry run python -m src.worldspeech inspect --language si_lk --target-hours 100

# A small first run; omit --max-records for the full hour budget.
poetry run python -m src.worldspeech run --language si_lk --target-hours 100 --max-records 10

# Full independent Sinhala and Sri Lankan Tamil imports (new directories).
poetry run python -m src.worldspeech run --language si_lk --target-hours 100 --run-dir data/worldspeech/runs/sinhala-001
poetry run python -m src.worldspeech run --language ta_lk --target-hours 100 --run-dir data/worldspeech/runs/tamil-001

# Continue an interrupted run using its saved configuration.
poetry run python -m src.worldspeech resume --run-id sinhala-001
# Or specify the existing directory directly:
poetry run python -m src.worldspeech resume --run-dir data/worldspeech/runs/sinhala-001

# Only after manually reviewing the generated WAVs:
poetry run python -m src.worldspeech publish --run-dir data/worldspeech/runs/sinhala-001 --approved
poetry run python -m src.worldspeech publish --run-dir data/worldspeech/runs/tamil-001 --approved
```

`--seed`, `--cache-dir`, `--no-reuse-cache`, `--date-from`, `--date-to` and
`--max-records` override selection settings. `--reject-id SEGMENT_ID` can be
repeated when publishing. The standalone `intake` command requires a new
`--run-dir` and produces a normal manifest for the independently runnable
shared stages. Each full run uses a fresh directory; cached source audio is
reused, never normalized in place. A completed selection is cached so repeating
it at the same dataset revision can avoid streaming the audio again. A branch
revision such as `main` is resolved to a commit before intake; pin that commit
in YAML for repeatable or offline cache reuse.

# How clips are selected

Selection is a seeded, bounded-buffer shuffle, not a uniform sample of the
entire corpus. The budget limits **original source hours**, not final usable
hours. Selection stops before the next whole clip would exceed the budget;
it never splits a clip to fill the last few seconds. Validation and dedup can
reduce the usable hours. Date filters are inclusive ISO dates. No clip duration
limit is applied. By default only clips with no detected speech, or in a clearly
different language, are rejected; ordinary parliamentary noise and English code
mixing are retained.

## Existing corpus deduplication

The default **corpus** scope recursively indexes processed Drive audio under
the selected language, across genres, then compares incoming clips against
that index and each other. The first index build downloads each existing clip
to a temporary local file, computes the existing Stage 8 spectral fingerprint,
and removes the temporary file. Later runs reuse fingerprints for immutable
Drive objects with the same ID/name/size. No corpus audio is deleted or changed.
A missing/unreadable reference fails the run rather than claiming dedup passed.

`dedup.reference_manifests` can additionally name local final clip JSONL
manifests, with `local_path` and `language` fields. Set `sync_drive: false` only
when those manifests cover the reference corpus you want to compare.
**selected** scope compares only this run's WorldSpeech records. The SQLite
cache is at `dedup.index_path`; remove/rebuild this local index if someone
replaces Drive audio in place without changing its ID/name/size.

The matcher retains Stage 8's spectral fingerprints, similarity threshold and
length tolerance. It detects aligned, similarly cut duplicates; it does **not**
guarantee detection of overlapping passages cut at different boundaries (for
example a 30-second WorldSpeech segment against differently cut YouTube clips).
The WorldSpeech implementation batches the same Hamming score with NumPy for
larger selections. This is not an embedding or time-offset search.

## Publishing and sheet setup

Final audio and a merged `clips.jsonl` go to the existing corpus tree:

```text
Pre Processed Data/
  Sinhala/<configured genre>/worldspeech/
  Tamil/<configured genre>/worldspeech/
```

Only the `worldspeech` child folder may be created. Language/genre folders
must already exist. Filenames use `ws_si_<sanitized ID>_<digest>.wav` or
`ws_ta_<sanitized ID>_<digest>.wav`. There is **no raw WorldSpeech Drive upload**.
Retries skip identical existing audio and sheet keys. The shared sidecar
preserves clips from earlier imports. A local lock serializes WorldSpeech
publishing against the same index path; coordinate publishing across separate
machines, since Drive does not provide an atomic sidecar merge.

Rows append only to **Pre-Processed-Sinhala** or **Pre-Processed-Tamil**.
YouTube source tabs are never read or ticked by this workflow. Stage 10 never
creates tabs or columns; missing optional headers are skipped. `name_in_drive`
(or the configured row-key header) is required for safe retries. Add these
optional headers manually to the **existing** processed tabs if desired:

```text
source_type
source_dataset
source_dataset_id
original_source_url
source_split
license
```

For WorldSpeech, `source_url` stays blank and `preprocess_drive_link` contains
the **final WAV URL**. If that header is absent, add it manually to expose the
link in the sheet; the URL also remains in the published manifest/sidecar.
`raw_duration_minutes`, `usable_duration_minutes`, `channel_name`, `consent`,
and `preprocess_check` are populated only where those headers exist; the older
`duration_minutes` column is still supported. Unmeasured speaker count/gender
and unconfigured consent/style/formality/accent stay blank. The dataset license
and Sri Lankan source-license description are recorded separately, based on
the [WorldSpeech dataset card](https://huggingface.co/datasets/disco-eth/WorldSpeech).

A reviewed WAV's checksum is verified before uploading. Existing same-name
corpus audio with different content is left untouched and reported as a publish
failure. Sheet failures are logged and can be retried with the same reviewed
run. Published clip manifests are under `manifests/published.jsonl`; every drop
has stage, reason and source dataset ID in `data/logs/dropped.jsonl`, with a
run-local copy in `dropped.jsonl`. Selection exclusions are counted separately
from processing drops. Keep the final WAVs and clip manifests with the existing
DVC/DagsHub corpus versioning workflow; intermediate downloads are local cache.

## Dagster and tests

The additive WorldSpeech code location has separate import and approved-publish
jobs; the existing YouTube jobs, sensor, assets and cleanup remain unchanged:

```bash
poetry run dagster dev -m src.orchestration.worldspeech
poetry run pytest tests/worldspeech
```

`worldspeech_import_job` accepts `config_path`, `language_config` and an optional
new `run_dir`. Set `resume: true` with an existing `run_dir` to continue using
that run's saved settings. `worldspeech_publish_job` requires the completed `run_dir` and
`approved: true` after review, with optional `rejected_ids`. The import job
