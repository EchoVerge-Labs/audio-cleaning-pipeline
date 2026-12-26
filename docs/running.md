# Running the pipeline

The app, the command line and Dagster all run the same stage code. Use whichever suits the job.

## One video, end to end

Before turning the sheet-driven loop loose on a whole tab, run it against
a single row. Every step below is scoped so a mistake costs one video.

```bash
# 0. Preflight the spreadsheet itself: does every column the configs
#    expect still exist, on all four tabs? Read-only, a few seconds.
poetry run python scripts/verify_sheet.py

# 1. Preflight the rows: validate the pending ones without downloading or
#    writing anything. Reports any row whose language/genre/source_url
#    won't resolve.
poetry run python -m src.stage0_sheet_intake --limit 1 --dry-run

# 2. Download exactly one row's raw audio.
poetry run python -m src.stage0_sheet_intake --limit 1

# 3. Clean it. Note --upstream-manifest: that's what carries the row's
#    language and genre past stage2's directory glob.
poetry run python -m src.stage2_sanity --audio-dir data/raw/stage0 --upstream-manifest data/manifests/stage0_manifest.jsonl
poetry run python -m src.stage3_format_loudness
poetry run python -m src.stage4_vad_segment
poetry run python -m src.stage5_speech_music
poetry run python -m src.stage6_language_id
poetry run python -m src.stage7_speaker_diarization
poetry run python -m src.stage8_dedup_segment
poetry run python -m src.stage9_quality_tag

# 4. Spot-check the clips in data/processed/stage4/ before publishing.

# 5. See where they'd land, without uploading or touching the sheet.
poetry run python -m src.stage10_publish --dry-run

# 6. Publish for real: uploads the clips, writes their Pre-Processed
#    rows, then ticks that one source row.
poetry run python -m src.stage10_publish
```

To target a specific row instead of "the first pending one", use
`--row 'YouTube-Tamil!7'` (or `--row 7` with `--tab YouTube-Tamil`).
`--no-sheet-update` on stage 10 uploads to Drive but leaves the sheet
alone; `update_clip_sheet: false` in the config keeps the tick while
leaving the `Pre-Processed-*` tabs untouched.

Reruns resume rather than duplicate, on both sides: clip names already in
the Drive folder aren't re-uploaded, and clip rows whose `name_in_drive`
is already in the `Pre-Processed-*` tab aren't re-appended. So if a run
dies halfway, just run it again.

## Streamlit app

The Streamlit app runs the whole thing end to end with per-stage
rerun/refresh, scoping each run's manifests/logs/output under
`data/runs/<run_id>/` instead of the shared `configs/*.yaml` paths Dagster
and the CLI use:

```bash
scripts/run_app.sh
```

That puts the GPU libraries on the path first. On Windows, use
`poetry run streamlit run app/streamlit_app.py`.

Pick **Tracking sheet** as the input source for the sheet-driven loop; the
"rows to process this run" box defaults to 1, so a first run against a live
sheet touches one video. **Google Drive folder** and **Zip file upload**
work the same way, minus stage 10.

Keep the browser tab open during a run: if it closes, the run stops when the current stage
finishes. To continue, enter the run id and resume it. A resumed run uses the settings it was
started with, and rerunning a stage continues through the stages after it.

## Dagster

`src/orchestration/` wraps each stage as a Dagster
[software-defined asset](https://docs.dagster.io/concepts/assets/software-defined-assets).
It's a thin wrapper — every asset just loads that stage's
`configs/stageN.yaml` and calls its existing `process()`; no stage logic,
config schema, or "tag don't drop" behavior changes.

```bash
poetry run dagster dev
```

Opens the Dagster UI at `localhost:3000`. Because stages 0 and 1 are
alternative front doors into stage 2, there are two jobs rather than one
`--select "*"`:

| Job | Runs |
|-----|------|
| `sheet_pipeline_job` | 0 → 2…9 → 10 → cleanup, the full sheet-driven loop |
| `drive_folder_pipeline_job` | 1 → 2…9, the Drive-folder path, no publish, no cleanup |

To run headlessly instead:

```bash
poetry run dagster job execute -m src.orchestration.definitions -j sheet_pipeline_job
```

### Working through the whole sheet

**One run is one batch, not the whole backlog.** `stage0_sheet_intake`
takes the next `batch_size` pending rows (default 25) and the run cleans
and publishes exactly those. Set it in the launchpad:

```yaml
ops:
  stage0_sheet_intake:
    config:
      batch_size: 25
```

Draining the backlog is then just running that job over and over, which
`drain_sheet_sensor` does: while rows are pending and no batch is in
flight, it launches the next one. It ships **stopped** — start it from the
UI's *Automation* tab when you actually want the machine grinding away
unattended.

This works because **the sheet is the queue**. Stage 10 ticks
`preprocess_check` only once a video's clips are safely in Drive, so the
next batch naturally resumes where the last one stopped, and a batch that
dies halfway leaves its rows unticked to be retried. There's no separate
progress state that can drift out of sync with the sheet — and unticking a
row by hand is all it takes to have it reprocessed.

Exactly one batch runs at a time, enforced twice: the sensor won't launch
while a run is active, and `dagster.yaml` caps `max_concurrent_runs` at 1.
Two batches would overwrite each other's `configs/*.yaml` manifest paths
and load two copies of TensorFlow, pyannote and SpeechBrain onto one
machine.

`cleanup_published_batch` deletes the local audio of every video stage 10
confirmed uploaded — raw download, normalized copy, and clips. It is
**off by default**, because those clips are what CLAUDE.md's manual
spot-check reviews. Turn it on only once you've accepted the loop runs
unattended:

```yaml
ops:
  cleanup_published_batch:
    config:
      enabled: true
```

Without it a long drain stops on a full disk long before it stops on an
empty sheet: 2,000 hours of source audio is roughly a quarter-terabyte,
held three times over.

### Run times

**On a CPU**, one 5.1-minute video took 395 s end to end, about 1.3× realtime. Stage 7 (speaker
diarization) took 181 s of that and the Drive upload 114 s. At that speed, a backlog of 2,000 hours
means months of continuous work, not days.

**On a GPU** (NVIDIA GB10), stage 7 handled 214 clips a minute against 7 on the CPU, with identical
output. Stage 5 speeds up only about 1.6×, because most of its work stays on the CPU.

Loading the models is a fixed cost per batch, so larger batches are more efficient.

## Running a stage directly

Every stage is runnable standalone against its own config and manifest:

```bash
poetry run python -m src.stage4_vad_segment --config configs/stage4.yaml
```

Each stage reads its input manifest, writes an output manifest, and logs
anything it drops to `data/logs/dropped.jsonl` with a `stage` and `reason`
field. Config values (thresholds, paths, model checkpoints) live in
`configs/*.yaml` — never hardcode them in stage code.
