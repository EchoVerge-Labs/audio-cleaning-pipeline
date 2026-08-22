# audio-cleaning-pipeline

Cleans scraped YouTube audio (Sinhala + Tamil) into a versioned corpus for
self-supervised speech pretraining. Output is bulk unlabeled audio only —
no transcripts, no labels.

See [CLAUDE.md](CLAUDE.md) for the full pipeline design (stage order,
per-clip metadata schema, and the "tag, don't drop" conventions).

## Pipeline stages

| # | Stage | Module | What it does |
|---|-------|--------|---------------|
| 0 | Sheet intake | `src/stage0_sheet_intake` | Download the raw audio for every tracking-sheet row whose `preprocess_check` is unset, stamping each one's language and genre onto the manifest |
| 1 | Video-level dedup | `src/stage1_dedup_video` | Drop reuploads via id/title/channel hash, before any per-file audio processing |
| 2 | Sanity + corruption check | `src/stage2_sanity` | Drop corrupt or dead-silent files |
| 3 | Format + loudness | `src/stage3_format_loudness` | Normalize to a consistent LUFS target |
| 4 | VAD + segmentation | `src/stage4_vad_segment` | Silero VAD, bound clips to 1–20s |
| 5 | Speech vs music/noise | `src/stage5_speech_music` | Drop music/noise-only segments |
| 6 | Language tagging | `src/stage6_language_id` | VoxLingua107 — tags `matrix_language`/`code_mix`, doesn't filter code-mixed speech |
| 7 | Speaker diarization | `src/stage7_speaker_diarization` | pyannote-audio — tags `overlap_flag`, doesn't filter |
| 8 | Segment-level dedup | `src/stage8_dedup_segment` | Spectral-fingerprint dedup, grouped by channel — catches reused jingles/intros stage 1 can't |
| 9 | Quality tag | `src/stage9_quality_tag` | DNSMOS (`speechmos`) — tags `quality_score`, doesn't filter |
| — | Manual spot-check | manual | ~20 random clips per source before promotion — do this before stage 10 |
| 10 | Publish + sheet writeback | `src/stage10_publish` | Upload each video's clips to `Pre Processed Data/<Language>/<Genre>/`, append one row per clip to `Pre-Processed-<Language>`, then tick the video's `preprocess_check` |

Each stage is a standalone, pure function over a manifest (jsonl) and can
be run independently — see [Running a stage directly](#running-a-stage-directly).

Stages 0 and 1 are **alternative front doors**, not sequential: a run uses
one or the other.

### The three input kinds

| Input | Stages | Publishes back? |
|-------|--------|-----------------|
| **Tracking sheet** | 0 → 2…9 → 10 | Yes — clips to Drive, link + tick to the sheet |
| **Drive folder** | 1 → 2…9 | No |
| **Zip of audio** | 2…9 | No |

Only a sheet-driven run reaches stage 10, because a clip's language and
genre come from its sheet row and exist nowhere else. That metadata
survives stage 2's directory glob via its `upstream_manifest_path`, which
rejoins each file to its stage 0/1 record by filename stem; stages 3–9
carry it forward untouched.

### The sheet-driven loop

`Data-Pipeline` scrapes YouTube and appends one row per uploaded raw file
to the [tracking spreadsheet](https://docs.google.com/spreadsheets/d/1laVwuZHN3V8FcPX_6s3bo9lRAy34wnU0vyxuw9MzukM/edit),
leaving `preprocess_check` blank. This pipeline picks those rows up:

```
sheet row (preprocess_check blank)
  └─ stage 0  download the raw file named by source_url,
              read its language + genre off the row
      └─ stages 2-9  clean, segment, tag
          └─ stage 10  upload the clips to
                       Pre Processed Data/<Language>/<Genre>/<video>/
                       append one Pre-Processed-<Language> row per clip
                       tick the video's preprocess_check
```

One video becomes many clips, so the writeback has two halves. The
`YouTube-<Language>` tabs stay **one row per video** and only ever get
ticked. Every per-clip detail lands in `Pre-Processed-Sinhala` /
`Pre-Processed-Tamil` — **one row per clip**, mirroring the source
schema:

| Column | Where the value comes from |
| --- | --- |
| `source_id`, `title`, `genre`, `language`, `speaking_style`, `speaker_count`, `speaker_gender`, `acoustic_condition`, `language_formality`, `accent_or_region`, `uploaded_date` | Inherited verbatim from the video's `YouTube-*` row — they describe the source, so they stay true of every clip cut from it. Sharing `source_id` is what makes "all clips from this row" a lookup. |
| `source_url` | The **clip's** own Drive file link |
| `name_in_drive` | The clip filename — also the key that stops a rerun duplicating rows |
| `duration_minutes`, `size` | Measured on the clip |
| `code_switching` | Stage 6's `matrix_language` + `embedded_languages`, as `sinhala-english`, or `no_code_switching` |
| `speaker_gender` | Stage 5's `male`/`female` speaking seconds (`detect_gender`), as `male` / `female` / `both` |
| `speaker_count` | Stage 7's distinct diarized speakers, as `single` / `two` / `multiple` |
| `acoustic_condition` | Stage 9's `dnsmos_bak` background-quality MOS, plus stage 5's `music_ratio` |
| `stored_date` | When the run published it |

The last four are *rendered*, not measured, at stage 10: stages 5-9 record
numbers (seconds, ratios, a MOS) and the sheet's wording is applied once,
here. So re-tuning where `studio_clean` ends and `low_background_noise`
begins is a config edit plus a stage 10 rerun — never a re-run of DNSMOS
over the corpus. Each one falls back to the source row's value when the
stage that measures it didn't run, so nothing is ever overwritten with a
blank.

`source_id` is a third case: inherited from the source row, but filled
from the pipeline's own `source_video_id` when that cell is blank — which
it is on ~80% of rows, and without it a clip row has no join key back to
its video. A real `source_id` on the sheet always wins.

Two columns no model in the pipeline can fill — `speaking_style` and
`language_formality` are lexical-semantic judgements — and
`accent_or_region` needs dialect ID, which VoxLingua107 (language ID)
doesn't do. Those stay inherited from the source row.

Which columns are inherited and which are derived is config
(`clip_inherited_columns` / `clip_derived_columns` in
`configs/stage10.yaml`), not code. `preprocess_drive_link` on the source
row is written only if that column still exists — `YouTube-Sinhala` has
dropped it now that the clip rows carry per-clip links, `YouTube-Tamil`
still has it, and stage 10 handles both.

Columns are matched **by header name**, case- and punctuation-insensitively
(`Preprocess Check` finds `preprocess_check`), so inserting or renaming
columns doesn't silently write into the wrong field. Genre folders in Drive
are matched the same lenient way (`news` finds `News`). A row whose
language, genre, or `source_url` can't be resolved is dropped with a reason
into `data/logs/stage0_dropped.jsonl` **before** anything is downloaded —
never guessed at, since a wrong guess files audio into the wrong corpus.

## Setup

### Prerequisites

- Python 3.11 or 3.12 (pinned via `requires-python` so Poetry can resolve a
  Dagster version compatible with the whole dependency set)
- [Poetry](https://python-poetry.org/) for dependency management
- `ffmpeg` on `PATH` (stage 3 shells out to it for format conversion/resampling)

### Install

Clone the repo and install the full environment — core pipeline (stages
1–9), stage 1's Google Drive access, the Streamlit frontend, and
dev/test tooling — via `poetry.lock`:

```bash
poetry install --all-extras
```

Poetry creates and manages its own virtualenv for the project (run
commands inside it with `poetry run <cmd>`, or `poetry shell` to drop
into it). `poetry.lock` pins every resolved version, including
torch/TensorFlow-based packages (torchaudio, silero-vad,
inaSpeechSegmenter, speechbrain, pyannote-audio) — torch/torchaudio are
pinned to PyTorch's CPU-only wheel index by default (see the
`[[tool.poetry.source]]` block in `pyproject.toml`); drop that source
block and re-run `poetry lock` if you have a CUDA GPU and want to use it.

If you'd rather install only what a subset of stages need (e.g. you're
only working on the cheap stages 1–3 and don't want torch/TensorFlow at
all), install a subset of the extras instead:

```bash
poetry install                                # core only (stages 1-3)
poetry install --extras "gdrive app"          # + stage1 Drive input, Streamlit frontend
poetry install --extras "torch"               # + stage4 Silero VAD (also needed by stage6/7)
poetry install --extras "inaseg"              # + stage5 inaSpeechSegmenter
poetry install --extras "langid torch"        # + stage6 VoxLingua107/SpeechBrain
poetry install --extras "diarize torch"       # + stage7 pyannote-audio
poetry install --extras "quality"             # + stage9 DNSMOS (speechmos)
poetry install --extras "dagster"             # + Dagster orchestration UI/CLI
```

Stage 8 (segment-level dedup) needs no extra — its spectral fingerprint is
plain numpy over the already-core `soundfile`/`numpy` dependencies.

### Credentials

Credentials live under `secrets/`, which is gitignored — never commit
anything in that directory.

**Stages 0, 1, and 10 — Google Drive + Sheets access:**
1. In Google Cloud Console, enable both the **Drive API** and the
   **Sheets API**, then create an OAuth "installed app" (Desktop app)
   client and download its client secret JSON.
2. Save it to `secrets/drive_client_secret.json` (path configurable via
   `credentials_path` in `configs/stage0.yaml`, `stage1.yaml`, and
   `stage10.yaml` — all three share one token).
3. Run the consent flow once up front:

   ```bash
   poetry run python scripts/setup_google_auth.py
   ```

   It opens a browser and caches the token to `secrets/drive_token.json`
   (`token_path` in the same configs), so every later run is
   non-interactive. Skipping this is fine — the first run does it itself —
   but doing it now means the browser prompt doesn't interrupt a long run.

   The scopes are `drive` + `spreadsheets`, wider than stage 1 alone needs,
   because stage 10 writes clips back into Drive and ticks the sheet. A
   token cached with narrower scopes is detected and re-consented
   automatically.

**Stage 7 — pyannote-audio (Hugging Face Hub gated models):**
1. Accept the model license at the
   [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
   model page, and at
   [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)'s
   (loaded internally by the pipeline).
2. Create a Hugging Face access token (read scope is enough).
3. Save it to `secrets/huggingface_secret.json` as `{"token": "hf_..."}`,
   or export it as the `HF_TOKEN` environment variable (`hf_token_path`
   in `configs/stage7.yaml`).

### Data versioning

Final corpus + metadata are tracked with [DVC](https://dvc.org), remote is
[DagsHub](https://dagshub.com). Once a DagsHub remote is configured for
this repo:

```bash
dvc pull   # fetch tracked data
dvc push   # push newly produced corpus/metadata
```

## Running the pipeline

There are three ways to run the pipeline, all calling the exact same
`load_config()`/`process()` functions underneath — pick whichever fits
what you're doing.

### Start with one file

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

### Frontend

The Streamlit app runs the whole thing end to end with per-stage
rerun/refresh, scoping each run's manifests/logs/output under
`data/runs/<run_id>/` instead of the shared `configs/*.yaml` paths Dagster
and the CLI use:

```bash
poetry run streamlit run app/streamlit_app.py
```

Pick **Tracking sheet** as the input source for the sheet-driven loop; the
"rows to process this run" box defaults to 1, so a first run against a live
sheet touches one video. **Google Drive folder** and **Zip file upload**
work as before, minus stage 10.

### Dagster (orchestration, run history, per-asset observability)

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

#### Working through the whole sheet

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

#### What this costs

Measured on one real 5.1-minute video, end to end: **395 s, about 1.3×
realtime**, of which stage 7 (diarization) was 181 s and the Drive upload
114 s. Model loading is a fixed cost per batch, so bigger batches amortize
it — but the backlog is ~2,000 hours of audio, so plan on **weeks of
continuous compute on one CPU box**, not hours. A GPU changes that
picture; nothing about the orchestration does.

### Running a stage directly

Every stage is runnable standalone against its own config and manifest:

```bash
poetry run python -m src.stage4_vad_segment --config configs/stage4.yaml
```

Each stage reads its input manifest, writes an output manifest, and logs
anything it drops to `data/logs/dropped.jsonl` with a `stage` and `reason`
field. Config values (thresholds, paths, model checkpoints) live in
`configs/*.yaml` — never hardcode them in stage code.

## Troubleshooting

### `ModuleNotFoundError: No module named 'pyparsing'` (or `requests_oauthlib`, `uritemplate`, `httplib2`)

The install is incomplete — poetry installed the top-level packages but not
their dependency closure. Check which stages are actually usable with:

```bash
poetry run python scripts/verify_env.py
```

That imports what each stage really imports, which is more honest than
`pip check` — see the note in that script about `tensorflow[and-cuda]`.

**On Windows, the usual cause is the `inaseg` extra.** `inaSpeechSegmenter`
depends on `tensorflow`, which depends on `nvidia-nccl-cu12` — a package
published with **Linux wheels only** (`manylinux_2_18_*`, no `win_amd64`)
and no platform marker to exclude it. Poetry fails on it and never installs
anything alphabetically after it, which strands ~45 packages including
`pyparsing`, `uritemplate`, `requests-oauthlib`, `torch`, and `streamlit` —
hence the unrelated-looking `ModuleNotFoundError`s.

It's the only locked package with no Windows-compatible wheel, so leaving
that one extra out lets everything else install:

```bash
poetry install -E gdrive -E torch -E langid -E diarize -E quality -E app
poetry run pip check   # should now be clean apart from inaspeechsegmenter
```

That gives you stages 0-4 and 6-10. **Stage 5 (speech vs music/noise) is the
only thing you lose** — it's the one stage that needs `inaseg`.

Either install it without the CUDA extras. inaSpeechSegmenter declares
`tensorflow[and-cuda]`, and it's that **extra** — not TensorFlow itself —
that pulls the Linux-only `nvidia-nccl-cu12`. Plain `tensorflow` 2.21.0 has
a `win_amd64` wheel for every supported Python, and the `and-cuda` extra
adds only the NVIDIA CUDA runtime, which a CPU-only Windows box can't use:

```bash
poetry run pip install --no-deps inaSpeechSegmenter
poetry run pip install pandas scikit-image pyannote-core pytextgrid Pyro4
poetry run pip install "tensorflow==2.21.0" wheel
```

> Commands in this README are written as single lines so they paste into
> PowerShell as well as bash — PowerShell doesn't understand `\` line
> continuations (it uses a backtick), and a wrapped command there fails with
> `Missing expression after unary operator '--'`.

(The version pin keeps the environment consistent with `poetry.lock`.)

`pip check` will keep reporting `inaspeechsegmenter requires
tensorflow[and-cuda]` afterwards. That's cosmetic and permanent on Windows
— the package imports `tensorflow`, not the CUDA extras. Confirm stage 5
actually works instead:

```bash
poetry run python -c "from inaSpeechSegmenter import Segmenter; print('stage 5 ok')"
```

…or skip stage 5 and hand stage 6 the stage 4 manifest directly:

```bash
poetry run python -m src.stage6_language_id --manifest data/manifests/stage4_manifest.jsonl
```

Skipping it means music and noise-only clips reach the corpus that stage 5
would have dropped — fine for a wiring test, not for a real corpus build.

### `ImportError: Lazy import of LazyModule(target=speechbrain.integrations.k2_fsa) failed`

Fixed, but worth knowing about since the error names a package nobody
depends on. SpeechBrain 1.x parks lazy redirect proxies in `sys.modules`
for its optional integrations (k2, spacy, flair, …). They raise
`ImportError` — not `AttributeError` — on *any* attribute access, so even
`hasattr(m, "__file__")` propagates, and any code walking the module table
crashes. `inspect.getmodule` walks it exactly that way, and pyannote's
import calls it: so once stage 6 has loaded SpeechBrain, stage 7 dies in
the same process, though both stages work fine alone.

`src/compat.py` evicts those proxies; stages 6 and 7 both call it around
their imports. If you see this from somewhere else, call
`evict_unloadable_module_proxies()` before the offending import.

### Verify the Google half first

`gdrive` is small and is all stages 0 and 10 need, so you can prove the
entire sheet round-trip — read, download, folder resolution — before
committing to the multi-gigabyte ML download:

```bash
poetry install -E gdrive
poetry run python scripts/setup_google_auth.py
poetry run python -m src.stage0_sheet_intake --limit 1 --dry-run
```

Once that reports a row it *would* process, add the rest.

## Tests

```bash
poetry run pytest
```

Tests use small synthetic manifests rather than real audio, except where a
test is specifically exercising audio-processing logic. Model-backed
stages (4, 6, 7, 9) are tested against fake backends so the suite doesn't
require the optional heavy dependencies or gated model downloads to be
installed.
