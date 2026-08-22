# audio-cleaning-pipeline

Cleans scraped YouTube audio (Sinhala + Tamil) into a versioned corpus for
self-supervised speech pretraining. Output is bulk unlabeled audio only —
no transcripts, no labels.

See [CLAUDE.md](CLAUDE.md) for the full pipeline design (stage order,
per-clip metadata schema, and the "tag, don't drop" conventions).

## Pipeline stages

| # | Stage | Module | What it does |
|---|-------|--------|---------------|
| 1 | Video-level dedup | `src/stage1_dedup_video` | Drop reuploads via id/title/channel hash, before any per-file audio processing |
| 2 | Sanity + corruption check | `src/stage2_sanity` | Drop corrupt or dead-silent files |
| 3 | Format + loudness | `src/stage3_format_loudness` | Normalize to a consistent LUFS target |
| 4 | VAD + segmentation | `src/stage4_vad_segment` | Silero VAD, bound clips to 1–20s |
| 5 | Speech vs music/noise | `src/stage5_speech_music` | Drop music/noise-only segments |
| 6 | Language tagging | `src/stage6_language_id` | VoxLingua107 — tags `matrix_language`/`code_mix`, doesn't filter code-mixed speech |
| 7 | Speaker diarization | `src/stage7_speaker_diarization` | pyannote-audio — tags `overlap_flag`, doesn't filter |
| 8 | Segment-level dedup | `src/stage8_dedup_segment` | Spectral-fingerprint dedup, grouped by channel — catches reused jingles/intros stage 1 can't |
| 9 | Quality tag | `src/stage9_quality_tag` | DNSMOS (`speechmos`) — tags `quality_score`, doesn't filter |
| 10 | Manual spot-check | manual | ~20 random clips per source before promotion |

Each stage is a standalone, pure function over a manifest (jsonl) and can
be run independently — see [Running a stage directly](#running-a-stage-directly).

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

**Stage 1 — Google Drive access:**
1. Create an OAuth "installed app" client in Google Cloud Console and
   download its client secret JSON.
2. Save it to `secrets/drive_client_secret.json` (path configurable via
   `credentials_path` in `configs/stage1.yaml`).
3. First run opens a browser consent flow and caches the resulting token
   to `secrets/drive_token.json` (`token_path` in the same config) —
   subsequent runs are non-interactive.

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

There are three ways to run stages 1–9, all calling the exact same
`load_config()`/`process()` functions underneath — pick whichever fits
what you're doing:

### Dagster (orchestration, run history, per-asset observability)

`src/orchestration/` wraps each of stages 1–9 as a Dagster
[software-defined asset](https://docs.dagster.io/concepts/assets/software-defined-assets),
chained in pipeline order (`stage1_video_dedup → ... →
stage9_quality_tag`). It's a thin wrapper — every asset just loads
that stage's `configs/stageN.yaml` and calls its existing `process()`;
no stage logic, config schema, or "tag don't drop" behavior changes.

```bash
poetry run dagster dev
```

Opens the Dagster UI at `localhost:3000`, where you can materialize the
whole `audio_cleaning_pipeline_job` or individual assets and inspect
per-stage run logs/metadata (kept counts, dropped counts, etc.). To run
headlessly instead:

```bash
poetry run dagster asset materialize -m src.orchestration.definitions --select "*"
```

### Frontend

The Streamlit app also orchestrates stages 1–9 end to end (Google Drive
folder or a zip upload as input, with per-stage rerun/refresh), scoping
each run's manifests/logs/output under `data/runs/<run_id>/` instead of
the shared `configs/*.yaml` paths Dagster and the CLI use:

```bash
poetry run streamlit run app/streamlit_app.py
```

### Running a stage directly

Every stage is runnable standalone against its own config and manifest:

```bash
poetry run python -m src.stage4_vad_segment --config configs/stage4.yaml
```

Each stage reads its input manifest, writes an output manifest, and logs
anything it drops to `data/logs/dropped.jsonl` with a `stage` and `reason`
field. Config values (thresholds, paths, model checkpoints) live in
`configs/*.yaml` — never hardcode them in stage code.

## Tests

```bash
poetry run pytest
```

Tests use small synthetic manifests rather than real audio, except where a
test is specifically exercising audio-processing logic. Model-backed
stages (4, 6, 7, 9) are tested against fake backends so the suite doesn't
require the optional heavy dependencies or gated model downloads to be
installed.
