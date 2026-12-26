# Setup

## Prerequisites

- Python 3.11 or 3.12 (pinned via `requires-python` so Poetry can resolve a
  Dagster version compatible with the whole dependency set)
- [Poetry](https://python-poetry.org/) for dependency management
- `ffmpeg` on `PATH` (stage 3 shells out to it for format conversion/resampling)

## Install

Clone the repo and install everything: all stages, Google access, the app, Dagster and the test
tools.

```bash
poetry install --all-extras
```

Poetry creates and manages its own virtualenv; run commands inside it with `poetry run <cmd>`.
`poetry.lock` pins every version.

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
poetry install --extras "worldspeech"         # + WorldSpeech dataset reader
```

Stage 8 (segment-level dedup) needs no extra — its spectral fingerprint is
plain numpy over the already-core `soundfile`/`numpy` dependencies.

Check the result with `poetry run python scripts/verify_env.py`, which imports what each stage
really needs.

## GPU and CPU

PyTorch is pinned to the CUDA 13.0 build (`cu130`) in `pyproject.toml`. Stages 4, 6 and 7 use a GPU
when there is one: `device: "auto"` in their configs picks CUDA, then Apple MPS, then CPU. Set it to
`"cpu"` or `"cuda:1"` to choose yourself.

- **Stage 5** runs its networks on the GPU when `use_torch_gpu: true` in `configs/stage5.yaml`, and
  falls back to the CPU otherwise.
- **Stage 9** needs the CUDA libraries on the loader path. `scripts/run_app.sh` handles that; from a
  terminal, run `source scripts/gpu_env.sh` first. Without it, scoring falls back to the CPU.
- **No NVIDIA GPU:** change the `pytorch-cuda` source URL in `pyproject.toml` to
  `https://download.pytorch.org/whl/cpu`, then run `poetry lock` and install again.

Stages 4, 5, 6 and 9 each start 5 worker processes, and every worker loads its own copy of the
model. If memory runs short, for example because another job is using the GPU, add `workers: 2` to
that stage's config.

## Credentials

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

## Data versioning

Final corpus + metadata are tracked with [DVC](https://dvc.org), remote is
[DagsHub](https://dagshub.com). Once a DagsHub remote is configured for
this repo:

```bash
dvc pull   # fetch tracked data
dvc push   # push newly produced corpus/metadata
```
