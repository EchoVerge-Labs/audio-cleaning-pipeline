<div align="center">

# Audio cleaning pipeline

**Turns scraped Sinhala and Tamil audio into a clean, tagged speech corpus.**<br>
Short, normalized, deduplicated clips for self-supervised speech pretraining. No transcripts, no labels.

[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-3776AB?logo=python&logoColor=white)](docs/setup.md#prerequisites)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20·%20CUDA%2013.0-EE4C2C?logo=pytorch&logoColor=white)](docs/setup.md#gpu-and-cpu)
[![Poetry](https://img.shields.io/badge/packaging-Poetry-60A5FA?logo=poetry&logoColor=white)](docs/setup.md#install)
[![App](https://img.shields.io/badge/app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](docs/running.md#streamlit-app)
[![Orchestration](https://img.shields.io/badge/orchestration-Dagster-4F43DD)](docs/running.md#dagster)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Pipeline](#pipeline) · [Quick start](#quick-start) · [Usage](#usage) · [Output](#output) · [Repository layout](#repository-layout) · [Documentation](docs/README.md) · [Limitations](#limitations) · [License](#license)

</div>

---

Audio scraped from YouTube is a poor training set as it stands: files repeat, volume varies,
and music, silence and other languages are mixed in with the speech. This pipeline cleans it in
small, separate stages, and publishes the result to Google Drive with one row per clip in a
tracking spreadsheet.

- **Tag, don't drop.** Code-mixing, overlapping speakers and audio quality are recorded on the
  clip, not used to reject it. Only corrupt, duplicate, non-speech or clearly off-target audio
  is removed.
- **Nothing disappears silently.** Every dropped file is logged with its stage and reason.
- **Every stage stands alone.** Each one reads a manifest and writes a new one, so any stage can
  be tuned and rerun without repeating the ones before it.
- **The spreadsheet is the queue.** A video is ticked only after all its clips are published, so
  an interrupted run picks up where it stopped.

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.png">
  <img alt="Pipeline diagram. A tracking sheet (stage 0), a Drive folder (stage 1) or a zip of audio goes through sanity check, format and loudness, and segmentation (stages 2 to 4), then speech check, language, speakers, clip dedup and quality (stages 5 to 9). After a manual spot-check, stage 10 publishes tracking sheet runs to Google Drive and the spreadsheet." src="docs/assets/pipeline-light.png">
</picture>

<sub>**Orange** removes audio · **green** adds tags · **grey** changes the audio · **purple** is done by a person · **blue** is input and output</sub>

| | Stage | Tool | What it does |
|---|---|---|---|
| **0** | Sheet intake | Google Sheets, Drive | Downloads every pending row and records its language and genre |
| **1** | Video dedup | title and channel hash | Skips re-uploads before any audio is processed |
| **2** | Sanity check | soundfile | Drops corrupt, empty and silent files |
| **3** | Format and loudness | ffmpeg, pyloudnorm | Converts to 16 kHz mono WAV at −23 LUFS |
| **4** | Segmentation | Silero VAD | Cuts speech into clips at natural pauses, aiming for 10 to 20 s |
| **5** | Speech check | inaSpeechSegmenter | Drops clips that are less than half speech; measures music, noise and speaker gender |
| **6** | Language | VoxLingua107 | Tags the main language and code-mixing; flags doubtful clips, drops only clearly off-target ones |
| **7** | Speakers | pyannote-audio | Counts speakers and flags overlapping speech |
| **8** | Clip dedup | spectral fingerprint | Drops clips repeated within a channel, such as intros and jingles |
| **9** | Quality | DNSMOS | Scores audio quality for later filtering or weighting |
| **10** | Publish | Google Drive, Sheets | Uploads the clips, adds one row per clip, then ticks the video |

Stages 0 and 1 are alternative starting points. Drive-folder and zip runs stop after stage 9,
because a clip's language and genre come only from its row in the sheet.
[How each stage decides →](docs/pipeline.md)

**WorldSpeech import.** A separate, shorter path brings in Sri Lankan parliamentary speech from the
[WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech) dataset, using the same models
and publishing step. [Details →](docs/worldspeech.md)

## Quick start

You need Python 3.11 or 3.12, [Poetry](https://python-poetry.org/), and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/EchoVerge-Labs/audio-cleaning-pipeline.git
cd audio-cleaning-pipeline
poetry install --all-extras

poetry run python scripts/verify_env.py           # do all stages import?
poetry run python scripts/setup_google_auth.py    # one-time Google sign-in
scripts/run_app.sh                                # opens on http://localhost:8501
```

The Google sign-in needs an OAuth client file, and stage 7 needs a Hugging Face token for its
gated models. **[docs/setup.md](docs/setup.md)** covers both, along with CPU-only and Windows
installs.

## Usage

| | Best for | Start with |
|---|---|---|
| **[Streamlit app](docs/running.md#streamlit-app)** | Running a batch and watching each stage | `scripts/run_app.sh` |
| **[Command line](docs/running.md#one-video-end-to-end)** | Running or tuning one stage | `poetry run python -m src.stage4_vad_segment` |
| **[Dagster](docs/running.md#dagster)** | Working through the whole sheet unattended | `poetry run dagster dev` |

All three call the same stage code. Start with a single video, and listen to some clips before you
publish.

> [!IMPORTANT]
> Keep the browser tab open while the Streamlit app is running a batch. If you close it, the run
> stops when the current stage finishes.

## Output

Published clips are 16 kHz mono WAV files, grouped by language, genre and source video:

```
Pre Processed Data/
└── Tamil/
    └── education/
        └── <date>_<title>_<channel>_<short id>/
            ├── <video id>_000.wav
            ├── <video id>_001.wav
            └── clips.jsonl          # full metadata for every clip in the folder
```

Each clip carries these fields, among others:

| Field | Meaning |
|---|---|
| `source_video_id`, `channel`, `license` | Where the clip came from |
| `matrix_language` | Main language, `si` or `ta` |
| `code_mix`, `embedded_languages` | Whether other languages are mixed in, and which |
| `langid_status` | `confident`, or `review` if the language model was unsure |
| `overlap_flag`, `speaker_count` | Overlapping speech and number of speakers |
| `quality_score` | Overall DNSMOS score |
| `duration_s` | Clip length in seconds |

[Sheet columns and publishing rules →](docs/publishing.md)

## Repository layout

```
.
├── app/                     # Streamlit app: YouTube pipeline and WorldSpeech import
├── configs/                 # one YAML file per stage: thresholds, paths, models
├── src/
│   ├── stage0_sheet_intake/ … stage10_publish/   # one package per stage
│   ├── worldspeech/         #   WorldSpeech import
│   ├── integrations/        #   Google Drive and Sheets clients
│   ├── orchestration/       #   Dagster jobs
│   └── device.py            #   GPU / CPU selection
├── scripts/                 # setup, environment checks, app launcher
├── tests/                   # fast tests on small synthetic data
├── docs/                    # detailed documentation and diagrams
├── CLAUDE.md                # design rules for contributors and coding agents
└── LICENSE
```

Audio, manifests and logs are written to `data/`, and credentials live in `secrets/`. Neither is
committed.

## Documentation

| | |
|---|---|
| [Setup](docs/setup.md) | Installation, GPU and CPU, Google and Hugging Face credentials |
| [Pipeline](docs/pipeline.md) | What each stage does, what it drops, and why |
| [Running](docs/running.md) | Single-video walkthrough, the app, Dagster batches, run times |
| [Publishing](docs/publishing.md) | The tracking sheet, how clip rows are filled, Drive folders |
| [WorldSpeech](docs/worldspeech.md) | Importing parliamentary speech |
| [Troubleshooting](docs/troubleshooting.md) | Windows installs, missing modules, known errors |

## Development

```bash
poetry run pytest
```

Tests use fake models, so they need no GPU, credentials or downloads. Read
[CLAUDE.md](CLAUDE.md) before changing a stage: it sets out the rules the pipeline depends on,
such as never turning a tagging stage into a filter.

## Limitations

- **Language detection is weak on Sinhala** and confuses Tamil with related languages such as
  Malayalam and Kannada. The pipeline therefore trusts the sheet's language, and flags doubtful
  clips instead of dropping them.
- **Speaker gender is unvalidated here.** The model was trained on French broadcast speech and has
  not been checked on Sinhala or Tamil.
- **Clip dedup finds near-identical clips only.** The same passage cut at different points can
  still appear twice.
- **The spot-check is manual.** Nothing stops a batch from being published without it.

## License

The code in this repository is released under the [MIT License](LICENSE).

The license does not cover the audio or the models, which keep their own terms. YouTube audio
belongs to its creators and is not redistributed here. WorldSpeech is released under CC BY-NC 4.0,
which does not allow commercial use.
