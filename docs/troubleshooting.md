# Troubleshooting

## `ModuleNotFoundError: No module named 'pyparsing'` (or `requests_oauthlib`, `uritemplate`, `httplib2`)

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

## `ImportError: Lazy import of LazyModule(target=speechbrain.integrations.k2_fsa) failed`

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

## Checking Google access before the full install

`gdrive` is small and is all stages 0 and 10 need, so you can prove the
entire sheet round-trip — read, download, folder resolution — before
committing to the multi-gigabyte ML download:

```bash
poetry install -E gdrive
poetry run python scripts/setup_google_auth.py
poetry run python -m src.stage0_sheet_intake --limit 1 --dry-run
```

Once that reports a row it *would* process, add the rest.

## Drive reports `rateLimitExceeded` or `Service Unavailable`

Both are temporary. Requests are retried automatically up to 8 times with growing waits. If a run
still stops, start it again: published videos are skipped.

## `CUDA error: out of memory`

Another process is probably using the GPU; check with `nvidia-smi`. Stage 5 falls back to the CPU by
itself. For the others, lower `workers` or set `device: "cpu"` in the stage's config.
