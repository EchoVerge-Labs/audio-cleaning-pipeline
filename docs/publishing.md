# Publishing and the tracking sheet

How a sheet-driven run takes work from the spreadsheet and writes the results back.
Settings are in `configs/stage0.yaml` and `configs/stage10.yaml`.

## The loop

`Data-Pipeline` scrapes YouTube and appends one row per uploaded raw file
to the [tracking spreadsheet](https://docs.google.com/spreadsheets/d/1laVwuZHN3V8FcPX_6s3bo9lRAy34wnU0vyxuw9MzukM/edit),
leaving `preprocess_check` blank. This pipeline picks those rows up:

```
sheet row (preprocess_check blank)
  └─ stage 0  download the raw file named by source_url,
              read its language + genre off the row
      └─ stages 2-9  clean, segment, tag
          └─ stage 10  upload the clips to
                       Pre Processed Data/<Language>/<Genre>/<video>_<short id>/
                       append one Pre-Processed-<Language> row per clip
                       tick the video's preprocess_check
```

## What gets written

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

## How columns and folders are matched

Columns are matched **by header name**, case- and punctuation-insensitively
(`Preprocess Check` finds `preprocess_check`), so inserting or renaming
columns doesn't silently write into the wrong field. Genre folders in Drive
are matched the same lenient way (`news` finds `News`). A row whose
language, genre, or `source_url` can't be resolved is dropped with a reason
into `data/logs/stage0_dropped.jsonl` **before** anything is downloaded —
never guessed at, since a wrong guess files audio into the wrong corpus.

Stage 10 never adds a tab or column to the spreadsheet, and does not create language or genre
folders by default. An unknown genre is far more often a typo than a new category.

## Drive folders

Each video gets its own folder, named `<date>_<title>_<channel>_<short id>`. The short id is the
first 8 characters of the video's Drive file id. It keeps two videos with the same title from
sharing a folder. A `clips.jsonl` file with the full metadata of every clip sits next to the audio.

## Safe reruns

- Clips already in the Drive folder are not uploaded again, and clips already in the sheet do not
  get a second row.
- A video is ticked only after every clip has been uploaded and has its row. If anything fails, the
  video stays pending and the next run retries it.
- Temporary Drive and Sheets errors, such as rate limits, are retried automatically.
