<#
.SYNOPSIS
    Run the full sheet-driven pipeline for a single spreadsheet row.

.DESCRIPTION
    Stage 0 -> 2..9 -> stage 10, stopping at the first failure. This is the
    end-to-end test path: one sheet row in, one folder of clips in Drive out,
    one row per clip in Pre-Processed-<Language>, and that one source row
    ticked.

    Run scripts/verify_sheet.py first if the spreadsheet's columns have been
    edited since the last run -- it's read-only and catches a renamed header
    in seconds, rather than at the end of this script.

    Stops before publishing unless -Publish is given, because stage 10 is the
    only step that writes anywhere permanent (it uploads to Drive and edits
    the sheet). The default run ends with stage 10's dry run, which reports
    the folder it *would* upload into and touches nothing.

    PowerShell has no `&&`, so each step's exit code is checked explicitly --
    otherwise a failure early on would let the rest run against stale
    manifests and bury the real error.

.PARAMETER Row
    Sheet row as 'Tab!N'. Default is a ~5 minute Shakthi TV interview:
    speech-dense and short enough to iterate on. Pick another with
    scripts/verify_env.py's sibling query, or any pending row you like --
    but avoid the 3-4 hour lecture uploads for a first run.

.PARAMETER Publish
    Actually upload the clips to Pre Processed Data/<Language>/<Genre>/ and
    tick preprocess_check on the row. Omit for a rehearsal.

.PARAMETER KeepData
    Don't clear previous run artifacts first. By default the script removes
    data/raw/stage0, data/processed, data/manifests and data/logs so a
    leftover file from an earlier attempt can't be picked up by stage 2's
    directory glob and quietly processed again.

.EXAMPLE
    .\scripts\run_one_row.ps1
    Rehearsal: process the default row, stop before publishing.

.EXAMPLE
    .\scripts\run_one_row.ps1 -Row "YouTube-Sinhala!296" -Publish
    Process that row and publish it.
#>

param(
    [string]$Row = "YouTube-Tamil!1090",
    [switch]$Publish,
    [switch]$KeepData
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Step {
    <#
      Runs one stage and stops the script if it fails -- or if it "succeeds"
      having produced an empty manifest. That second check matters: a stage
      that drops every record still exits 0, and without it the run carries
      on spending model downloads and minutes on stages that have nothing
      to work with, burying the real failure far above.
    #>
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$Manifest,
        [string]$DroppedLog
    )

    Write-Host ""
    Write-Host ("=" * 72) -ForegroundColor DarkGray
    Write-Host "  $Name" -ForegroundColor Cyan
    Write-Host ("=" * 72) -ForegroundColor DarkGray

    # $ErrorActionPreference is relaxed around the native call on purpose.
    # Python logs to stderr, and when this script's output is piped or
    # tee'd, PowerShell 5.1 wraps each stderr line in an ErrorRecord --
    # which under "Stop" kills the run on the first INFO line, before the
    # stage has done anything. Exit codes are what actually matter here,
    # and they're checked explicitly right below.
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & poetry run python @Arguments
    } finally {
        $ErrorActionPreference = $previousPreference
    }

    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "FAILED at: $Name (exit $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "Nothing downstream was run. See the traceback above." -ForegroundColor Red
        exit $LASTEXITCODE
    }

    if ($Manifest) {
        $kept = 0
        if (Test-Path $Manifest) {
            $kept = @(Get-Content $Manifest | Where-Object { $_.Trim() }).Count
        }
        Write-Host "  -> $kept record(s) kept" -ForegroundColor DarkGray

        if ($kept -eq 0) {
            Write-Host ""
            Write-Host "STOPPING: $Name kept nothing, so every later stage would be a no-op." -ForegroundColor Red
            if ($DroppedLog -and (Test-Path $DroppedLog)) {
                Write-Host "Drop reasons ($DroppedLog):" -ForegroundColor Yellow
                Get-Content $DroppedLog | Select-Object -First 5 | ForEach-Object {
                    Write-Host "    $_" -ForegroundColor Yellow
                }
            }
            Write-Host "A music-only or non-speech video legitimately ends up here -- try another row." -ForegroundColor Yellow
            exit 1
        }
    }
}

if (-not $KeepData) {
    Write-Host "Clearing previous run artifacts (pass -KeepData to skip)..." -ForegroundColor DarkGray
    foreach ($dir in @("data/raw/stage0", "data/processed", "data/manifests", "data/logs")) {
        if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    }
}

Invoke-Step "Stage 0  sheet intake  ($Row)" @(
    "-m", "src.stage0_sheet_intake", "--row", $Row, "--limit", "1") `
    -Manifest "data/manifests/stage0_manifest.jsonl" -DroppedLog "data/logs/stage0_dropped.jsonl"

# --upstream-manifest is what carries the row's language and genre past
# stage 2's directory glob. Without it stage 10 has no folder to publish to.
Invoke-Step "Stage 2  sanity + corruption check" @(
    "-m", "src.stage2_sanity",
    "--audio-dir", "data/raw/stage0",
    "--upstream-manifest", "data/manifests/stage0_manifest.jsonl") `
    -Manifest "data/manifests/stage2_manifest.jsonl" -DroppedLog "data/logs/stage2_dropped.jsonl"

Invoke-Step "Stage 3  format + loudness" @("-m", "src.stage3_format_loudness") `
    -Manifest "data/manifests/stage3_manifest.jsonl" -DroppedLog "data/logs/stage3_dropped.jsonl"
Invoke-Step "Stage 4  VAD + segmentation" @("-m", "src.stage4_vad_segment") `
    -Manifest "data/manifests/stage4_manifest.jsonl" -DroppedLog "data/logs/stage4_dropped.jsonl"
Invoke-Step "Stage 5  speech vs music/noise" @("-m", "src.stage5_speech_music") `
    -Manifest "data/manifests/stage5_manifest.jsonl" -DroppedLog "data/logs/stage5_dropped.jsonl"
Invoke-Step "Stage 6  language tagging" @("-m", "src.stage6_language_id") `
    -Manifest "data/manifests/stage6_manifest.jsonl" -DroppedLog "data/logs/stage6_dropped.jsonl"
Invoke-Step "Stage 7  speaker diarization" @("-m", "src.stage7_speaker_diarization") `
    -Manifest "data/manifests/stage7_manifest.jsonl" -DroppedLog "data/logs/stage7_dropped.jsonl"
Invoke-Step "Stage 8  segment-level dedup" @("-m", "src.stage8_dedup_segment") `
    -Manifest "data/manifests/stage8_manifest.jsonl" -DroppedLog "data/logs/stage8_dropped.jsonl"
Invoke-Step "Stage 9  quality tag" @("-m", "src.stage9_quality_tag") `
    -Manifest "data/manifests/stage9_manifest.jsonl" -DroppedLog "data/logs/stage9_dropped.jsonl"

$clips = @(Get-ChildItem "data/processed/stage4" -Filter *.wav -ErrorAction SilentlyContinue)
Write-Host ""
Write-Host "Clips produced: $($clips.Count)  (in data/processed/stage4/)" -ForegroundColor Green
if ($clips.Count -eq 0) {
    Write-Host "No clips survived. Check data/logs/stage*_dropped.jsonl for the reason --" -ForegroundColor Yellow
    Write-Host "a music-only or non-speech video legitimately produces zero clips." -ForegroundColor Yellow
    exit 1
}

Invoke-Step "Stage 10 publish (DRY RUN)" @("-m", "src.stage10_publish", "--dry-run")

if (-not $Publish) {
    Write-Host ""
    Write-Host "Stopped before publishing. Listen to a few clips in data/processed/stage4/," -ForegroundColor Yellow
    Write-Host "then re-run with -Publish to upload them and tick the sheet row:" -ForegroundColor Yellow
    Write-Host "    .\scripts\run_one_row.ps1 -Row `"$Row`" -Publish -KeepData" -ForegroundColor Yellow
    exit 0
}

Invoke-Step "Stage 10 publish (LIVE -- uploads to Drive, edits the sheet)" @(
    "-m", "src.stage10_publish")

$published = @(Get-Content "data/manifests/stage10_manifest.jsonl" | Where-Object { $_.Trim() } |
    ForEach-Object { $_ | ConvertFrom-Json })

Write-Host ""
Write-Host "Done." -ForegroundColor Green
foreach ($video in $published) {
    Write-Host ("  {0} clip(s) uploaded, {1} row(s) written to {2}, source row ticked: {3}" -f `
        $video.clips_uploaded, $video.clip_rows_added, $video.clip_sheet_tab, $video.sheet_updated) -ForegroundColor Green
    Write-Host "  $($video.drive_folder_url)" -ForegroundColor DarkGray
}
Write-Host ""
Write-Host "Check the clip rows in the Pre-Processed tab, then re-run this exact" -ForegroundColor Yellow
Write-Host "command to confirm it resumes rather than duplicating: the second run" -ForegroundColor Yellow
Write-Host "should upload 0 clips and write 0 clip rows." -ForegroundColor Yellow
