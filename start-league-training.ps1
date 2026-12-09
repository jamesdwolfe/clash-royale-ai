param(
    [string]$Report = "",
    [ValidateRange(1, 1000000)]
    [int]$Steps = 50000
)

$ErrorActionPreference = "Stop"
if (-not $Report) {
    $Report = Join-Path $PSScriptRoot "LEAGUE_70_30_RESULTS.json"
}
if (Test-Path $Report) {
    throw "Report already exists. Use -Report with a new path to preserve previous results."
}
$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    Write-Host "70% Ultimate / 30% Royal Champion winners; three matched seed pairs."
    Write-Host "The mixed candidate runs first. The live model stays unchanged."
    Write-Host "Progress and validation are visible here. Ctrl+C stops; best checkpoints remain."
    Write-Host "Report: $Report"
    & python -u -B -m royale.league_experiments --output $Report --steps $Steps
    if ($LASTEXITCODE -ne 0) {
        throw "Training exited with code $LASTEXITCODE. Saved checkpoints have been retained."
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
