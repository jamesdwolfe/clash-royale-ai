param(
    [int]$Steps = 100000,
    [string]$Report = "ANYDECK_BOARD_RESULTS.json",
    [string]$Profile = "mumu-starter-900x1600"
)

$ErrorActionPreference = "Stop"
$output = Join-Path $PSScriptRoot $Report
if (Test-Path $output) {
    throw "Training report already exists. Choose a new -Report to preserve previous results."
}
$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    Write-Host "Any-deck board training: synthetic tactical lessons, not real-game wins."
    Write-Host "Progress stays in this terminal. Ctrl+C interrupts while retaining saved best weights."
    python -u -B -m royale.anydeck_training --initialize competitive-20261208-081355-b8f605/best.pt --profile $Profile --steps $Steps --device cuda:0 --output $output --replay all-bc-20261208-081758-800c88/best.pt
    if ($LASTEXITCODE -ne 0) {
        throw "Any-deck training exited with code $LASTEXITCODE."
    }
} finally {
    $env:PYTHONPATH = $previousPath
}
