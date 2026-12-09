param(
    [ValidateRange(200000, 1000000)]
    [int]$Steps = 200000,
    [string]$Profile = "mumu-starter-900x1600",
    [string]$Report = "",
    [string]$Dataset = "",
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
if (-not $Report) {
    $Report = Join-Path $PSScriptRoot "POSITIONING_200K_RESULTS.json"
}
if ((Test-Path $Report) -and -not $Resume) {
    throw "Report already exists. Use a new -Report, or -Resume RUN/latest.pt."
}
$profilePath = Join-Path $PSScriptRoot "workspace/profiles/$Profile/profile.json"
if (-not (Test-Path $profilePath)) {
    throw "Saved profile not found: $profilePath"
}
$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $arguments = @("-u", "-B", "-m", "royale.placement_long_training",
                   "--profile", $profilePath, "--steps", $Steps,
                   "--device", "cuda:0", "--output", $Report)
    if ($Dataset) { $arguments += @("--dataset", $Dataset) }
    if ($Resume) { $arguments += @("--resume", $Resume) }
    Write-Host "Ultimate Champion placement refinement: $Steps optimizer updates, no plateau early stop."
    Write-Host "Expanded training card forms, mirrored histories, regularized residual head and EMA."
    Write-Host "The current autoplay checkpoints stay unchanged. Ctrl+C saves a resumable checkpoint."
    Write-Host "Report: $Report"
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Positioning trainer exited with code $LASTEXITCODE. Inspect the report and latest.pt."
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
