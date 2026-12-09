param(
    [string]$Report = "",
    [ValidateRange(2, 1000000)]
    [int]$Steps = 500000,
    [ValidateRange(1, 999999)]
    [int]$PilotSteps = 20000,
    [string]$Demonstrations = ""
)

$ErrorActionPreference = "Stop"
if (-not $Report) {
    $Report = Join-Path $PSScriptRoot "TRANSFORMER_75_25_RESULTS.json"
}
if (Test-Path $Report) {
    throw "Report already exists. Use -Report with a new path to preserve previous results."
}
if ($PilotSteps -ge $Steps) {
    throw "PilotSteps must be smaller than the total selected-lineage step cap."
}
$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $arguments = @("-u", "-B", "-m", "royale.transformer_experiments",
                   "--output", $Report, "--steps", $Steps, "--pilot-steps", $PilotSteps)
    if ($Demonstrations) {
        $arguments += @("--demonstrations", $Demonstrations)
    }
    Write-Host "75% Ultimate / 25% Royal winners. 64-event causal Transformer, 4 layers x 256."
    Write-Host "Timing/no-timing pilots, then validation-selected continuation up to $Steps total updates."
    Write-Host "The live champion stays unchanged. Ctrl+C saves and interrupts this trainer."
    if (-not $Demonstrations) {
        Write-Host "Reviewed human demonstrations unavailable: specialization is inactive, not fabricated."
    }
    Write-Host "Report: $Report"
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Transformer training exited with code $LASTEXITCODE. Saved checkpoints remain."
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
