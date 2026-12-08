param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("replay", "board")]
    [string]$Track,
    [string]$Report = ""
)

$ErrorActionPreference = "Stop"
if (-not $Report) {
    $Report = Join-Path $PSScriptRoot ("POSITION_" + $Track.ToUpper() + "_RESULTS.json")
}
if (Test-Path $Report) {
    throw "Report already exists. Supply -Report with a new path to preserve previous results."
}
$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $arguments = @("-u", "-B", "-m", "royale.position_experiments", $Track, "--output", $Report)
    if ($Track -eq "replay") {
        $arguments += @("--dataset", "ultimate-winners-20261208-052933-9282ac",
                        "--initialize", "all-bc-20261208-061342-5c4238/best.pt")
    }
    Write-Host "Starting $Track training in this visible terminal. Ctrl+C stops this trainer."
    Write-Host "Report: $Report"
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Training exited with code $LASTEXITCODE. Saved checkpoints have been retained."
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
