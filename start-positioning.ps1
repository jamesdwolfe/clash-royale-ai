param(
    [string]$Profile = "mumu-starter-900x1600",
    [switch]$DryRun,
    [switch]$Practice,
    [string]$PlacementCheckpoint = ""
)

$ErrorActionPreference = "Stop"
# Reuse the champion launcher and its existing authorization and safety checks.
& "$PSScriptRoot\start-champion.ps1" -Profile $Profile -Positioning hybrid `
    -PlacementCheckpoint $PlacementCheckpoint -DryRun:$DryRun -Practice:$Practice
