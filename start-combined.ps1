param(
    [ValidateSet("shadow", "combined")]
    [string]$Mode = "shadow",
    [string]$Profile = "mumu-starter-900x1600",
    [string]$Selection = "ANYDECK_MODEL_SELECTION.json",
    [switch]$Autoplay
)

$ErrorActionPreference = "Stop"
# Compatibility entry point for the retired experiment. Never load a second policy.
Write-Host "Combined mode has been retired. Starting the Ultimate Champion replay policy only."
& "$PSScriptRoot\start-champion.ps1" -Profile $Profile -Autoplay:$Autoplay
