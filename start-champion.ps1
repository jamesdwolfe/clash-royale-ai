param(
    [string]$Profile = "mumu-starter-900x1600",
    [switch]$Autoplay,
    [switch]$DryRun,
    [switch]$Practice,
    [ValidateSet("profile", "baseline", "shadow", "learned", "hybrid")]
    [string]$Positioning = "profile",
    [string]$PlacementCheckpoint = ""
)

$ErrorActionPreference = "Stop"
if ($DryRun -and ($Practice -or $Autoplay)) {
    throw "-DryRun cannot be combined with -Autoplay or -Practice."
}
$modelReference = "all/all-transformer-20261209-000940-7eac4a/best.pt"
$settingsPath = Join-Path $PSScriptRoot "workspace/policy-settings.json"
if (Test-Path $settingsPath) {
    $policySettings = Get-Content $settingsPath -Raw | ConvertFrom-Json
    if ($policySettings.default_model) {
        $modelReference = [string]$policySettings.default_model
    }
}
if (-not $modelReference.StartsWith("all/")) {
    throw "This launcher only accepts the single replay-policy model."
}
$inputFlag = if ($DryRun) { "--dry-run" } else { "--autoplay" }
$launchArguments = @("monitor", "--instance", "0", "--model", $modelReference,
                     "--profile", $Profile, "--preview", "--preview-mode", "terminal", $inputFlag)
if ($Positioning -ne "profile") {
    $launchArguments += @("--placement-mode", $Positioning)
}
if ($PlacementCheckpoint) {
    $launchArguments += @("--placement-checkpoint", $PlacementCheckpoint)
}
if ($Practice) { $launchArguments += "--practice" }
Write-Host "Ultimate Champion replay policy with optional placement-only specialist."
Write-Host "Positioning: $Positioning. Shadow observes; hybrid changes safe tiles; baseline disables the specialist."
Write-Host "Start/Space enables autoplay; Esc/Stop disables it. -DryRun is input-off diagnostics."
& "$PSScriptRoot\launch.ps1" @launchArguments
