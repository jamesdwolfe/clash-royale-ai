param(
    [string]$Profile = "mumu-starter-900x1600",
    [switch]$Autoplay,
    [switch]$DryRun,
    [switch]$Practice
)

$ErrorActionPreference = "Stop"
if ($DryRun -and ($Practice -or $Autoplay)) {
    throw "-DryRun cannot be combined with -Autoplay or -Practice."
}
$modelReference = "all/all-bc-20261208-081758-800c88/best.pt"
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
if ($Practice) { $launchArguments += "--practice" }
Write-Host "Ultimate Champion replay policy only. No board model or combined reranking."
Write-Host "Start/Space enables autoplay; Esc/Stop disables it. -DryRun is input-off diagnostics."
& "$PSScriptRoot\launch.ps1" @launchArguments
