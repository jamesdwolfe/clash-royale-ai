$ErrorActionPreference = "Stop"
# Windows Terminal owns the viewport. Forcing RawUI buffer dimensions can make
# ConPTY report a canvas wider than the visible window and wrap image rows.
& "$PSScriptRoot\start-champion.ps1" -Autoplay
