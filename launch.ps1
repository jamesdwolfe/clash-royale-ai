$ErrorActionPreference = "Stop"
$previousPath = $env:PYTHONPATH
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
$previousTerm = $env:TERM
$previousColor = $env:COLORTERM
try {
    $env:PYTHONPATH = "$PSScriptRoot;$previousPath"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:TERM = "xterm-256color"
    $env:COLORTERM = "truecolor"
    python -m royale @args
    if ($LASTEXITCODE -ne 0) {
        throw "Oracle exited with code $LASTEXITCODE."
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
    $env:TERM = $previousTerm
    $env:COLORTERM = $previousColor
}
