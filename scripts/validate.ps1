$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'

function Assert-LastExitCode {
    param([string]$Operation)

    if ($LASTEXITCODE -ne 0) {
        throw "$Operation failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Project Python executable was not found: $pythonExe"
}

Set-Location -LiteralPath $projectRoot
& $pythonExe -m douyin_obsidian validate
Assert-LastExitCode 'CLI validation'

uv run --locked pytest -q
Assert-LastExitCode 'Test suite'
