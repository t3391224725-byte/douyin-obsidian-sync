$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Project Python executable was not found: $pythonExe"
}

Set-Location -LiteralPath $projectRoot
& $pythonExe -m douyin_obsidian run --limit 20
exit $LASTEXITCODE
