$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'

function Assert-LastExitCode {
    param([string]$Operation)

    if ($LASTEXITCODE -ne 0) {
        throw "$Operation failed with exit code $LASTEXITCODE."
    }
}

Set-Location -LiteralPath $projectRoot
Get-Command uv -ErrorAction Stop | Out-Null
Get-Command ollama -ErrorAction Stop | Out-Null

$chromeExe = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
if (-not (Test-Path -LiteralPath $chromeExe -PathType Leaf)) {
    throw "Google Chrome was not found at $chromeExe."
}

uv sync --locked --python 3.12
Assert-LastExitCode 'uv sync'

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Project Python executable was not created: $pythonExe"
}

ollama show qwen3:4b-instruct
Assert-LastExitCode 'Ollama model check'

& $pythonExe -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
Assert-LastExitCode 'FFmpeg resolution'

& $pythonExe -m douyin_obsidian prepare-models
Assert-LastExitCode 'Local model preparation'

uv run --locked pytest -v
Assert-LastExitCode 'Test suite'

uv run --locked python -m douyin_obsidian validate
Assert-LastExitCode 'CLI validation'
