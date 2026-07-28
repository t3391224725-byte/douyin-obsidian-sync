from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("setup.ps1", "login.ps1", "run.ps1", "validate.ps1")


@pytest.fixture(params=SCRIPTS)
def script_text(request: pytest.FixtureRequest) -> str:
    return (PROJECT_ROOT / "scripts" / request.param).read_text(encoding="utf-8")


def test_scripts_stop_on_errors_and_resolve_from_script_location(script_text: str) -> None:
    assert "$ErrorActionPreference = 'Stop'" in script_text
    assert "$projectRoot = Split-Path -Parent $PSScriptRoot" in script_text
    assert "$pythonExe = Join-Path $projectRoot '.venv\\Scripts\\python.exe'" in script_text


def test_run_script_uses_project_virtual_environment_and_fixed_limit() -> None:
    script = (PROJECT_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "& $pythonExe -m douyin_obsidian run --limit 20" in script
    assert "exit $LASTEXITCODE" in script


def test_login_script_starts_cli_login_without_credentials() -> None:
    script = (PROJECT_ROOT / "scripts" / "login.ps1").read_text(encoding="utf-8")
    assert "& $pythonExe -m douyin_obsidian login" in script
    assert "username" not in script.lower()
    assert "password" not in script.lower()


def test_setup_script_checks_tools_prepares_models_and_runs_validation() -> None:
    script = (PROJECT_ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8")
    for required in (
        "uv sync --locked --python 3.12",
        "prepare-models",
        "ollama show qwen3:4b-instruct",
        "imageio_ffmpeg",
        "uv run --locked pytest",
        "uv run --locked python -m douyin_obsidian validate",
    ):
        assert required in script


def test_uv_commands_are_locked_against_lockfile_changes() -> None:
    for script_name in SCRIPTS:
        script = (PROJECT_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        for line in script.splitlines():
            command = line.strip()
            if command.startswith("uv sync") or command.startswith("uv run"):
                assert "--locked" in command or "--frozen" in command


def test_scripts_do_not_handle_secrets_or_export_browser_state(script_text: str) -> None:
    lowered = script_text.lower()
    forbidden = ("api key", "api_key", "cookie", "authorization", "export-clixml", "export-csv")
    assert not any(value in lowered for value in forbidden)
