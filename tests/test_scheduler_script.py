from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_installer() -> str:
    return (PROJECT_ROOT / "scripts" / "install-task.ps1").read_text(encoding="utf-8")


def test_installer_declares_the_required_daily_catch_up_task_contract() -> None:
    script = read_installer()

    for required in (
        "抖音收藏到Obsidian",
        "New-ScheduledTaskTrigger -Daily -At '22:30'",
        "-StartWhenAvailable",
        "IgnoreNew",
        "New-ScheduledTaskPrincipal",
        "InteractiveToken",
        "Join-Path $PSScriptRoot 'run.ps1'",
    ):
        assert required in script


def test_installer_uses_a_limited_interactive_current_user_without_secrets() -> None:
    script = read_installer()
    lowered = script.lower()

    assert "$env:USERDOMAIN\\$env:USERNAME" in script
    assert "-RunLevel Limited" in script
    assert "system" not in lowered
    assert "password" not in lowered
    assert "-RunLevel Highest" not in script


def test_installer_locks_the_action_to_the_resolved_run_script_and_verifies_it() -> None:
    script = read_installer()

    assert "Resolve-Path -LiteralPath" in script
    assert "-NoProfile -ExecutionPolicy Bypass -File" in script
    assert "-WorkingDirectory $projectRoot" in script
    assert "Register-ScheduledTask" in script
    assert "Get-ScheduledTask -TaskName" in script
    assert "StartWhenAvailable" in script
