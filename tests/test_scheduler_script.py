from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_installer() -> str:
    return (PROJECT_ROOT / "scripts" / "install-task.ps1").read_text(encoding="utf-8")


def executable_script(script: str) -> str:
    """Exclude full-line comments so assertions require executable checks."""
    return "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))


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
    assert "-userid 'system'" not in lowered
    assert "nt authority\\system" not in lowered
    assert "-logontype serviceaccount" not in lowered
    assert "password" not in lowered
    assert "-RunLevel Highest" not in script


def test_installer_uses_the_powershell_interactive_logon_enum() -> None:
    script = executable_script(read_installer())

    principal_call = next(
        line for line in script.splitlines() if "New-ScheduledTaskPrincipal" in line
    )
    assert "-LogonType Interactive " in principal_call
    assert "-LogonType InteractiveToken" not in principal_call


def test_installer_locks_the_action_to_the_resolved_run_script_and_verifies_it() -> None:
    script = read_installer()

    assert "Resolve-Path -LiteralPath" in script
    assert "-NoProfile -ExecutionPolicy Bypass -File" in script
    assert "-WorkingDirectory $projectRoot" in script
    assert "Register-ScheduledTask" in script
    assert "Get-ScheduledTask -TaskName" in script
    assert "StartWhenAvailable" in script


def test_installer_semantically_verifies_all_registered_settings_and_principal() -> None:
    script = executable_script(read_installer())

    for readback_field in (
        r"\$registeredTask\.Settings\.MultipleInstances",
        r"\$registeredTask\.Settings\.RunOnlyIfNetworkAvailable",
        r"\$registeredTask\.Settings\.ExecutionTimeLimit",
        r"\$registeredTask\.Principal\.UserId",
        r"\$registeredTask\.Principal\.LogonType",
        r"\$registeredTask\.Principal\.RunLevel",
    ):
        assert re.search(readback_field, script)

    assert "IgnoreNew" in script
    assert "InteractiveToken" in script
    assert "Limited" in script
    assert "New-TimeSpan -Hours 8" in script
    assert script.count("throw ") >= 7


def test_installer_compares_the_registered_user_by_windows_sid() -> None:
    script = executable_script(read_installer())

    assert "[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value" in script
    assert "Translate([System.Security.Principal.SecurityIdentifier])" in script
    assert "$registeredTask.Principal.UserId -ine $expectedUser" not in script


def test_installer_accepts_powershell_and_xml_interactive_readback_names() -> None:
    script = executable_script(read_installer())

    assert "@('Interactive', 'InteractiveToken', '3')" in script
