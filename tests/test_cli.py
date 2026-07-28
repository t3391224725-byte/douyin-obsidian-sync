from douyin_obsidian.cli import main
from douyin_obsidian.browser import LoginRequired, SecurityChallenge
from douyin_obsidian.models import RunSummary
import pytest
from types import SimpleNamespace


def fake_config(tmp_path):
    return SimpleNamespace(logs_dir=tmp_path / "logs", log_retention_days=2)


def test_run_success_returns_zero(monkeypatch, tmp_path):
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: RunSummary())
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: fake_config(tmp_path))
    assert main(["run"]) == 0


def test_run_maps_login_challenge_and_lock_exit_codes(monkeypatch, tmp_path):
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: fake_config(tmp_path))
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: (_ for _ in ()).throw(LoginRequired()))
    assert main(["run"]) == 2
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: (_ for _ in ()).throw(SecurityChallenge()))
    assert main(["run"]) == 3
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: RunSummary(already_running=True))
    assert main(["run"]) == 5


def test_cli_rejects_discovery_limit_above_one_hundred():
    with pytest.raises(SystemExit) as error:
        main(["discover", "--limit", "101"])
    assert error.value.code == 2


def test_cli_sanitizes_unexpected_failure(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: fake_config(tmp_path))
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Cookie: abc https://example.test?q=secret")))
    assert main(["run"]) == 4
    captured = capsys.readouterr()
    assert "abc" not in captured.err and "example.test" not in captured.err
