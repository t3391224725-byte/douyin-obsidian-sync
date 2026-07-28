from douyin_obsidian.cli import main
from douyin_obsidian.browser import LoginRequired, SecurityChallenge
from douyin_obsidian.models import RunSummary


def test_run_success_returns_zero(monkeypatch):
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: RunSummary())
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: object())
    assert main(["run"]) == 0


def test_run_maps_login_challenge_and_lock_exit_codes(monkeypatch):
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: object())
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: (_ for _ in ()).throw(LoginRequired()))
    assert main(["run"]) == 2
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: (_ for _ in ()).throw(SecurityChallenge()))
    assert main(["run"]) == 3
    monkeypatch.setattr("douyin_obsidian.cli.run_once", lambda *args, **kwargs: RunSummary(already_running=True))
    assert main(["run"]) == 5
