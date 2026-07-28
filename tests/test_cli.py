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


def test_run_prints_accurate_summary_including_pending(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        "douyin_obsidian.cli.run_once",
        lambda *args, **kwargs: RunSummary(
            discovered=100,
            newly_registered=3,
            claimed=2,
            completed=1,
            skipped=0,
            failed_this_run=1,
            pending=42,
        ),
    )
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: fake_config(tmp_path))
    assert main(["run", "--limit", "2"]) == 0
    assert capsys.readouterr().out.strip() == (
        "discovered=100 newly_registered=3 claimed=2 completed=1 "
        "skipped=0 failed_this_run=1 pending=42"
    )


def test_regenerate_cli_uses_exact_locked_pipeline(monkeypatch, tmp_path, capsys):
    calls: list[list[str]] = []
    config = fake_config(tmp_path)
    monkeypatch.setattr("douyin_obsidian.cli.AppConfig.load", lambda _: config)
    monkeypatch.setattr(
        "douyin_obsidian.cli.run_selected",
        lambda cfg, ids: calls.append(ids)
        or RunSummary(claimed=2, completed=2, pending=7),
    )

    assert main(["regenerate", "123", "456"]) == 0
    assert calls == [["123", "456"]]
    assert "claimed=2" in capsys.readouterr().out


def test_validate_rejects_nonloopback_ollama_before_http_request(monkeypatch, tmp_path):
    from douyin_obsidian.cli import _validate

    config = fake_config(tmp_path)
    config.ensure_directories = lambda: None
    config.models_dir = tmp_path / "models"
    config.database_path = tmp_path / "state.db"
    config.ollama_url = "http://example.test:11434"
    config.ollama_model = "qwen3:4b-instruct"
    requested = False

    def forbidden(*args, **kwargs):
        nonlocal requested
        requested = True
        raise AssertionError("HTTP must not be attempted")

    monkeypatch.setattr("douyin_obsidian.cli.httpx.get", forbidden)
    monkeypatch.setattr("douyin_obsidian.cli.imageio_ffmpeg.get_ffmpeg_exe", lambda: __file__)
    with pytest.raises(ValueError, match="loopback"):
        _validate(config)
    assert not requested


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
