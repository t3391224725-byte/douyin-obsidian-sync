from __future__ import annotations

import argparse
import logging
from pathlib import Path

import httpx
import imageio_ffmpeg

from douyin_obsidian.browser import BrowserSession, LoginRequired, SecurityChallenge
from douyin_obsidian.config import AppConfig
from douyin_obsidian.logging_utils import configure_logging
from douyin_obsidian.pipeline import run_once
from douyin_obsidian.models import RunSummary
from douyin_obsidian.ocr import rapidocr_model_params
from douyin_obsidian.summarizer import validate_ollama_url


def _config() -> AppConfig:
    return AppConfig.load(Path(__file__).resolve().parents[2])


def _validate(config: AppConfig) -> None:
    """Check local prerequisites without opening a Douyin page or browser profile."""
    ollama_url = validate_ollama_url(config.ollama_url)
    config.ensure_directories()
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not ffmpeg.is_file():
        raise ValueError("FFmpeg is unavailable")
    from playwright.sync_api import sync_playwright
    playwright = sync_playwright().start()
    try:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            browser.new_page().goto("about:blank")
        finally:
            browser.close()
    finally:
        playwright.stop()
    if not (config.models_dir / "whisper").is_dir():
        raise ValueError("local models have not been prepared")
    rapidocr_model_params(config.models_dir)
    from douyin_obsidian.state import StateStore
    StateStore(config.database_path).initialize()
    with httpx.Client(
        timeout=3.0, trust_env=False, follow_redirects=False
    ) as client:
        response = client.get(f"{ollama_url}/api/tags")
    response.raise_for_status()
    names = {str(model.get("name", "")) for model in response.json().get("models", [])}
    if config.ollama_model not in names:
        raise ValueError("configured Ollama model is unavailable")


def _print_summary(summary: RunSummary) -> None:
    print(
        " ".join(
            f"{name}={getattr(summary, name)}"
            for name in (
                "discovered",
                "newly_registered",
                "claimed",
                "completed",
                "skipped",
                "failed_this_run",
                "pending",
            )
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="douyin-obsidian")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("login")
    discover = sub.add_parser("discover"); discover.add_argument("--limit", type=int, default=100, choices=range(1, 101))
    run = sub.add_parser("run"); run.add_argument("--limit", type=int, default=20, choices=range(0, 21))
    requeue = sub.add_parser("requeue"); requeue.add_argument("video_ids", nargs="+")
    sub.add_parser("prepare-models")
    sub.add_parser("validate")
    args = parser.parse_args(argv)
    try:
        config = _config()
        configure_logging(config.logs_dir, config.log_retention_days)
        if args.command == "login":
            session = BrowserSession.open(config, headless=False)
            try:
                page = session.context.pages[0] if session.context.pages else session.context.new_page()
                page.goto(config.collection_url)
                input("请扫码登录；确认收藏页已显示后按回车关闭。")
            finally:
                session.close()
            return 0
        if args.command == "discover":
            result = run_once(config, discovery_limit=args.limit, process_limit=0)
        elif args.command == "run":
            result = run_once(config, process_limit=args.limit)
        elif args.command == "requeue":
            from douyin_obsidian.state import StateStore

            store = StateStore(config.database_path)
            store.initialize()
            print(f"requeued={store.requeue_completed(args.video_ids)}")
            return 0
        elif args.command == "prepare-models":
            from faster_whisper import WhisperModel
            from rapidocr import RapidOCR
            WhisperModel("small", device="cpu", compute_type="int8", download_root=str(config.models_dir / "whisper"))
            RapidOCR(params={"Global.model_root_dir": str(config.models_dir / "rapidocr")})
            rapidocr_model_params(config.models_dir)
            return 0
        else:
            _validate(config)
            return 0
        if result.already_running:
            return 5
        _print_summary(result)
        return 0
    except LoginRequired:
        return 2
    except SecurityChallenge:
        return 3
    except (ValueError, OSError, httpx.HTTPError):
        return 4
    except Exception as error:
        logging.getLogger("douyin_obsidian").error("stage=cli status=validation_failed error_type=%s", type(error).__name__)
        print(f"validation failed: {type(error).__name__}", file=__import__("sys").stderr)
        return 4
