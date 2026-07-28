from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import httpx

from douyin_obsidian.browser import BrowserSession, LoginRequired, SecurityChallenge
from douyin_obsidian.config import AppConfig
from douyin_obsidian.ocr import LocalOcr
from douyin_obsidian.pipeline import run_once
from douyin_obsidian.transcription import LocalTranscriber


def _config() -> AppConfig:
    return AppConfig.load(Path(__file__).resolve().parents[2])


def _validate(config: AppConfig) -> None:
    """Check local prerequisites without opening a Douyin page or browser profile."""
    config.ensure_directories()
    chrome = shutil.which("chrome") or shutil.which("chrome.exe")
    if chrome is None or shutil.which("ffmpeg") is None:
        raise ValueError("Chrome or FFmpeg is unavailable")
    if not (config.models_dir / "whisper").is_dir() or not (config.models_dir / "rapidocr").is_dir():
        raise ValueError("local models have not been prepared")
    from douyin_obsidian.state import StateStore
    StateStore(config.database_path).initialize()
    response = httpx.get(f"{config.ollama_url.rstrip('/')}/api/tags", timeout=3.0, trust_env=False)
    response.raise_for_status()
    names = {str(model.get("name", "")) for model in response.json().get("models", [])}
    if config.ollama_model not in names:
        raise ValueError("configured Ollama model is unavailable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="douyin-obsidian")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("login")
    discover = sub.add_parser("discover"); discover.add_argument("--limit", type=int, default=100)
    run = sub.add_parser("run"); run.add_argument("--limit", type=int, default=20, choices=range(0, 21))
    sub.add_parser("prepare-models")
    sub.add_parser("validate")
    args = parser.parse_args(argv)
    try:
        config = _config()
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
        elif args.command == "prepare-models":
            from faster_whisper import WhisperModel
            from rapidocr import RapidOCR
            WhisperModel("small", device="cpu", compute_type="int8", download_root=str(config.models_dir / "whisper"))
            RapidOCR(params={"Global.model_root_dir": str(config.models_dir / "rapidocr")})
            return 0
        else:
            _validate(config)
            return 0
        return 5 if result.already_running else 0
    except LoginRequired:
        return 2
    except SecurityChallenge:
        return 3
    except (ValueError, OSError, httpx.HTTPError):
        return 4
