from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

from douyin_obsidian.config import AppConfig


class LoginRequired(RuntimeError):
    """Raised when the dedicated browser profile is not logged into Douyin."""


class SecurityChallenge(RuntimeError):
    """Raised when Douyin requires a manual security verification."""


@dataclass
class BrowserSession:
    playwright: Any
    context: Any

    @classmethod
    def open(cls, config: AppConfig, headless: bool) -> Self:
        from playwright.sync_api import sync_playwright

        playwright = sync_playwright().start()
        try:
            context = playwright.chromium.launch_persistent_context(
                user_data_dir=str(config.chrome_profile),
                channel="chrome",
                headless=headless,
                viewport={"width": 1440, "height": 1000},
                locale="zh-CN",
                args=["--disable-notifications"],
            )
        except Exception:
            playwright.stop()
            raise
        return cls(playwright=playwright, context=context)

    def close(self) -> None:
        try:
            self.context.close()
        finally:
            self.playwright.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


def require_logged_in(page: Any) -> None:
    body_text = page.locator("body").inner_text(timeout=10_000)
    if any(message in body_text for message in ("验证码", "安全验证", "操作频繁")):
        raise SecurityChallenge("Douyin requires manual security verification")
    if "扫码登录" in body_text or "login" in page.url.lower():
        raise LoginRequired("Douyin login is required")
