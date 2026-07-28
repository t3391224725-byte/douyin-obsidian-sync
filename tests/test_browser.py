from pathlib import Path
from types import SimpleNamespace

import pytest

from douyin_obsidian.browser import (
    BrowserSession,
    LoginRequired,
    SecurityChallenge,
    require_logged_in,
)


class FakeLocator:
    def __init__(self, body_text: str) -> None:
        self.body_text = body_text
        self.timeouts: list[int] = []

    def inner_text(self, *, timeout: int) -> str:
        self.timeouts.append(timeout)
        return self.body_text


class FakePage:
    def __init__(self, body_text: str, url: str = "https://www.douyin.com/user/self") -> None:
        self.body_text = body_text
        self.url = url
        self.locator_calls: list[str] = []
        self.body_locator = FakeLocator(body_text)

    def locator(self, selector: str) -> FakeLocator:
        self.locator_calls.append(selector)
        return self.body_locator


class FakeContext:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def close(self) -> None:
        self.calls.append("context.close")


class FakePlaywright:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def stop(self) -> None:
        self.calls.append("playwright.stop")


class FakeChromium:
    def __init__(self, context: FakeContext) -> None:
        self.context = context
        self.kwargs: dict[str, object] | None = None

    def launch_persistent_context(self, **kwargs: object) -> FakeContext:
        self.kwargs = kwargs
        return self.context


class FakePlaywrightManager:
    def __init__(self, playwright: FakePlaywright) -> None:
        self.playwright = playwright

    def start(self) -> FakePlaywright:
        return self.playwright


def test_browser_session_closes_context_before_stopping_playwright() -> None:
    calls: list[str] = []
    session = BrowserSession(FakePlaywright(calls), FakeContext(calls))

    with session:
        pass

    assert calls == ["context.close", "playwright.stop"]


def test_browser_session_open_uses_the_dedicated_chrome_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    playwright = FakePlaywright(calls)
    context = FakeContext(calls)
    playwright.chromium = FakeChromium(context)
    manager = FakePlaywrightManager(playwright)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: manager)
    config = SimpleNamespace(chrome_profile=Path("C:/runtime/data/chrome-profile"))

    session = BrowserSession.open(config, headless=True)

    assert session.context is context
    assert playwright.chromium.kwargs == {
        "user_data_dir": "C:\\runtime\\data\\chrome-profile",
        "channel": "chrome",
        "headless": True,
        "viewport": {"width": 1440, "height": 1000},
        "locale": "zh-CN",
        "args": ["--disable-notifications"],
    }


def test_require_logged_in_raises_for_qr_login_page() -> None:
    page = FakePage("请扫码登录")

    with pytest.raises(LoginRequired):
        require_logged_in(page)

    assert page.locator_calls == ["body"]
    assert page.body_locator.timeouts == [10_000]


def test_require_logged_in_raises_for_security_challenge() -> None:
    page = FakePage("请完成验证码")

    with pytest.raises(SecurityChallenge):
        require_logged_in(page)


def test_require_logged_in_accepts_a_normal_collection_page() -> None:
    page = FakePage("我的收藏")

    require_logged_in(page)

    assert page.locator_calls == ["body"]
    assert page.body_locator.timeouts == [10_000]
