from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
import pytest

from douyin_obsidian.collector import collect_recent, extract_video_id, parse_anchor_rows


def test_extract_video_id_accepts_only_normal_video_urls() -> None:
    assert extract_video_id("https://www.douyin.com/video/123456") == "123456"
    assert extract_video_id("https://www.douyin.com/note/123456") is None
    assert extract_video_id("javascript:void(0)") is None


def test_extract_video_id_rejects_a_non_numeric_suffix() -> None:
    assert extract_video_id("https://www.douyin.com/video/123abc") is None


def test_parse_anchor_rows_deduplicates_and_preserves_page_order() -> None:
    rows = [
        {"href": "https://www.douyin.com/video/2", "text": "第二条", "aria": ""},
        {"href": "https://www.douyin.com/video/1", "text": "", "aria": "第一条"},
        {"href": "https://www.douyin.com/video/2", "text": "重复", "aria": ""},
        {"href": "https://www.douyin.com/note/9", "text": "图文", "aria": ""},
    ]

    items = parse_anchor_rows(rows)

    assert [(item.video_id, item.title) for item in items] == [
        ("2", "第二条"),
        ("1", "第一条"),
    ]


def test_parse_anchor_rows_uses_normalized_aria_when_text_is_whitespace() -> None:
    items = parse_anchor_rows(
        [{"href": "https://www.douyin.com/video/3", "text": "  \n", "aria": " 第三条 "}]
    )

    assert items[0].title == "第三条"


class FakeBodyLocator:
    def inner_text(self, *, timeout: int) -> str:
        assert timeout == 10_000
        return "我的收藏"


class FakeFavoritesTab:
    def __init__(self, page: "FakeCollectionPage") -> None:
        self.page = page

    def click(self) -> None:
        self.page.tab_clicks += 1
        self.page.favorites_active = True


class FakeScrollContainer:
    def __init__(self, page: "FakeCollectionPage") -> None:
        self.page = page

    def evaluate(self, script: str) -> None:
        assert "scrollTop" in script
        assert "scrollHeight" in script
        self.page.scrolls += 1


class FakeAnchorLocator:
    def __init__(self, pages: list[list[dict[str, str]]], page: "FakeCollectionPage") -> None:
        self.pages = pages
        self.page = page

    def evaluate_all(self, _script: str) -> list[dict[str, str]]:
        return self.pages[min(self.page.scrolls, len(self.pages) - 1)]

    @property
    def first(self) -> "FakeAnchorLocator":
        return self

    def wait_for(self, *, state: str, timeout: int) -> None:
        assert state == "attached"
        assert timeout == 3_000


class FakeCollectionPage:
    def __init__(self, pages: list[list[dict[str, str]]]) -> None:
        self.url = "https://www.douyin.com/user/self?showTab=collection"
        self.pages = pages
        self.goto_calls: list[tuple[str, str]] = []
        self.scrolls = 0
        self.favorites_active = False
        self.tab_calls: list[tuple[str, str, bool]] = []
        self.tab_clicks = 0
        self.body_lookups = 0

    def goto(self, url: str, *, wait_until: str) -> None:
        self.goto_calls.append((url, wait_until))

    def locator(self, selector: str) -> FakeBodyLocator | FakeAnchorLocator:
        if selector == "body":
            self.body_lookups += 1
            return FakeBodyLocator()
        if selector == ".route-scroll-container":
            return FakeScrollContainer(self)
        assert "user-favorite-list" in selector and "scroll-list" in selector
        return FakeAnchorLocator(self.pages, self)

    def get_by_role(self, role: str, *, name: str, exact: bool) -> FakeFavoritesTab:
        self.tab_calls.append((role, name, exact))
        assert (role, name, exact) == ("tab", "收藏", True)
        return FakeFavoritesTab(self)

    def evaluate(self, script: str) -> None:
        assert script == "window.scrollTo(0, document.body.scrollHeight)"
        self.scrolls += 1

    def wait_for_function(self, expression: str, arg: int | None = None, *, timeout: int) -> None:
        if "aria-selected" in expression:
            assert self.favorites_active
            assert arg is None
            assert timeout == 10_000
            return
        assert "querySelectorAll" in expression
        assert isinstance(arg, int)
        assert timeout == 1_000


class DelayedAnchorLocator(FakeAnchorLocator):
    def wait_for(self, *, state: str, timeout: int) -> None:
        super().wait_for(state=state, timeout=timeout)
        self.page.rendered = True

    def evaluate_all(self, _script: str) -> list[dict[str, str]]:
        return super().evaluate_all(_script) if self.page.rendered else []


class DelayedCollectionPage(FakeCollectionPage):
    def __init__(self, pages: list[list[dict[str, str]]]) -> None:
        super().__init__(pages)
        self.rendered = False

    def locator(self, selector: str) -> FakeBodyLocator | FakeAnchorLocator:
        if selector in ("body", ".route-scroll-container"):
            return super().locator(selector)
        assert "user-favorite-list" in selector and "scroll-list" in selector
        return DelayedAnchorLocator(self.pages, self)


class DelayedGrowthAnchorLocator(FakeAnchorLocator):
    def evaluate_all(self, _script: str) -> list[dict[str, str]]:
        if self.page.scrolls and not self.page.growth_rendered:
            return self.pages[0]
        return super().evaluate_all(_script)


class DelayedGrowthCollectionPage(FakeCollectionPage):
    def __init__(self, pages: list[list[dict[str, str]]]) -> None:
        super().__init__(pages)
        self.growth_rendered = False

    def locator(self, selector: str) -> FakeBodyLocator | FakeAnchorLocator:
        if selector in ("body", ".route-scroll-container"):
            return super().locator(selector)
        assert "user-favorite-list" in selector and "scroll-list" in selector
        return DelayedGrowthAnchorLocator(self.pages, self)

    def wait_for_function(self, expression: str, arg: int | None = None, *, timeout: int) -> None:
        super().wait_for_function(expression, arg, timeout=timeout)
        if "querySelectorAll" in expression:
            self.growth_rendered = True


class RetryFavoritesCollectionPage(FakeCollectionPage):
    def __init__(self, pages: list[list[dict[str, str]]]) -> None:
        super().__init__(pages)
        self.activation_waits = 0

    def wait_for_function(self, expression: str, arg: int | None = None, *, timeout: int) -> None:
        if "aria-selected" in expression:
            self.activation_waits += 1
            if self.activation_waits == 1:
                raise PlaywrightTimeoutError("first click did not activate favorites")
        super().wait_for_function(expression, arg, timeout=timeout)


class NeverActivatesFavoritesCollectionPage(FakeCollectionPage):
    def wait_for_function(self, expression: str, arg: int | None = None, *, timeout: int) -> None:
        if "aria-selected" in expression:
            raise PlaywrightTimeoutError("favorites did not activate")
        super().wait_for_function(expression, arg, timeout=timeout)


class FooterContaminatedCollectionPage(FakeCollectionPage):
    def __init__(self) -> None:
        favorite = {"href": "https://www.douyin.com/video/101", "text": "favorite", "aria": ""}
        footer = {"href": "https://www.douyin.com/video/999?source=Baiduspider", "text": "footer recommendation", "aria": ""}
        super().__init__([[favorite]])
        self.favorite_pages = [[favorite]]
        self.global_pages = [[footer, favorite]]
        self.anchor_selectors: list[str] = []

    def locator(self, selector: str) -> FakeBodyLocator | FakeAnchorLocator:
        if selector in ("body", ".route-scroll-container"):
            return super().locator(selector)
        self.anchor_selectors.append(selector)
        if "user-favorite-list" in selector and "scroll-list" in selector:
            return FakeAnchorLocator(self.favorite_pages, self)
        if selector == "a[href*='/video/']":
            return FakeAnchorLocator(self.global_pages, self)
        raise AssertionError(f"unexpected selector: {selector}")


def test_collect_recent_excludes_video_links_from_the_page_footer() -> None:
    page = FooterContaminatedCollectionPage()

    items = collect_recent(page, page.url, limit=1)

    assert [item.video_id for item in items] == ["101"]
    assert any("user-favorite-list" in selector for selector in page.anchor_selectors)


def test_collect_recent_reads_normal_videos_in_order_and_stops_at_limit() -> None:
    page = FakeCollectionPage(
        [
            [{"href": "https://www.douyin.com/video/2", "text": "第二条", "aria": ""}],
            [
                {"href": "https://www.douyin.com/video/2", "text": "第二条", "aria": ""},
                {"href": "https://www.douyin.com/video/1", "text": "第一条", "aria": ""},
            ],
        ]
    )

    items = collect_recent(page, page.url, limit=2)

    assert [(item.video_id, item.title) for item in items] == [
        ("2", "第二条"),
        ("1", "第一条"),
    ]
    assert page.goto_calls == [(page.url, "domcontentloaded")]
    assert page.scrolls == 1


def test_collect_recent_does_not_scroll_after_the_third_empty_scan() -> None:
    page = FakeCollectionPage([[]])

    assert collect_recent(page, page.url, limit=1) == []

    assert page.scrolls == 2


def test_collect_recent_waits_for_react_to_attach_initial_video_anchors() -> None:
    page = DelayedCollectionPage(
        [[{"href": "https://www.douyin.com/video/7", "text": "delayed", "aria": ""}]]
    )

    items = collect_recent(page, page.url, limit=1)

    assert [item.video_id for item in items] == ["7"]


def test_collect_recent_waits_for_anchor_growth_after_scrolling() -> None:
    page = DelayedGrowthCollectionPage(
        [
            [{"href": "https://www.douyin.com/video/2", "text": "first", "aria": ""}],
            [
                {"href": "https://www.douyin.com/video/2", "text": "first", "aria": ""},
                {"href": "https://www.douyin.com/video/1", "text": "second", "aria": ""},
            ],
        ]
    )

    items = collect_recent(page, page.url, limit=2)

    assert [item.video_id for item in items] == ["2", "1"]


def test_collect_recent_activates_favorites_rechecks_login_and_scrolls_its_container() -> None:
    page = FakeCollectionPage(
        [
            [{"href": "https://www.douyin.com/video/2", "text": "favorite", "aria": ""}],
            [
                {"href": "https://www.douyin.com/video/2", "text": "favorite", "aria": ""},
                {"href": "https://www.douyin.com/note/9", "text": "image", "aria": ""},
                {"href": "https://www.douyin.com/video/1", "text": "next", "aria": ""},
            ],
        ]
    )

    items = collect_recent(page, page.url, limit=2)

    assert page.tab_calls == [("tab", "收藏", True)]
    assert page.tab_clicks == 1
    assert page.body_lookups == 2
    assert page.scrolls == 1
    assert [item.video_id for item in items] == ["2", "1"]


def test_collect_recent_retries_the_favorites_tab_once_after_a_timeout() -> None:
    page = RetryFavoritesCollectionPage(
        [[{"href": "https://www.douyin.com/video/1", "text": "favorite", "aria": ""}]]
    )

    items = collect_recent(page, page.url, limit=1)

    assert [item.video_id for item in items] == ["1"]
    assert page.tab_calls == [("tab", "收藏", True), ("tab", "收藏", True)]
    assert page.tab_clicks == 2
    assert page.activation_waits == 2


def test_collect_recent_fails_closed_after_two_favorites_tab_timeouts() -> None:
    page = NeverActivatesFavoritesCollectionPage([[]])

    with pytest.raises(PlaywrightTimeoutError):
        collect_recent(page, page.url, limit=1)

    assert page.tab_calls == [("tab", "收藏", True), ("tab", "收藏", True)]
    assert page.tab_clicks == 2
