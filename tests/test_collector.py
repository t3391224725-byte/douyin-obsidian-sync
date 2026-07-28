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

    def goto(self, url: str, *, wait_until: str) -> None:
        self.goto_calls.append((url, wait_until))

    def locator(self, selector: str) -> FakeBodyLocator | FakeAnchorLocator:
        if selector == "body":
            return FakeBodyLocator()
        assert selector == "a[href*='/video/']"
        return FakeAnchorLocator(self.pages, self)

    def evaluate(self, script: str) -> None:
        assert script == "window.scrollTo(0, document.body.scrollHeight)"
        self.scrolls += 1

    def wait_for_function(self, expression: str, arg: int, *, timeout: int) -> None:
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
        if selector == "body":
            return FakeBodyLocator()
        assert selector == "a[href*='/video/']"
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
        if selector == "body":
            return FakeBodyLocator()
        assert selector == "a[href*='/video/']"
        return DelayedGrowthAnchorLocator(self.pages, self)

    def wait_for_function(self, expression: str, arg: int, *, timeout: int) -> None:
        super().wait_for_function(expression, arg, timeout=timeout)
        self.growth_rendered = True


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
