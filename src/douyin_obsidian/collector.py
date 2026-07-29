from __future__ import annotations

import re
from typing import Any

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from douyin_obsidian.browser import require_logged_in
from douyin_obsidian.models import DiscoveredVideo


VIDEO_RE = re.compile(r"https?://(?:www\.)?douyin\.com/video/(\d+)(?=$|[/?#])")
FAVORITE_LIST_SELECTOR = '[data-e2e="user-favorite-list"] [data-e2e="scroll-list"]'
VIDEO_ANCHOR_SELECTOR = f"{FAVORITE_LIST_SELECTOR} li a[href*='/video/']"
FAVORITES_TAB_NAME = "收藏"
SCROLL_CONTAINER_SELECTOR = ".route-scroll-container"
INITIAL_RENDER_TIMEOUT_MS = 3_000
SCROLL_GROWTH_TIMEOUT_MS = 1_000
TAB_ACTIVE_TIMEOUT_MS = 10_000


def extract_video_id(url: str) -> str | None:
    match = VIDEO_RE.match(url)
    return match.group(1) if match else None


def _normalized_title(text: str, aria: str, video_id: str) -> str:
    title = " ".join(text.split()) or " ".join(aria.split())
    return title or f"视频_{video_id}"


def parse_anchor_rows(rows: list[dict[str, str]]) -> list[DiscoveredVideo]:
    videos: list[DiscoveredVideo] = []
    seen_ids: set[str] = set()
    for row in rows:
        url = row.get("href", "")
        video_id = extract_video_id(url)
        if video_id is None or video_id in seen_ids:
            continue
        seen_ids.add(video_id)
        videos.append(
            DiscoveredVideo(
                video_id=video_id,
                title=_normalized_title(row.get("text", ""), row.get("aria", ""), video_id),
                url=url,
            )
        )
    return videos


def _wait_for_initial_anchors(anchors: Any) -> None:
    """Allow the collection's client-side renderer to attach its first cards."""
    try:
        anchors.first.wait_for(state="attached", timeout=INITIAL_RENDER_TIMEOUT_MS)
    except PlaywrightTimeoutError:
        # A genuinely empty collection remains a valid, non-error result.
        return


def _wait_for_anchor_growth(page: Any, previous_count: int) -> None:
    """Give an infinite-scroll render one bounded chance to add anchors."""
    try:
        page.wait_for_function(
            """previousCount => document.querySelectorAll(
                '[data-e2e="user-favorite-list"] [data-e2e="scroll-list"] li a[href*="/video/"]'
            ).length > previousCount""",
            arg=previous_count,
            timeout=SCROLL_GROWTH_TIMEOUT_MS,
        )
    except PlaywrightTimeoutError:
        # No growth is normal at the end of a collection.
        return


def _select_favorites_tab(page: Any) -> None:
    """Switch from the default works tab and verify that Favorites is active."""
    for attempt in range(2):
        try:
            page.get_by_role("tab", name=FAVORITES_TAB_NAME, exact=True).click()
            page.wait_for_function(
                """() => Array.from(document.querySelectorAll('[role="tab"]')).some(
                    tab => tab.getAttribute('aria-selected') === 'true'
                        && tab.textContent?.trim() === '收藏'
                )""",
                timeout=TAB_ACTIVE_TIMEOUT_MS,
            )
            return
        except PlaywrightTimeoutError:
            if attempt == 1:
                raise


def _scroll_collection(page: Any) -> None:
    page.locator(SCROLL_CONTAINER_SELECTOR).evaluate(
        "container => { container.scrollTop = container.scrollHeight; }"
    )


def collect_recent(page: Any, collection_url: str, limit: int) -> list[DiscoveredVideo]:
    page.goto(collection_url, wait_until="domcontentloaded")
    require_logged_in(page)
    if limit <= 0:
        return []

    _select_favorites_tab(page)
    require_logged_in(page)
    anchors = page.locator(VIDEO_ANCHOR_SELECTOR)
    _wait_for_initial_anchors(anchors)
    collected: list[DiscoveredVideo] = []
    seen_ids: set[str] = set()
    scrolls_without_new_items = 0
    while len(collected) < limit and scrolls_without_new_items < 3:
        rows = anchors.evaluate_all(
            """anchors => anchors.map(anchor => ({
                href: anchor.href,
                text: anchor.innerText,
                aria: anchor.getAttribute('aria-label') || ''
            }))"""
        )
        new_items = 0
        for video in parse_anchor_rows(rows):
            if video.video_id in seen_ids:
                continue
            seen_ids.add(video.video_id)
            collected.append(video)
            new_items += 1
            if len(collected) == limit:
                break

        if len(collected) == limit:
            break
        scrolls_without_new_items = 0 if new_items else scrolls_without_new_items + 1
        if scrolls_without_new_items == 3:
            break
        _scroll_collection(page)
        _wait_for_anchor_growth(page, len(rows))

    return collected
