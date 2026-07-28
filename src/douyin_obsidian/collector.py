from __future__ import annotations

import re
from typing import Any

from douyin_obsidian.browser import require_logged_in
from douyin_obsidian.models import DiscoveredVideo


VIDEO_RE = re.compile(r"https?://(?:www\.)?douyin\.com/video/(\d+)(?=$|[/?#])")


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


def collect_recent(page: Any, collection_url: str, limit: int) -> list[DiscoveredVideo]:
    page.goto(collection_url, wait_until="domcontentloaded")
    require_logged_in(page)
    if limit <= 0:
        return []

    collected: list[DiscoveredVideo] = []
    seen_ids: set[str] = set()
    scrolls_without_new_items = 0
    while len(collected) < limit and scrolls_without_new_items < 3:
        rows = page.locator("a[href*='/video/']").evaluate_all(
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
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")

    return collected
