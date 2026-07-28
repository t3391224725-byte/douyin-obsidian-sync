from pathlib import Path

from douyin_obsidian.models import DiscoveredVideo, VideoStatus
from douyin_obsidian.state import StateStore


def video(number: int) -> DiscoveredVideo:
    return DiscoveredVideo(str(number), f"标题 {number}", f"https://www.douyin.com/video/{number}")


def make_store(tmp_path: Path) -> StateStore:
    store = StateStore(tmp_path / "state.db")
    store.initialize()
    return store


def test_upsert_is_idempotent_and_returns_only_new_ids(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    assert store.upsert_discovered([video(1), video(2)]) == {"1", "2"}
    assert store.upsert_discovered([video(1), video(2)]) == set()


def test_claim_prioritizes_new_items_and_caps_batch(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(i) for i in range(25, 0, -1)])
    claimed = store.claim_batch({"24", "25"}, limit=20, max_attempts=3)
    assert [item.video_id for item in claimed[:2]] == ["25", "24"]
    assert len(claimed) == 20
    assert all(item.status is VideoStatus.PROCESSING for item in claimed)


def test_third_failure_becomes_terminal(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1)])
    for attempt in range(1, 4):
        [item] = store.claim_batch(set(), limit=1, max_attempts=3)
        status = store.mark_failure(item.video_id, f"failure {attempt}", max_attempts=3)
    assert status is VideoStatus.FAILED
    assert store.claim_batch(set(), limit=1, max_attempts=3) == []


def test_recover_interrupted_returns_processing_to_pending(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1)])
    store.claim_batch(set(), limit=1, max_attempts=3)
    assert store.recover_interrupted() == 1
    [item] = store.claim_batch(set(), limit=1, max_attempts=3)
    assert item.video_id == "1"


def test_completed_and_skipped_items_are_never_reclaimed(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1), video(2)])
    store.claim_batch(set(), limit=2, max_attempts=3)
    store.mark_completed("1", "抖音收藏/视频笔记/2026-07/a.md", "sha256:a")
    store.mark_skipped("2", "not a normal video")
    assert store.claim_batch(set(), limit=20, max_attempts=3) == []
