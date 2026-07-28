import sqlite3
from pathlib import Path

import pytest

from douyin_obsidian.models import DiscoveredVideo, VideoStatus
from douyin_obsidian.state import StateStore


def video(number: int) -> DiscoveredVideo:
    return DiscoveredVideo(str(number), f"标题 {number}", f"https://www.douyin.com/video/{number}")


def make_store(tmp_path: Path) -> StateStore:
    store = StateStore(tmp_path / "state.db")
    store.initialize()
    return store


def tie_sorting_keys(store: StateStore) -> None:
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE videos SET discovery_rank = 0, first_seen = '2026-07-28T00:00:00+00:00'"
        )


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


@pytest.mark.parametrize(
    "note_path",
    ["", ".", "../outside.md", "notes/../outside.md", "C:outside.md", r"C:\\outside.md"],
)
def test_completed_note_path_must_be_safe_and_vault_relative(
    tmp_path: Path, note_path: str
) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1)])
    store.claim_batch(set(), limit=1, max_attempts=3)

    with pytest.raises(ValueError, match="vault-relative"):
        store.mark_completed("1", note_path, "sha256:a")


def test_claim_batch_breaks_equal_sorting_keys_by_video_id(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered(
        [
            DiscoveredVideo("z", "z", "https://www.douyin.com/video/z"),
            DiscoveredVideo("a", "a", "https://www.douyin.com/video/a"),
        ]
    )
    tie_sorting_keys(store)

    claimed = store.claim_batch(set(), limit=2, max_attempts=3)

    assert [item.video_id for item in claimed] == ["a", "z"]


def test_completed_notes_breaks_equal_sorting_keys_by_video_id(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered(
        [
            DiscoveredVideo("z", "z", "https://www.douyin.com/video/z"),
            DiscoveredVideo("a", "a", "https://www.douyin.com/video/a"),
        ]
    )
    tie_sorting_keys(store)
    for item in store.claim_batch(set(), limit=2, max_attempts=3):
        store.mark_completed(item.video_id, f"notes/{item.video_id}.md", "sha256:a")

    assert [item.video_id for item in store.completed_notes()] == ["a", "z"]


def test_requeue_completed_is_atomic_selected_and_preserves_note_identity(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1), video(2)])
    store.claim_batch(set(), limit=2, max_attempts=3)
    store.mark_completed("1", "notes/one.md", "sha256:one")
    store.mark_completed("2", "notes/two.md", "sha256:two")

    assert store.requeue_completed(["1"]) == 1
    [record] = store.claim_batch(set(), limit=1, max_attempts=3)
    assert record.video_id == "1"
    assert record.note_path == "notes/one.md"
    assert record.content_hash == "sha256:one"
    assert record.attempts == 0


def test_requeue_completed_rejects_unknown_or_noncompleted_without_partial_update(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    store.upsert_discovered([video(1), video(2)])
    store.claim_batch(set(), limit=1, max_attempts=3)
    store.mark_completed("1", "notes/one.md", "sha256:one")

    with pytest.raises(ValueError, match="completed"):
        store.requeue_completed(["1", "2", "999"])

    assert [item.video_id for item in store.completed_notes()] == ["1"]
