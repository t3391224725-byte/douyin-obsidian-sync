from __future__ import annotations

import os
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from douyin_obsidian.config import AppConfig
from douyin_obsidian.models import OcrLine, TranscriptSegment, VideoRecord, VideoStatus
from douyin_obsidian.publisher import (
    FACTS_WARNING,
    rebuild_index,
    publish_note,
    find_published_note,
    render_note,
    restore_published_note,
    safe_filename,
    snapshot_published_note,
)
from douyin_obsidian.summarizer import GroundedPoint, KnowledgeCard, SOURCE_WARNING


def config_for(vault: Path) -> AppConfig:
    return AppConfig(
        project_root=vault / "project",
        vault_root=vault,
        runtime_root=vault.parent / "runtime",
        collection_url="https://example.test",
        ollama_url="http://127.0.0.1:11434",
        ollama_model="qwen3:4b-instruct",
        initial_limit=100,
        process_limit=20,
        max_attempts=3,
        log_retention_days=30,
        frame_interval_seconds=5,
        max_frames=120,
    )


def video(video_id: str = "123456789", title: str = "\u6750\u6599\u5b66\u4e60") -> VideoRecord:
    return VideoRecord(
        video_id=video_id,
        title=title,
        url=f"https://www.douyin.com/video/{video_id}",
        first_seen=datetime(2026, 7, 28, tzinfo=timezone.utc),
        discovery_rank=0,
        status=VideoStatus.COMPLETED,
        attempts=0,
        last_error=None,
        note_path=None,
        content_hash=None,
    )


def card() -> KnowledgeCard:
    return KnowledgeCard(
        overview="\u6982\u8ff0\u5185\u5bb9",
        key_points=[GroundedPoint(text="\u89c6\u9891\u4f5c\u8005\u8ba4\u4e3a\u6750\u6599\u5f88\u91cd\u8981", evidence="\u6750\u6599\u5f88\u91cd\u8981")],
        facts=[GroundedPoint(text="\u6848\u4f8b\u6570\u636e", evidence="800\u5ea6")],
        actions=["\u8bb0\u5f55\u6e29\u5ea6"],
        concepts=["\u76f8\u53d8"],
        source_warning=SOURCE_WARNING,
    )


def transcript() -> list[TranscriptSegment]:
    return [TranscriptSegment(0, 5, "\u6750\u6599\u5f88\u91cd\u8981", True)]


def ocr() -> list[OcrLine]:
    return [OcrLine(10, "800\u5ea6", 0.94, True)]


def test_safe_filename_is_legal_bounded_and_suffixes_video_id() -> None:
    name = safe_filename(date(2026, 7, 28), '\u94a2:\u94dd*?"<>|', "123456789")

    assert name.endswith("-456789.md")
    assert len(name) < 180
    assert not set('<>:"/\\|?*').intersection(name)


def test_safe_filename_distinguishes_full_ids_and_rejects_malformed_or_huge_ids() -> None:
    first = safe_filename(date(2026, 7, 28), "same", "123456789")
    second = safe_filename(date(2026, 7, 28), "same", "987456789")

    assert first != second
    assert first.endswith("-456789.md") and second.endswith("-456789.md")
    for invalid in ("", "123abc", "1" * 1000):
        with pytest.raises(ValueError):
            safe_filename(date(2026, 7, 28), "title", invalid)


def test_safe_filename_removes_control_and_format_characters() -> None:
    name = safe_filename(date(2026, 7, 28), "visible\u202e\x85\u200ftext", "123456789")
    assert "\u202e" not in name and "\x85" not in name and "\u200f" not in name


def test_safe_filename_is_bounded_by_windows_utf16_units_with_astral_text() -> None:
    name = safe_filename(date(2026, 7, 28), "😀" * 500, "123456789")
    assert len(name.encode("utf-16-le")) // 2 < 180
    assert name.endswith("-456789.md")


def test_find_published_note_uses_full_id_digest_and_validates_layout(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    note = publish_note(config, video(), card(), transcript(), ocr(), date(2026, 7, 28))
    found = find_published_note(config, replace(video(title="renamed"), status=VideoStatus.PROCESSING))
    assert found == note


def test_regeneration_atomically_reuses_existing_safe_note_path(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    original = publish_note(config, video(), card(), transcript(), ocr(), date(2026, 7, 28))
    updated = card().model_copy(update={"overview": "updated overview"})

    regenerated = publish_note(
        config,
        replace(video(title="renamed"), note_path=original.relative_path),
        updated,
        transcript(),
        ocr(),
        date(2026, 7, 29),
        existing_relative_path=original.relative_path,
    )

    assert regenerated.path == original.path
    assert "updated overview" in original.path.read_text(encoding="utf-8")
    assert len(list(config.notes_root.rglob("*.md"))) == 1


def test_find_published_note_ignores_matching_suffix_with_wrong_canonical_link(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    path = config.notes_root / "2026-07" / safe_filename(date(2026, 7, 28), "manual", "123456789")
    path.parent.mkdir(parents=True)
    path.write_text("# manual\n\n[原视频](https://www.douyin.com/video/999999999)\n", encoding="utf-8")
    assert find_published_note(config, video()) is None


def test_render_note_has_only_required_content_in_required_order() -> None:
    rendered = render_note(video(), card(), transcript(), ocr())
    sections = ["\u5185\u5bb9\u6982\u8ff0", "\u5173\u952e\u89c2\u70b9", "\u4e8b\u5b9e\u3001\u6570\u636e\u4e0e\u6848\u4f8b", "\u53ef\u884c\u52a8\u5efa\u8bae", "\u76f8\u5173\u77e5\u8bc6\u70b9"]

    assert rendered.startswith("# \u6750\u6599\u5b66\u4e60\n\n[\u539f\u89c6\u9891](https://www.douyin.com/video/123456789)")
    assert [rendered.index(f"## {section}") for section in sections] == sorted(
        rendered.index(f"## {section}") for section in sections
    )
    assert rendered.count("<details>") == 1
    assert FACTS_WARNING in rendered
    assert "\u3010\u4e0d\u786e\u5b9a\u3011[00:00-00:05] \u6750\u6599\u5f88\u91cd\u8981" in rendered
    assert "\u3010\u4e0d\u786e\u5b9a\u3011[00:10][\u7f6e\u4fe1\u5ea6 0.94] 800\u5ea6" in rendered
    assert "evidence" not in rendered
    assert "---" not in rendered
    assert "#tag" not in rendered
    for forbidden in ("\u4f5c\u8005\uff1a", "\u53d1\u5e03\u65f6\u95f4", "\u6536\u85cf\u65f6\u95f4"):
        assert forbidden not in rendered


def test_invalid_note_validation_leaves_existing_target_unchanged(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    generated_on = date(2026, 7, 28)
    target = config.notes_root / "2026-07" / safe_filename(generated_on, video().title, video().video_id)
    target.parent.mkdir(parents=True)
    target.write_text("keep me", encoding="utf-8")
    invalid = card().model_copy(update={"overview": " "})

    with pytest.raises(ValueError):
        publish_note(config, video(), invalid, transcript(), ocr(), generated_on)

    assert target.read_text(encoding="utf-8") == "keep me"
    assert not list(target.parent.glob("*.tmp"))


def test_rebuild_index_is_deterministic_and_lists_completed_notes_only(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    notes_prefix = config.notes_root.relative_to(config.vault_root).as_posix()
    completed = [
        video("100000002", "later").__class__(**{**video("100000002", "later").__dict__, "note_path": f"{notes_prefix}/2026-07/2026-07-28-later-000002.md"}),
        video("100000001", "older").__class__(**{**video("100000001", "older").__dict__, "note_path": f"{notes_prefix}/2026-06/2026-06-01-older-000001.md"}),
        video("100000003", "first").__class__(**{**video("100000003", "first").__dict__, "note_path": f"{notes_prefix}/2026-07/2026-07-28-first-000003.md"}),
        video("100000004", "ignored").__class__(**{**video("100000004", "ignored").__dict__, "status": VideoStatus.FAILED, "last_error": "failed reason", "note_path": f"{notes_prefix}/2026-07/ignored.md"}),
    ]
    first_sync = datetime(2026, 7, 28, 12, tzinfo=timezone.utc)
    second_sync = datetime(2026, 7, 29, 12, tzinfo=timezone.utc)

    rebuild_index(config, completed, first_sync)
    first = config.index_path.read_text(encoding="utf-8")
    rebuild_index(config, completed, second_sync)
    second = config.index_path.read_text(encoding="utf-8")

    assert first.replace(first_sync.isoformat(), "SYNCED") == second.replace(second_sync.isoformat(), "SYNCED")
    assert first.index("## 2026-07") < first.index("## 2026-06")
    assert first.index("2026-07-28-later-000002.md") < first.index("2026-07-28-first-000003.md")
    assert "failed" not in first
    assert "skipped" not in first
    assert "reason" not in first
    assert "#tag" not in first


def test_publish_uses_canonical_video_url_and_escapes_adversarial_markdown(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    hostile = replace(
        video(title="#tag\n## injected </details> [link]|pipe"),
        url="https://attacker.test/not-a-video",
    )
    hostile_card = card().model_copy(
        update={"overview": "## injected\n</details>", "actions": ["#tag\n- injected"]}
    )

    rendered = render_note(hostile, hostile_card, [TranscriptSegment(0, 1, "</details>\n#tag", False)], ocr())

    assert "[\u539f\u89c6\u9891](https://www.douyin.com/video/123456789)" in rendered
    assert "attacker.test" not in rendered
    assert rendered.count("<details>") == 1
    assert rendered.count("</details>") == 1
    assert "\n## injected" not in rendered
    assert "\n#tag" not in rendered


def test_rebuild_index_ignores_paths_outside_the_notes_root_and_escapes_aliases(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    valid = replace(
        video("123456789", "alias]]|#tag\n## injected"),
        note_path=f"{config.notes_root.relative_to(config.vault_root).as_posix()}/2026-07/a.md",
    )
    outside = replace(video("123456788", "outside"), note_path="other/2026-07/outside.md")
    traversal = replace(video("123456787", "traversal"), note_path="../outside.md")

    rebuild_index(config, [valid, outside, traversal], datetime(2026, 7, 28, tzinfo=timezone.utc))
    content = config.index_path.read_text(encoding="utf-8")

    assert "outside.md" not in content and "traversal" not in content
    assert "\n## injected" not in content
    assert "alias]]" not in content


def test_publish_refuses_notes_root_symlink_escape_when_supported(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    outside = tmp_path / "outside"
    outside.mkdir()
    config.notes_root.parent.mkdir(parents=True)
    try:
        os.symlink(outside, config.notes_root, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")

    with pytest.raises(ValueError, match="vault"):
        publish_note(config, video(), card(), transcript(), ocr(), date(2026, 7, 28))

    assert not list(outside.iterdir())


def test_published_note_snapshot_restores_exact_bytes_after_replacement(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path / "vault")
    published = publish_note(
        config, video(), card(), transcript(), ocr(), date(2026, 7, 28)
    )
    old_bytes = published.path.read_bytes()
    record = replace(
        video(),
        status=VideoStatus.PROCESSING,
        note_path=published.relative_path,
        content_hash=published.content_hash,
    )
    snapshot = snapshot_published_note(config, record)
    published.path.write_bytes(b"replacement")

    restore_published_note(config, snapshot)

    assert published.path.read_bytes() == old_bytes
    assert snapshot.relative_path == published.relative_path
    assert snapshot.content_hash == published.content_hash


def test_published_note_snapshot_rejects_stale_database_hash(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    published = publish_note(
        config, video(), card(), transcript(), ocr(), date(2026, 7, 28)
    )
    record = replace(
        video(),
        status=VideoStatus.PROCESSING,
        note_path=published.relative_path,
        content_hash="0" * 64,
    )

    with pytest.raises(ValueError, match="hash"):
        snapshot_published_note(config, record)
