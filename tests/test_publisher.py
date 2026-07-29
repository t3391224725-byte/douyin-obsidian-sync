from __future__ import annotations

import os
import re
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from douyin_obsidian.config import AppConfig
from douyin_obsidian.models import OcrLine, TranscriptSegment, VideoRecord, VideoStatus
from douyin_obsidian.publisher import (
    rebuild_index,
    publish_note,
    find_published_note,
    render_note,
    restore_published_note,
    safe_filename,
    snapshot_published_note,
)
from douyin_obsidian.study_note import (
    ACTIONS_ABSENT,
    CONCLUSION_ABSENT,
    CORE_PROBLEM_ABSENT,
    EXTRACTIVE_NOTICE,
    EvidenceEntry,
    GroundedSummaryItem,
    StudyNote,
)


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


def study_note() -> StudyNote:
    return StudyNote(
        mode="summary",
        core_problem=GroundedSummaryItem(
            text="视频讨论如何查考研考点。", evidence_ids=[7]
        ),
        reasoning_steps=[
            GroundedSummaryItem(text="先说明考点选择的重要性。", evidence_ids=[7])
        ],
        key_points=[
            GroundedSummaryItem(text="应在报名前核对考点要求。", evidence_ids=[12])
        ],
        conclusion=GroundedSummaryItem(
            text="考点选择错误会影响参加考试。", evidence_ids=[12]
        ),
        actions=[GroundedSummaryItem(text="在研招网核对考点公告。", evidence_ids=[12])],
        evidence=[
            EvidenceEntry(
                evidence_id=7,
                source="transcript",
                text="考点一定要选对",
                start=0.0,
                end=4.0,
                uncertain=False,
            ),
            EvidenceEntry(
                evidence_id=12,
                source="ocr",
                text="报名前核对考点要求",
                timestamp=8.0,
                confidence=0.94,
                uncertain=True,
            ),
        ],
    )


def extractive_study_note() -> StudyNote:
    summary = study_note()
    first, second = summary.evidence
    return StudyNote(
        mode="extractive",
        core_problem=GroundedSummaryItem(
            text=first.text, evidence_ids=[first.evidence_id]
        ),
        reasoning_steps=[
            GroundedSummaryItem(text=first.text, evidence_ids=[first.evidence_id])
        ],
        key_points=[
            GroundedSummaryItem(text=second.text, evidence_ids=[second.evidence_id])
        ],
        conclusion=GroundedSummaryItem(
            text=second.text, evidence_ids=[second.evidence_id]
        ),
        actions=[
            GroundedSummaryItem(text=second.text, evidence_ids=[second.evidence_id])
        ],
        evidence=list(summary.evidence),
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
    note = publish_note(config, video(), study_note(), transcript(), ocr(), date(2026, 7, 28))
    found = find_published_note(config, replace(video(title="renamed"), status=VideoStatus.PROCESSING))
    assert found == note


def test_regeneration_atomically_reuses_existing_safe_note_path(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    original = publish_note(
        config, video(), study_note(), transcript(), ocr(), date(2026, 7, 28)
    )
    updated = study_note().model_copy(
        update={
            "core_problem": GroundedSummaryItem(
                text="updated overview", evidence_ids=[7]
            )
        }
    )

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


def test_render_note_has_study_sections_and_only_supporting_evidence() -> None:
    unreferenced = [TranscriptSegment(20, 25, "完整但未引用的转写", False)]
    rendered = render_note(video(), study_note(), unreferenced, [])
    sections = ["核心问题", "论证思路", "关键观点", "结论", "可执行建议", "观点依据"]

    assert rendered.startswith(
        "# 材料学习\n\n[原视频](https://www.douyin.com/video/123456789)"
    )
    assert [rendered.index(f"## {name}") for name in sections] == sorted(
        rendered.index(f"## {name}") for name in sections
    )
    assert "[证据 1]" in rendered and "[证据 2]" in rendered
    assert "[语音 00:00-00:04] 考点一定要选对" in rendered
    assert "【不确定】[画面 00:08][置信度 0.94] 报名前核对考点要求" in rendered
    assert "【依据含不确定识别】" in rendered
    assert "完整但未引用的转写" not in rendered
    assert "<details>" not in rendered


def test_invalid_note_validation_leaves_existing_target_unchanged(tmp_path: Path) -> None:
    config = config_for(tmp_path / "vault")
    generated_on = date(2026, 7, 28)
    target = config.notes_root / "2026-07" / safe_filename(generated_on, video().title, video().video_id)
    target.parent.mkdir(parents=True)
    target.write_text("keep me", encoding="utf-8")
    invalid_core_problem = study_note().core_problem
    assert invalid_core_problem is not None
    invalid = study_note().model_copy(
        update={
            "core_problem": invalid_core_problem.model_copy(update={"text": " "})
        }
    )

    with pytest.raises(ValueError):
        publish_note(config, video(), invalid, transcript(), ocr(), generated_on)

    assert target.read_text(encoding="utf-8") == "keep me"
    assert not list(target.parent.glob("*.tmp"))


@pytest.mark.parametrize("text", ["\u200b", "\x00\u2060"])
def test_renderer_rejects_publication_invisible_model_copy_forgery(
    text: str,
) -> None:
    core_problem = study_note().core_problem
    assert core_problem is not None
    forged = study_note().model_copy(
        update={"core_problem": core_problem.model_copy(update={"text": text})}
    )

    with pytest.raises(ValueError, match="publication"):
        render_note(video(), forged, [], [])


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
    hostile_text = (
        "## injected\n</details> [link](https://attacker.test/x)|pipe\x00<tag> #tag"
    )
    hostile_note = study_note().model_copy(
        update={
            "core_problem": GroundedSummaryItem(
                text=hostile_text, evidence_ids=[7]
            ),
            "actions": [GroundedSummaryItem(text=hostile_text, evidence_ids=[7])],
            "evidence": [
                study_note().evidence[0].model_copy(update={"text": hostile_text}),
                study_note().evidence[1],
            ],
        }
    )

    rendered = render_note(hostile, hostile_note, transcript(), ocr())

    assert "[\u539f\u89c6\u9891](https://www.douyin.com/video/123456789)" in rendered
    assert rendered.count("https://") == 1
    assert len(re.findall(r"^## ", rendered, flags=re.MULTILINE)) == 6
    assert rendered.count("\n- [证据 ") == len(hostile_note.evidence)
    assert "<details>" not in rendered and "</details>" not in rendered
    assert "\n## injected" not in rendered
    assert "\n#tag" not in rendered
    assert "\x00" not in rendered


def test_renderer_uses_program_owned_absence_messages() -> None:
    note = study_note().model_copy(
        update={"core_problem": None, "conclusion": None, "actions": []}
    )

    rendered = render_note(video(), note, [], [])

    assert CORE_PROBLEM_ABSENT in rendered
    assert CONCLUSION_ABSENT in rendered
    assert ACTIONS_ABSENT in rendered


def test_renderer_marks_only_the_exact_extractive_fallback() -> None:
    assert EXTRACTIVE_NOTICE not in render_note(video(), study_note(), [], [])
    fallback = extractive_study_note()
    assert f"> {EXTRACTIVE_NOTICE}" in render_note(video(), fallback, [], [])


def test_renderer_rejects_model_copy_extractive_forgery_before_rendering() -> None:
    forged = study_note().model_copy(update={"mode": "extractive"})

    with pytest.raises(ValueError, match="extractive"):
        render_note(video(), forged, [], [])


def test_reused_evidence_is_listed_once_in_first_use_order() -> None:
    rendered = render_note(video(), study_note(), [], [])

    assert rendered.count("- [证据 1][语音") == 1
    assert rendered.count("- [证据 2]【不确定】[画面") == 1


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
        publish_note(
            config, video(), study_note(), transcript(), ocr(), date(2026, 7, 28)
        )

    assert not list(outside.iterdir())


def test_published_note_snapshot_restores_exact_bytes_after_replacement(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path / "vault")
    published = publish_note(
        config, video(), study_note(), transcript(), ocr(), date(2026, 7, 28)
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
        config, video(), study_note(), transcript(), ocr(), date(2026, 7, 28)
    )
    record = replace(
        video(),
        status=VideoStatus.PROCESSING,
        note_path=published.relative_path,
        content_hash="0" * 64,
    )

    with pytest.raises(ValueError, match="hash"):
        snapshot_published_note(config, record)
