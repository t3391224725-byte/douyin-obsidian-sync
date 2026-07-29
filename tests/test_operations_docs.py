from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_operations_guide_preserves_the_safe_operator_contract() -> None:
    guide = (PROJECT_ROOT / "docs" / "operations.md").read_text(encoding="utf-8")

    for required in (
        r"C:\Users\33912\AppData\Local\DouyinObsidianSync",
        r"D:\广西民族大学考研",
        "抖音收藏到Obsidian",
        "scripts\\setup.ps1",
        "scripts\\login.ps1",
        "scripts\\validate.ps1",
        "douyin_obsidian discover --limit 100",
        "douyin_obsidian run --limit 3",
        "douyin_obsidian run --limit 20",
        "Get-ScheduledTask",
        "Start-ScheduledTask",
        "Disable-ScheduledTask",
        "Enable-ScheduledTask",
        "Unregister-ScheduledTask",
        "completed",
        "skipped",
        "failed",
        "pending",
        "3",
        "CAPTCHA",
        "no cloud AI API",
    ):
        assert required in guide

    assert "Never bypass" in guide
    assert "only after live acceptance" in guide


def test_operations_requires_study_note_evidence_review_before_scheduler() -> None:
    content = (PROJECT_ROOT / "docs" / "operations.md").read_text(encoding="utf-8")

    for required in (
        "核心问题",
        "论证思路",
        "关键观点",
        "结论",
        "可执行建议",
        "观点依据",
        "支持性原文片段",
        "语义核对",
    ):
        assert required in content
