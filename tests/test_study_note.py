from __future__ import annotations

import pytest
from pydantic import ValidationError

from douyin_obsidian.study_note import (
    EvidenceEntry,
    GroundedSummaryItem,
    StudyNote,
    attributed_key_point,
)


def evidence(
    evidence_id: int = 4,
    *,
    text: str = "原始证据",
    uncertain: bool = False,
) -> EvidenceEntry:
    return EvidenceEntry(
        evidence_id=evidence_id,
        source="transcript",
        text=text,
        start=1.0,
        end=3.0,
        uncertain=uncertain,
    )


def test_study_note_retains_items_and_referenced_evidence() -> None:
    point = GroundedSummaryItem(text="视频讨论如何选择考点。", evidence_ids=[4])
    key_point = GroundedSummaryItem(text="视频作者认为：应先核对考点。", evidence_ids=[4])
    note = StudyNote(
        mode="summary",
        core_problem=point,
        reasoning_steps=[],
        key_points=[key_point],
        conclusion=None,
        actions=[],
        evidence=[evidence()],
    )
    assert note.iter_items() == [point, key_point]
    assert note.evidence[0].text == "原始证据"


@pytest.mark.parametrize("bad_id", [True, -1])
def test_evidence_ids_are_strict_nonnegative_integers(bad_id: object) -> None:
    with pytest.raises(ValidationError):
        GroundedSummaryItem(text="观点", evidence_ids=[bad_id])


@pytest.mark.parametrize("text", ["\u200b", "\x00\u2060"])
def test_grounded_summary_item_rejects_publication_invisible_text(
    text: str,
) -> None:
    with pytest.raises(ValidationError, match="publication"):
        GroundedSummaryItem(text=text, evidence_ids=[4])


def test_study_note_rejects_missing_and_duplicate_catalog_ids() -> None:
    point = GroundedSummaryItem(text="观点", evidence_ids=[4])
    with pytest.raises(ValidationError, match="referenced evidence"):
        StudyNote(
            mode="summary", core_problem=None, reasoning_steps=[],
            key_points=[point], conclusion=None, actions=[], evidence=[evidence(5)],
        )
    with pytest.raises(ValidationError, match="unique"):
        StudyNote(
            mode="summary", core_problem=None, reasoning_steps=[],
            key_points=[point], conclusion=None, actions=[],
            evidence=[evidence(4), evidence(4)],
        )


def test_grounded_summary_item_rejects_duplicate_evidence_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        GroundedSummaryItem(text="观点", evidence_ids=[4, 4])


def test_study_note_rejects_unused_evidence() -> None:
    point = GroundedSummaryItem(text="观点", evidence_ids=[4])

    with pytest.raises(ValidationError, match="first-use"):
        StudyNote(
            mode="summary",
            core_problem=None,
            reasoning_steps=[],
            key_points=[point],
            conclusion=None,
            actions=[],
            evidence=[evidence(4), evidence(5)],
        )


def test_study_note_rejects_out_of_order_evidence() -> None:
    with pytest.raises(ValidationError, match="first-use"):
        StudyNote(
            mode="summary",
            core_problem=GroundedSummaryItem(text="问题", evidence_ids=[4]),
            reasoning_steps=[],
            key_points=[GroundedSummaryItem(text="观点", evidence_ids=[5])],
            conclusion=None,
            actions=[],
            evidence=[evidence(5), evidence(4)],
        )


@pytest.mark.parametrize(
    ("core_problem", "key_points", "actions", "catalog"),
    [
        (
            GroundedSummaryItem(text="改写后的证据", evidence_ids=[4]),
            [GroundedSummaryItem(text="原始证据", evidence_ids=[4])],
            [],
            [evidence(4)],
        ),
        (
            None,
            [GroundedSummaryItem(text="改写后的观点", evidence_ids=[4])],
            [],
            [evidence(4)],
        ),
        (
            None,
            [GroundedSummaryItem(text="原始证据", evidence_ids=[4])],
            [GroundedSummaryItem(text="原始证据", evidence_ids=[4, 5])],
            [evidence(4), evidence(5)],
        ),
    ],
)
def test_extractive_mode_rejects_paraphrased_or_multi_evidence_items(
    core_problem: GroundedSummaryItem | None,
    key_points: list[GroundedSummaryItem],
    actions: list[GroundedSummaryItem],
    catalog: list[EvidenceEntry],
) -> None:
    with pytest.raises(ValidationError, match="extractive"):
        StudyNote(
            mode="extractive",
            core_problem=core_problem,
            reasoning_steps=[],
            key_points=key_points,
            conclusion=None,
            actions=actions,
            evidence=catalog,
        )


def test_long_grounded_text_is_valid_and_round_trips() -> None:
    raw = "e" * 800
    point = GroundedSummaryItem(text=raw, evidence_ids=[4])
    note = StudyNote(
        mode="extractive",
        core_problem=point,
        reasoning_steps=[],
        key_points=[point],
        conclusion=None,
        actions=[],
        evidence=[evidence(text=raw)],
    )

    restored = StudyNote.model_validate(note.model_dump())

    assert restored == note
    assert restored.core_problem is not None
    assert restored.core_problem.text == raw
    assert restored.key_points[0].text == attributed_key_point(raw)
