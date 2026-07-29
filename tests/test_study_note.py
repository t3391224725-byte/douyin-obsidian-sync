from __future__ import annotations

import pytest
from pydantic import ValidationError

from douyin_obsidian.study_note import (
    EvidenceEntry,
    GroundedSummaryItem,
    StudyNote,
)


def evidence(evidence_id: int = 4, *, uncertain: bool = False) -> EvidenceEntry:
    return EvidenceEntry(
        evidence_id=evidence_id,
        source="transcript",
        text="原始证据",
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
        evidence=[evidence()],
    )

    restored = StudyNote.model_validate(note.model_dump())

    assert restored == note
    assert restored.core_problem is not None
    assert restored.core_problem.text == raw
