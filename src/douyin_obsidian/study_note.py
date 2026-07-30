from __future__ import annotations

import re
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


CORE_PROBLEM_ABSENT = "视频未明确提出核心问题。"
CONCLUSION_ABSENT = "视频未明确给出结论。"
ACTIONS_ABSENT = "视频未给出明确建议。"
EXTRACTIVE_NOTICE = "本笔记为摘录式回退，内容保持原文表达。"
EvidenceId = Annotated[int, Field(strict=True, ge=0)]
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")


def normalize_published_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = "".join(
        character
        for character in normalized
        if unicodedata.category(character) not in {"Cc", "Cf"}
    )
    return re.sub(r"\s+", " ", _CONTROL_CHARACTERS.sub("", normalized)).strip()


def attributed_key_point(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("key point text must not be blank")
    text = re.sub(r"^(?:视频作者认为\s*[:：]?\s*)+", "", text)
    if not text:
        return "视频作者认为："
    return f"视频作者认为：{text}"


class EvidenceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: EvidenceId
    source: Literal["transcript", "ocr"]
    text: str = Field(min_length=1)
    start: float | None = None
    end: float | None = None
    timestamp: float | None = None
    uncertain: bool = False
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("evidence text must not be blank")
        return value

    @model_validator(mode="after")
    def metadata_matches_source(self) -> "EvidenceEntry":
        if self.source == "transcript":
            if self.start is None or self.end is None:
                raise ValueError("transcript evidence requires start and end")
        elif self.timestamp is None or self.confidence is None:
            raise ValueError("OCR evidence requires timestamp and confidence")
        return self


class GroundedSummaryItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=5)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not normalize_published_text(value):
            raise ValueError(
                "summary text must remain visible after publication normalization"
            )
        return value

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_must_be_unique(cls, values: list[int]) -> list[int]:
        if len(values) != len(set(values)):
            raise ValueError("summary item evidence identifiers must be unique")
        return values


class StudyNote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["summary", "extractive"]
    core_problem: GroundedSummaryItem | None
    reasoning_steps: list[GroundedSummaryItem] = Field(min_length=0, max_length=5)
    key_points: list[GroundedSummaryItem] = Field(min_length=1, max_length=7)
    conclusion: GroundedSummaryItem | None
    actions: list[GroundedSummaryItem] = Field(min_length=0, max_length=10)
    evidence: list[EvidenceEntry] = Field(min_length=1)

    @field_validator("key_points")
    @classmethod
    def attribute_key_points(
        cls, values: list[GroundedSummaryItem]
    ) -> list[GroundedSummaryItem]:
        return [
            value.model_copy(update={"text": attributed_key_point(value.text)})
            for value in values
        ]

    def iter_items(self) -> list[GroundedSummaryItem]:
        return [
            *([self.core_problem] if self.core_problem is not None else []),
            *self.reasoning_steps,
            *self.key_points,
            *([self.conclusion] if self.conclusion is not None else []),
            *self.actions,
        ]

    @model_validator(mode="after")
    def references_must_resolve(self) -> "StudyNote":
        ids = [entry.evidence_id for entry in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence identifiers must be unique")
        items = self.iter_items()
        first_use = list(
            dict.fromkeys(
                evidence_id
                for item in items
                for evidence_id in item.evidence_ids
            )
        )
        if not set(first_use) <= set(ids):
            raise ValueError("referenced evidence is absent from the note catalog")
        if ids != first_use:
            raise ValueError(
                "evidence catalog must exactly match first-use identifier order"
            )
        if self.mode == "extractive":
            self._validate_extractive_items()
        return self

    def _validate_extractive_items(self) -> None:
        by_id = {entry.evidence_id: entry for entry in self.evidence}
        non_key_points = [
            *([self.core_problem] if self.core_problem is not None else []),
            *self.reasoning_steps,
            *([self.conclusion] if self.conclusion is not None else []),
            *self.actions,
        ]
        for item in non_key_points:
            if (
                len(item.evidence_ids) != 1
                or item.text != by_id[item.evidence_ids[0]].text
            ):
                raise ValueError(
                    "extractive items must exactly copy one evidence entry"
                )
        for item in self.key_points:
            if (
                len(item.evidence_ids) != 1
                or item.text
                != attributed_key_point(by_id[item.evidence_ids[0]].text)
            ):
                raise ValueError(
                    "extractive key points must attribute exactly one evidence entry"
                )
