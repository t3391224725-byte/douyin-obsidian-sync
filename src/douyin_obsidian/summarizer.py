from __future__ import annotations

import ipaddress
import json
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from douyin_obsidian.models import OcrLine, TranscriptSegment


SYSTEM_PROMPT = """你是视频知识卡片整理器。只能依据提供的语音转写和 OCR 文字，不得补充外部事实。关键观点必须写成“视频作者认为……”。事实、数据和案例只是原视频陈述，不能写成已核实事实。每个关键观点和事实都必须附一段来自输入的原文 evidence；不确定内容必须明确标注“不确定”。没有明确可行动建议时，actions 只返回“视频未提出明确建议”。不要生成作者、日期、标签或参考资料。"""


class GroundedPoint(BaseModel):
    text: str
    evidence: str

    @field_validator("text", "evidence")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace")
        return value


class KnowledgeCard(BaseModel):
    overview: str
    key_points: list[GroundedPoint] = Field(min_length=1, max_length=7)
    facts: list[GroundedPoint] = Field(min_length=0, max_length=20)
    actions: list[str] = Field(min_length=1, max_length=10)
    concepts: list[str] = Field(min_length=0, max_length=10)

    @field_validator("overview")
    @classmethod
    def overview_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace")
        return value


class UngroundedOutput(ValueError):
    """A model response cited text that does not occur in the supplied input."""


class MalformedOutput(ValueError):
    """The Ollama response did not contain a valid structured card."""


class OllamaSummarizer:
    def __init__(self, ollama_url: str, *, client: httpx.Client | None = None) -> None:
        self._ollama_url = self._validate_loopback_url(ollama_url)
        self._client = client or httpx.Client()

    def summarize(
        self,
        title: str,
        transcript: list[TranscriptSegment],
        ocr: list[OcrLine],
    ) -> KnowledgeCard:
        source_text = self._serialize_input(title, transcript, ocr)
        evidence_text = self._serialize_evidence_sources(transcript, ocr)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": source_text},
        ]
        last_error: ValidationError | UngroundedOutput | MalformedOutput | None = None

        for attempt in range(2):
            try:
                card = self._request_card(messages)
                self._validate_evidence(card, evidence_text)
                return card
            except (ValidationError, UngroundedOutput, MalformedOutput) as error:
                last_error = error
                if attempt == 0:
                    messages.append(
                        {
                            "role": "user",
                            "content": "上一次输出格式不正确或证据未出现在输入中。请只返回符合 schema 且每条 evidence 均可在输入中找到的 JSON。",
                        }
                    )

        assert last_error is not None
        raise last_error

    def _request_card(self, messages: list[dict[str, str]]) -> KnowledgeCard:
        response = self._client.post(
            f"{self._ollama_url}/api/chat",
            json={
                "model": "qwen3:4b-instruct",
                "stream": False,
                "format": KnowledgeCard.model_json_schema(),
                "messages": messages,
            },
        )
        response.raise_for_status()
        try:
            content = response.json()["message"]["content"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise MalformedOutput("Ollama response lacks message.content") from error
        if not isinstance(content, str):
            raise MalformedOutput("Ollama message.content must be a JSON string")
        return KnowledgeCard.model_validate_json(content)

    @staticmethod
    def _validate_evidence(card: KnowledgeCard, source_text: str) -> None:
        normalized_source = _normalize_whitespace(source_text)
        for point in [*card.key_points, *card.facts]:
            if _normalize_whitespace(point.evidence) not in normalized_source:
                raise UngroundedOutput("grounded point evidence is absent from transcript/OCR")

    @staticmethod
    def _serialize_input(
        title: str,
        transcript: list[TranscriptSegment],
        ocr: list[OcrLine],
    ) -> str:
        return f"视频标题：{title}\n{OllamaSummarizer._serialize_evidence_sources(transcript, ocr)}"

    @staticmethod
    def _serialize_evidence_sources(
        transcript: list[TranscriptSegment], ocr: list[OcrLine]
    ) -> str:
        lines = ["语音转写："]
        lines.extend(
            f"[语音 {_format_timestamp(segment.start)}-{_format_timestamp(segment.end)}]"
            f"{'[不确定]' if segment.uncertain else ''} {segment.text}"
            for segment in transcript
        )
        lines.append("OCR 文字：")
        lines.extend(
            f"[画面 {_format_timestamp(line.timestamp)}][置信度 {line.confidence:.2f}] {line.text}"
            for line in ocr
        )
        return "\n".join(lines)

    @staticmethod
    def _validate_loopback_url(ollama_url: str) -> str:
        parsed = urlparse(ollama_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("ollama_url must be an HTTP loopback URL")
        hostname = parsed.hostname.lower()
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = hostname == "localhost"
        if not is_loopback:
            raise ValueError("ollama_url must use a loopback host")
        return ollama_url.rstrip("/")


def _format_timestamp(seconds: float) -> str:
    whole_seconds = int(seconds)
    return f"{whole_seconds // 60:02d}:{whole_seconds % 60:02d}"


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
