from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from douyin_obsidian.models import OcrLine


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _texts_and_scores(output: Any) -> tuple[list[str], list[float]]:
    if hasattr(output, "txts") and hasattr(output, "scores"):
        return list(output.txts), list(output.scores)
    if isinstance(output, tuple) and len(output) >= 3:
        return list(output[1]), list(output[2])
    raise TypeError("RapidOCR returned an unsupported output format")


class LocalOcr:
    def __init__(self, *, engine_factory: Callable[[], Any] | None = None) -> None:
        self._engine_factory = engine_factory
        self._engine: Any | None = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            if self._engine_factory is not None:
                self._engine = self._engine_factory()
            else:
                from rapidocr import RapidOCR

                self._engine = RapidOCR()
        return self._engine

    def extract(self, frames: list[Path], interval_seconds: int) -> list[OcrLine]:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        lines: list[OcrLine] = []
        recent_frames: dict[str, int] = {}
        engine = self._get_engine()
        for frame_index, frame in enumerate(frames):
            texts, scores = _texts_and_scores(engine(str(frame)))
            for text, score in zip(texts, scores, strict=True):
                normalized = _normalize_whitespace(text)
                confidence = float(score)
                if not normalized or confidence < 0.35:
                    continue
                if frame_index - recent_frames.get(normalized, -3) <= 2:
                    continue
                recent_frames[normalized] = frame_index
                lines.append(
                    OcrLine(
                        timestamp=float(frame_index * interval_seconds),
                        text=normalized,
                        confidence=confidence,
                        uncertain=confidence < 0.60,
                    )
                )
        return lines
