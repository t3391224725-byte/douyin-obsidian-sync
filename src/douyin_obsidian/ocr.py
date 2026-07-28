from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from douyin_obsidian.models import OcrLine


_RAPIDOCR_MODEL_FILES = {
    "Det.model_path": "PP-OCRv6_det_small.onnx",
    "Cls.model_path": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "Rec.model_path": "PP-OCRv6_rec_small.onnx",
}


class MalformedOcrOutput(ValueError):
    """Raised when RapidOCR returns incompatible text and confidence data."""


def rapidocr_model_params(models_dir: Path) -> dict[str, str]:
    """Resolve all RapidOCR files locally; never delegate missing files to its downloader."""
    root = models_dir / "rapidocr"
    paths = {key: root / filename for key, filename in _RAPIDOCR_MODEL_FILES.items()}
    missing = [path.name for path in paths.values() if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise FileNotFoundError(
            "RapidOCR local model files are missing: " + ", ".join(sorted(missing))
        )
    return {
        "Global.model_root_dir": str(root),
        **{key: str(path) for key, path in paths.items()},
    }


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _texts_and_scores(output: Any) -> tuple[list[str], list[float]]:
    if hasattr(output, "txts") and hasattr(output, "scores"):
        texts, scores = output.txts, output.scores
    elif isinstance(output, tuple) and len(output) >= 3:
        texts, scores = output[1], output[2]
    else:
        raise MalformedOcrOutput("RapidOCR returned an unsupported output format")
    if texts is None and scores is None:
        return [], []
    if texts is None or scores is None:
        raise MalformedOcrOutput("RapidOCR text and score output must both be present")
    normalized_texts, normalized_scores = list(texts), list(scores)
    if len(normalized_texts) != len(normalized_scores):
        raise MalformedOcrOutput("RapidOCR text and score output lengths must match")
    return normalized_texts, normalized_scores


class LocalOcr:
    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._models_dir = models_dir
        self._engine_factory = engine_factory
        self._engine: Any | None = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            if self._engine_factory is not None:
                self._engine = self._engine_factory()
            else:
                if self._models_dir is None:
                    raise ValueError("models_dir is required when no OCR engine_factory is provided")
                params = rapidocr_model_params(self._models_dir)
                from rapidocr import RapidOCR

                self._engine = RapidOCR(params=params)
        return self._engine

    def extract(self, frames: list[Path], interval_seconds: int) -> list[OcrLine]:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if not frames:
            return []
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
