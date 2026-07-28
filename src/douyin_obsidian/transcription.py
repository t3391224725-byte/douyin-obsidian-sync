from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from douyin_obsidian.models import TranscriptSegment


class EmptyTranscript(RuntimeError):
    """Raised when local speech recognition returns no usable text."""


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


class LocalTranscriber:
    def __init__(
        self,
        models_dir: Path,
        *,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._models_dir = models_dir
        self._model_factory = model_factory
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory()
            else:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    "small",
                    device="cpu",
                    compute_type="int8",
                    download_root=str(self._models_dir / "whisper"),
                    local_files_only=True,
                )
        return self._model

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        segments, _ = self._get_model().transcribe(
            str(audio_path),
            language="zh",
            vad_filter=True,
            beam_size=5,
        )
        transcript = [
            TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=text,
                uncertain=segment.avg_logprob < -1.0 or segment.no_speech_prob > 0.6,
            )
            for segment in segments
            if (text := _normalize_whitespace(segment.text))
        ]
        if not transcript:
            raise EmptyTranscript("speech recognition returned no usable transcript")
        return transcript
