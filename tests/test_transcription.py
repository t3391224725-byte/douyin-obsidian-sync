from pathlib import Path

import pytest

from douyin_obsidian.transcription import EmptyTranscript, LocalTranscriber


class FakeSegment:
    def __init__(self, start: float, end: float, text: str, avg_logprob: float, no_speech_prob: float) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


class FakeWhisperModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def transcribe(self, audio_path: str, **kwargs: object):
        self.calls.append((audio_path, kwargs))
        return (
            iter(
                [
                    FakeSegment(0.0, 1.25, "  相变\n 温度  ", -0.2, 0.1),
                    FakeSegment(1.25, 2.5, " \t ", -0.2, 0.1),
                    FakeSegment(2.5, 4.0, "  模糊  内容 ", -1.5, 0.1),
                ]
            ),
            object(),
        )


def test_transcribe_normalizes_drops_empty_and_marks_low_probability_segments(tmp_path: Path) -> None:
    model = FakeWhisperModel()
    transcriber = LocalTranscriber(tmp_path / "models", model_factory=lambda: model)

    transcript = transcriber.transcribe(tmp_path / "audio.wav")

    assert [(segment.start, segment.end, segment.text, segment.uncertain) for segment in transcript] == [
        (0.0, 1.25, "相变 温度", False),
        (2.5, 4.0, "模糊 内容", True),
    ]
    assert model.calls == [
        (
            str(tmp_path / "audio.wav"),
            {"language": "zh", "vad_filter": True, "beam_size": 5},
        )
    ]


def test_transcribe_rejects_a_completely_empty_transcript(tmp_path: Path) -> None:
    class EmptyModel:
        def transcribe(self, *_: object, **__: object):
            return iter([FakeSegment(0.0, 1.0, "  \n ", -0.2, 0.1)]), object()

    transcriber = LocalTranscriber(tmp_path / "models", model_factory=EmptyModel)

    with pytest.raises(EmptyTranscript):
        transcriber.transcribe(tmp_path / "audio.wav")
