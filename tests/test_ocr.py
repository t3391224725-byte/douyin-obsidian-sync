from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from douyin_obsidian.ocr import LocalOcr, MalformedOcrOutput


class FakeOutput:
    txts = ["相变温度 727℃", "相变温度 727℃", "模糊值"]
    scores = [0.96, 0.94, 0.41]


class FakeRapidOcr:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, frame: str) -> FakeOutput:
        self.calls.append(frame)
        return FakeOutput()


def test_extract_deduplicates_adjacent_frames_and_marks_low_confidence(tmp_path: Path) -> None:
    engine = FakeRapidOcr()
    frames = [tmp_path / "000001.jpg", tmp_path / "000002.jpg"]
    ocr = LocalOcr(engine_factory=lambda: engine)

    lines = ocr.extract(frames, interval_seconds=5)

    assert [(line.timestamp, line.text, line.confidence, line.uncertain) for line in lines] == [
        (0.0, "相变温度 727℃", 0.96, False),
        (0.0, "模糊值", 0.41, True),
    ]
    assert engine.calls == [str(frame) for frame in frames]


def test_extract_supports_legacy_tuple_output(tmp_path: Path) -> None:
    class LegacyRapidOcr:
        def __call__(self, _: str):
            return [], ["  遗留  输出  "], [0.75]

    lines = LocalOcr(engine_factory=LegacyRapidOcr).extract([tmp_path / "000001.jpg"], 3)

    assert [(line.timestamp, line.text, line.confidence, line.uncertain) for line in lines] == [
        (0.0, "遗留 输出", 0.75, False)
    ]


def test_extract_allows_current_empty_output(tmp_path: Path) -> None:
    class EmptyOutput:
        txts = None
        scores = None

    assert LocalOcr(engine_factory=lambda: lambda _: EmptyOutput()).extract([tmp_path / "frame.jpg"], 1) == []


@pytest.mark.parametrize(
    ("txts", "scores"),
    [(["text"], None), (None, [0.9]), (["text"], [0.9, 0.8])],
)
def test_extract_rejects_malformed_current_output(
    tmp_path: Path, txts: list[str] | None, scores: list[float] | None
) -> None:
    output = SimpleNamespace(txts=txts, scores=scores)

    with pytest.raises(MalformedOcrOutput, match="text and score"):
        LocalOcr(engine_factory=lambda: lambda _: output).extract([tmp_path / "frame.jpg"], 1)


def test_extract_empty_frames_does_not_initialize_backend_and_validates_interval() -> None:
    initialized = False

    def factory() -> object:
        nonlocal initialized
        initialized = True
        return object()

    ocr = LocalOcr(engine_factory=factory)

    assert ocr.extract([], 1) == []
    assert not initialized
    with pytest.raises(ValueError, match="interval_seconds"):
        ocr.extract([], 0)
    assert not initialized


def test_default_engine_uses_explicit_runtime_model_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: dict[str, object] = {}

    class ConstructorEngine:
        def __init__(self, **kwargs: object) -> None:
            received.update(kwargs)

    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=ConstructorEngine))

    LocalOcr(tmp_path / "models")._get_engine()

    assert received == {"params": {"Global.model_root_dir": str(tmp_path / "models" / "rapidocr")}}
