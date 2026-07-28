from pathlib import Path

from douyin_obsidian.ocr import LocalOcr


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
