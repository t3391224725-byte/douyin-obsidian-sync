import json

import httpx
import pytest
from pydantic import ValidationError

from douyin_obsidian.models import OcrLine, TranscriptSegment
from douyin_obsidian.summarizer import OllamaSummarizer, UngroundedOutput


def _card(*, evidence: str = "钢在加热后会发生相变。", key_text: str = "视频作者认为加热会引起相变。") -> dict[str, object]:
    return {
        "overview": "视频说明了钢加热时的相变。",
        "key_points": [{"text": key_text, "evidence": evidence}],
        "facts": [],
        "actions": ["记录加热温度与组织变化。"],
        "concepts": ["相变"],
    }


def _inputs() -> tuple[list[TranscriptSegment], list[OcrLine]]:
    return (
        [TranscriptSegment(0, 5, "钢在加热后会发生相变。", False)],
        [OcrLine(10, "加热温度 800°C", 0.94, False)],
    )


def _summarizer(handler: httpx.MockTransport) -> OllamaSummarizer:
    return OllamaSummarizer(
        "http://127.0.0.1:11434",
        client=httpx.Client(transport=handler),
    )


def test_summarize_sends_structured_request_to_configured_loopback_url() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"message": {"content": json.dumps(_card())}})

    transcript, ocr = _inputs()
    card = _summarizer(httpx.MockTransport(handler)).summarize("相变", transcript, ocr)

    assert card.key_points[0].evidence == "钢在加热后会发生相变。"
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "http://127.0.0.1:11434/api/chat"
    body = json.loads(request.content)
    assert body["model"] == "qwen3:4b-instruct"
    assert body["stream"] is False
    assert body["format"]["type"] == "object"
    assert "tools" not in body
    assert not any("web" in key.lower() for key in body)
    assert "[语音 00:00-00:05]" in body["messages"][1]["content"]
    assert "[画面 00:10][置信度 0.94]" in body["messages"][1]["content"]


def test_summarize_rejects_missing_required_sections_after_one_retry() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        response = _card()
        response.pop("actions")
        return httpx.Response(200, json={"message": {"content": json.dumps(response)}})

    transcript, ocr = _inputs()
    with pytest.raises(ValidationError):
        _summarizer(httpx.MockTransport(handler)).summarize("相变", transcript, ocr)
    assert calls == 2


def test_summarize_rejects_key_point_evidence_absent_from_input_after_one_retry() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(_card(evidence="凭空出现的证据"))}},
        )

    transcript, ocr = _inputs()
    with pytest.raises(UngroundedOutput):
        _summarizer(httpx.MockTransport(handler)).summarize("相变", transcript, ocr)
    assert calls == 2


def test_summarize_does_not_treat_the_title_as_grounding_evidence() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(_card(evidence="标题专用证据"))}},
        )

    transcript, ocr = _inputs()
    with pytest.raises(UngroundedOutput):
        _summarizer(httpx.MockTransport(handler)).summarize("标题专用证据", transcript, ocr)


@pytest.mark.parametrize("field", ["text", "evidence"])
def test_summarize_rejects_empty_grounded_point_fields_after_one_retry(field: str) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        response = _card()
        response["key_points"] = [{"text": "视频作者认为加热会引起相变。", "evidence": "钢在加热后会发生相变。"}]
        response["key_points"][0][field] = " \n\t "  # type: ignore[index]
        return httpx.Response(200, json={"message": {"content": json.dumps(response)}})

    transcript, ocr = _inputs()
    with pytest.raises(ValidationError):
        _summarizer(httpx.MockTransport(handler)).summarize("相变", transcript, ocr)
    assert calls == 2


@pytest.mark.parametrize("url", ["https://localhost:11434", "http://ollama.example.test"])
def test_summarizer_rejects_non_loopback_ollama_urls(url: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        OllamaSummarizer(url, client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))))
