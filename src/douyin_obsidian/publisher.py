from __future__ import annotations

import hashlib
import os
import re
import tempfile
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from douyin_obsidian.config import AppConfig
from douyin_obsidian.models import OcrLine, PublishedNote, TranscriptSegment, VideoRecord, VideoStatus
from douyin_obsidian.summarizer import KnowledgeCard


FACTS_WARNING = "\u4ee5\u4e0b\u5185\u5bb9\u6765\u81ea\u539f\u89c6\u9891\uff0c\u672a\u7ecf\u5916\u90e8\u6838\u5b9e\u3002"
_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*]+')
_SEPARATORS = re.compile(r'[-\s]+')
_MONTH = re.compile(r"^\d{4}-\d{2}$")


def safe_filename(generated_on: date, title: str, video_id: str) -> str:
    """Return a legal, bounded filename that remains stable for one video/day."""
    suffix = f"-{video_id[-6:]}.md"
    prefix = generated_on.isoformat() + "-"
    cleaned_title = _INVALID_FILENAME.sub("-", title)
    cleaned_title = _SEPARATORS.sub("-", cleaned_title).strip("-. ") or "untitled"
    available = 179 - len(prefix) - len(suffix)
    cleaned_title = cleaned_title[:available].rstrip(". ") or "untitled"
    return f"{prefix}{cleaned_title}{suffix}"


def render_note(
    video: VideoRecord,
    card: KnowledgeCard,
    transcript: list[TranscriptSegment],
    ocr: list[OcrLine],
) -> str:
    """Render the complete, evidence-preserving Markdown card without metadata."""
    card = KnowledgeCard.model_validate(card.model_dump())
    lines = [
        f"# {video.title}",
        "",
        f"[\u539f\u89c6\u9891]({video.url})",
        "",
        "## \u5185\u5bb9\u6982\u8ff0",
        "",
        card.overview,
        "",
        "## \u5173\u952e\u89c2\u70b9",
        "",
        *_bullets(point.text for point in card.key_points),
        "",
        "## \u4e8b\u5b9e\u3001\u6570\u636e\u4e0e\u6848\u4f8b",
        "",
        FACTS_WARNING,
        "",
        *_bullets(point.text for point in card.facts),
        "",
        "## \u53ef\u884c\u52a8\u5efa\u8bae",
        "",
        *_bullets(card.actions),
        "",
        "## \u76f8\u5173\u77e5\u8bc6\u70b9",
        "",
        *_bullets(card.concepts),
        "",
        "<details>",
        "<summary>\u539f\u59cb\u8f6c\u5199\u4e0e OCR \u6587\u5b57</summary>",
        "",
        "### \u8bed\u97f3\u8f6c\u5199",
        "",
        *_transcript_lines(transcript),
        "",
        "### OCR \u6587\u5b57",
        "",
        *_ocr_lines(ocr),
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def publish_note(
    config: AppConfig,
    video: VideoRecord,
    card: KnowledgeCard,
    transcript: list[TranscriptSegment],
    ocr: list[OcrLine],
    generated_on: date,
) -> PublishedNote:
    content = render_note(video, card, transcript, ocr)
    filename = safe_filename(generated_on, video.title, video.video_id)
    path = config.notes_root / generated_on.strftime("%Y-%m") / filename
    _atomic_write(path, content)
    relative_path = path.relative_to(config.vault_root).as_posix()
    return PublishedNote(path, relative_path, hashlib.sha256(content.encode("utf-8")).hexdigest())


def rebuild_index(
    config: AppConfig, completed: list[VideoRecord], synced_at: datetime
) -> None:
    groups: dict[str, list[VideoRecord]] = {}
    for record in completed:
        if record.status is not VideoStatus.COMPLETED or record.note_path is None:
            continue
        relative = _vault_relative_path(record.note_path)
        month = relative.parent.name
        if _MONTH.fullmatch(month):
            groups.setdefault(month, []).append(record)

    lines = ["# \u6296\u97f3\u6536\u85cf\u7d22\u5f15", "", f"\u540c\u6b65\u65f6\u95f4\uff1a{synced_at.isoformat()}", ""]
    for month in sorted(groups, reverse=True):
        lines.extend([f"## {month}", ""])
        for record in sorted(
            groups[month], key=lambda item: _vault_relative_path(item.note_path or "").name, reverse=True
        ):
            relative = _vault_relative_path(record.note_path or "")
            lines.append(f"- [[{relative.as_posix()}|{record.title}]]")
        lines.append("")
    _atomic_write(config.index_path, "\n".join(lines))


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _vault_relative_path(value: str) -> PurePosixPath:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or ":" in path.parts[0]
    ):
        raise ValueError("note_path must be vault-relative")
    return path


def _bullets(items: object) -> list[str]:
    values = list(items)  # type: ignore[arg-type]
    return [f"- {value}" for value in values] or ["- \u65e0"]


def _transcript_lines(transcript: list[TranscriptSegment]) -> list[str]:
    return [
        f"- {_uncertain(segment.uncertain)}[{_timestamp(segment.start)}-{_timestamp(segment.end)}] {segment.text}"
        for segment in transcript
    ] or ["- \u65e0"]


def _ocr_lines(ocr: list[OcrLine]) -> list[str]:
    return [
        f"- {_uncertain(line.uncertain)}[{_timestamp(line.timestamp)}][\u7f6e\u4fe1\u5ea6 {line.confidence:.2f}] {line.text}"
        for line in ocr
    ] or ["- \u65e0"]


def _uncertain(uncertain: bool) -> str:
    return "\u3010\u4e0d\u786e\u5b9a\u3011" if uncertain else ""


def _timestamp(seconds: float) -> str:
    minutes, remainder = divmod(max(0, int(seconds)), 60)
    return f"{minutes:02d}:{remainder:02d}"
