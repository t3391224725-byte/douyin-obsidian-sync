from __future__ import annotations

import hashlib
import html
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from douyin_obsidian.config import AppConfig
from douyin_obsidian.models import OcrLine, PublishedNote, TranscriptSegment, VideoRecord, VideoStatus
from douyin_obsidian.study_note import (
    ACTIONS_ABSENT,
    CONCLUSION_ABSENT,
    CORE_PROBLEM_ABSENT,
    EXTRACTIVE_NOTICE,
    EvidenceEntry,
    GroundedSummaryItem,
    StudyNote,
)

_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*]+')
_SEPARATORS = re.compile(r'[-\s]+')
_MONTH = re.compile(r"^\d{4}-\d{2}$")
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{number}" for number in range(1, 10)), *(f"LPT{number}" for number in range(1, 10))}
_MAX_VIDEO_ID_LENGTH = 128
_REPARSE_POINT = 0x400


@dataclass(frozen=True)
class PublishedNoteSnapshot:
    path: Path
    relative_path: str
    content_hash: str
    content: bytes


def safe_filename(generated_on: date, title: str, video_id: str) -> str:
    """Return a legal, bounded filename that remains stable for one video/day."""
    video_id = _validated_video_id(video_id)
    digest = hashlib.sha256(video_id.encode("ascii")).hexdigest()[:10]
    suffix = f"-{digest}-{video_id[-6:]}.md"
    prefix = generated_on.isoformat() + "-"
    cleaned_title = _INVALID_FILENAME.sub("-", _normalized_text(title))
    cleaned_title = _SEPARATORS.sub("-", cleaned_title).strip("-. ") or "untitled"
    if cleaned_title.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        cleaned_title = f"{cleaned_title}-note"
    available = 179 - _utf16_units(prefix) - _utf16_units(suffix)
    cleaned_title = _truncate_utf16(cleaned_title, available).rstrip(". ") or "untitled"
    return f"{prefix}{cleaned_title}{suffix}"


def _utf16_units(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def _truncate_utf16(value: str, maximum_units: int) -> str:
    units = 0
    end = 0
    for end, character in enumerate(value, start=1):
        next_units = _utf16_units(character)
        if units + next_units > maximum_units:
            return value[: end - 1]
        units += next_units
    return value


def find_published_note(config: AppConfig, video: VideoRecord) -> PublishedNote | None:
    """Find the one valid atomically-published note for a full video id.

    The digest in ``safe_filename`` makes this safe even where the visible six-digit
    suffix collides.  A malformed or ambiguous match is never reconciled silently.
    """
    video_id = _validated_video_id(video.video_id)
    digest = hashlib.sha256(video_id.encode("ascii")).hexdigest()[:10]
    suffix = f"-{digest}-{video_id[-6:]}.md"
    root = config.notes_root
    if not root.exists() or root.is_symlink():
        return None
    resolved_root = root.resolve(strict=True)
    expected_link = f"[原视频](https://www.douyin.com/video/{video_id})"
    matches: list[Path] = []
    for path in root.rglob(f"*{suffix}"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            resolved = path.resolve(strict=True)
            relative = resolved.relative_to(resolved_root)
        except ValueError:
            continue
        if len(relative.parts) == 2 and _MONTH.fullmatch(relative.parts[0]) and resolved.name.endswith(suffix):
            try:
                content = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if expected_link in content:
                matches.append(resolved)
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("multiple published notes match one video id")
    path = matches[0]
    relative_path = path.relative_to(config.vault_root.resolve(strict=True)).as_posix()
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return PublishedNote(path=path, relative_path=relative_path, content_hash=content_hash)


def render_note(
    video: VideoRecord,
    card: StudyNote,
    transcript: list[TranscriptSegment],
    ocr: list[OcrLine],
) -> str:
    """Render a study note and its supporting excerpts without metadata."""
    video_id = _validated_video_id(video.video_id)
    note = StudyNote.model_validate(card.model_dump())
    labels = _evidence_labels(note)
    lines = [
        f"# {_markdown_text(video.title)}",
        "",
        f"[\u539f\u89c6\u9891](https://www.douyin.com/video/{video_id})",
        "",
        *([f"> {EXTRACTIVE_NOTICE}", ""] if note.mode == "extractive" else []),
        "## 核心问题",
        "",
        (
            _summary_item(note.core_problem, note, labels)
            if note.core_problem is not None
            else CORE_PROBLEM_ABSENT
        ),
        "",
        "## 论证思路",
        "",
        *[
            f"{index}. {_summary_item(item, note, labels)}"
            for index, item in enumerate(note.reasoning_steps, start=1)
        ],
        "",
        "## 关键观点",
        "",
        *[
            f"- {_summary_item(item, note, labels)}"
            for item in note.key_points
        ],
        "",
        "## 结论",
        "",
        (
            _summary_item(note.conclusion, note, labels)
            if note.conclusion is not None
            else CONCLUSION_ABSENT
        ),
        "",
        "## 可执行建议",
        "",
        *(
            [f"- {_summary_item(item, note, labels)}" for item in note.actions]
            or [ACTIONS_ABSENT]
        ),
        "",
        "## 观点依据",
        "",
        *[
            _evidence_line(entry, labels[entry.evidence_id])
            for entry in note.evidence
        ],
        "",
    ]
    return "\n".join(lines)


def publish_note(
    config: AppConfig,
    video: VideoRecord,
    card: StudyNote,
    transcript: list[TranscriptSegment],
    ocr: list[OcrLine],
    generated_on: date,
    *,
    existing_relative_path: str | None = None,
) -> PublishedNote:
    content = render_note(video, card, transcript, ocr)
    if existing_relative_path is None:
        filename = safe_filename(generated_on, video.title, video.video_id)
        path = config.notes_root / generated_on.strftime("%Y-%m") / filename
    else:
        relative = _index_note_path(config, existing_relative_path)
        video_id = _validated_video_id(video.video_id)
        digest = hashlib.sha256(video_id.encode("ascii")).hexdigest()[:10]
        expected_suffix = f"-{digest}-{video_id[-6:]}.md"
        if relative is None or not relative.name.endswith(expected_suffix):
            raise ValueError("existing note path does not match the selected video")
        path = config.vault_root.joinpath(*relative.parts)
    _atomic_write(config.vault_root, path, content)
    relative_path = path.relative_to(config.vault_root).as_posix()
    return PublishedNote(path, relative_path, hashlib.sha256(content.encode("utf-8")).hexdigest())


def _evidence_labels(note: StudyNote) -> dict[int, int]:
    return {
        entry.evidence_id: index
        for index, entry in enumerate(note.evidence, start=1)
    }


def _summary_item(
    item: GroundedSummaryItem,
    note: StudyNote,
    labels: dict[int, int],
) -> str:
    by_id = {entry.evidence_id: entry for entry in note.evidence}
    uncertain = any(by_id[value].uncertain for value in item.evidence_ids)
    marker = "【依据含不确定识别】" if uncertain else ""
    citations = "".join(f" [证据 {labels[value]}]" for value in item.evidence_ids)
    return f"{marker}{_markdown_text(item.text)}{citations}"


def _evidence_line(entry: EvidenceEntry, label: int) -> str:
    uncertain = "【不确定】" if entry.uncertain else ""
    if entry.source == "transcript":
        location = (
            f"[语音 {_timestamp(entry.start or 0)}-{_timestamp(entry.end or 0)}]"
        )
    else:
        location = (
            f"[画面 {_timestamp(entry.timestamp or 0)}]"
            f"[置信度 {entry.confidence or 0:.2f}]"
        )
    return f"- [证据 {label}]{uncertain}{location} {_markdown_text(entry.text)}"


def snapshot_published_note(
    config: AppConfig, video: VideoRecord
) -> PublishedNoteSnapshot:
    """Read and verify the exact publication that a regeneration may replace."""
    if video.note_path is None or video.content_hash is None:
        raise ValueError("published note metadata is required")
    relative = _index_note_path(config, video.note_path)
    video_id = _validated_video_id(video.video_id)
    digest = hashlib.sha256(video_id.encode("ascii")).hexdigest()[:10]
    expected_suffix = f"-{digest}-{video_id[-6:]}.md"
    if relative is None or not relative.name.endswith(expected_suffix):
        raise ValueError("existing note path does not match the selected video")
    path = config.vault_root.joinpath(*relative.parts)
    _validate_existing_vault_file(config.vault_root, path)
    content = path.read_bytes()
    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != video.content_hash:
        raise ValueError("stored published note hash does not match file")
    return PublishedNoteSnapshot(path, relative.as_posix(), actual_hash, content)


def restore_published_note(
    config: AppConfig, snapshot: PublishedNoteSnapshot
) -> None:
    """Atomically restore verified pre-regeneration bytes to their original path."""
    relative = _index_note_path(config, snapshot.relative_path)
    expected_path = (
        config.vault_root.joinpath(*relative.parts) if relative is not None else None
    )
    if expected_path is None or expected_path != snapshot.path:
        raise ValueError("published note snapshot path is invalid")
    if hashlib.sha256(snapshot.content).hexdigest() != snapshot.content_hash:
        raise ValueError("published note snapshot hash is invalid")
    _atomic_write_bytes(config.vault_root, snapshot.path, snapshot.content)


def rebuild_index(
    config: AppConfig, completed: list[VideoRecord], synced_at: datetime
) -> None:
    groups: dict[str, list[VideoRecord]] = {}
    for record in completed:
        if record.status is not VideoStatus.COMPLETED or record.note_path is None:
            continue
        relative = _index_note_path(config, record.note_path)
        if relative is not None:
            groups.setdefault(relative.parent.name, []).append(record)

    lines = ["# \u6296\u97f3\u6536\u85cf\u7d22\u5f15", "", f"\u540c\u6b65\u65f6\u95f4\uff1a{synced_at.isoformat()}", ""]
    for month in sorted(groups, reverse=True):
        lines.extend([f"## {month}", ""])
        for record in sorted(
            groups[month], key=lambda item: _index_note_path(config, item.note_path or "").name if _index_note_path(config, item.note_path or "") else "", reverse=True
        ):
            relative = _index_note_path(config, record.note_path or "")
            if relative is not None:
                lines.append(f"- [[{_obsidian_link_value(relative.as_posix())}|{_obsidian_link_value(record.title)}]]")
        lines.append("")
    _atomic_write(config.vault_root, config.index_path, "\n".join(lines))


def _atomic_write(vault_root: Path, path: Path, content: str) -> None:
    _atomic_write_bytes(vault_root, path, content.encode("utf-8"))


def _atomic_write_bytes(vault_root: Path, path: Path, content: bytes) -> None:
    vault_root.mkdir(parents=True, exist_ok=True)
    vault = vault_root.resolve(strict=True)
    _reject_reparse_point(vault_root)
    _safe_vault_parent(vault, path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        _safe_vault_parent(vault, path)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_existing_vault_file(vault_root: Path, path: Path) -> None:
    vault = vault_root.resolve(strict=True)
    try:
        relative = path.relative_to(vault)
    except ValueError as error:
        raise ValueError("published note must stay under vault") from error
    current = vault
    _reject_reparse_point(current)
    for component in relative.parts:
        current = current / component
        if not current.exists() and not current.is_symlink():
            raise ValueError("published note file does not exist")
        _reject_reparse_point(current)
    if not path.is_file():
        raise ValueError("published note path is not a file")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(vault):
        raise ValueError("published note must stay under vault")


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


def _index_note_path(config: AppConfig, value: str) -> PurePosixPath | None:
    try:
        path = _vault_relative_path(value)
        prefix = PurePosixPath(config.notes_root.relative_to(config.vault_root).as_posix())
    except ValueError:
        return None
    remainder = path.parts[len(prefix.parts) :]
    if path.parts[: len(prefix.parts)] != prefix.parts or len(remainder) != 2:
        return None
    month, filename = remainder
    if not _MONTH.fullmatch(month) or not filename.endswith(".md") or filename == ".md":
        return None
    return path


def _safe_vault_parent(vault: Path, path: Path) -> None:
    try:
        relative = path.relative_to(vault)
    except ValueError as error:
        raise ValueError("write path must stay under vault") from error
    current = vault
    for component in relative.parent.parts:
        current = current / component
        if current.exists() or current.is_symlink():
            _reject_reparse_point(current)
        else:
            current.mkdir()
            _reject_reparse_point(current)
    _reject_reparse_point(path)
    resolved_parent = path.parent.resolve(strict=True)
    if not resolved_parent.is_relative_to(vault):
        raise ValueError("write path must stay under vault")


def _reject_reparse_point(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    if path.is_symlink() or attributes & _REPARSE_POINT:
        raise ValueError("vault write path contains a reparse point")


def _validated_video_id(video_id: str) -> str:
    if not video_id.isascii() or not video_id.isdigit() or len(video_id) > _MAX_VIDEO_ID_LENGTH:
        raise ValueError("video_id must be a bounded string of digits")
    return video_id


def _normalized_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = "".join(character for character in normalized if unicodedata.category(character) not in {"Cc", "Cf"})
    return re.sub(r"\s+", " ", _CONTROL_CHARACTERS.sub("", normalized)).strip()


def _markdown_text(value: str) -> str:
    normalized = html.escape(_normalized_text(value), quote=False)
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|:])", r"\\\1", normalized)


def _obsidian_link_value(value: str) -> str:
    return (
        html.escape(_normalized_text(value), quote=False)
        .replace("[", "&#91;")
        .replace("]", "&#93;")
        .replace("|", "&#124;")
        .replace("#", "&#35;")
    )


def _timestamp(seconds: float) -> str:
    minutes, remainder = divmod(max(0, int(seconds)), 60)
    return f"{minutes:02d}:{remainder:02d}"
