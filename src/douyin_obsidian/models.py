from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path


class VideoStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class DiscoveredVideo:
    video_id: str
    title: str
    url: str


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    title: str
    url: str
    first_seen: datetime
    discovery_rank: int
    status: VideoStatus
    attempts: int
    last_error: str | None
    note_path: str | None
    content_hash: str | None


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    uncertain: bool


@dataclass(frozen=True)
class OcrLine:
    timestamp: float
    text: str
    confidence: float
    uncertain: bool


@dataclass(frozen=True)
class PublishedNote:
    path: Path
    relative_path: str
    content_hash: str


@dataclass(frozen=True)
class ProcessResult:
    video_id: str
    status: VideoStatus
    note: PublishedNote | None
    error: str | None


@dataclass(frozen=True)
class RunSummary:
    discovered: int = 0
    newly_registered: int = 0
    claimed: int = 0
    completed: int = 0
    skipped: int = 0
    failed_this_run: int = 0
    pending: int = 0
    already_running: bool = False
