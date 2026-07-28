from dataclasses import dataclass
from datetime import datetime
from enum import Enum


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
