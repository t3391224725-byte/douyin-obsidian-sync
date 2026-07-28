import sqlite3
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from douyin_obsidian.models import DiscoveredVideo, VideoRecord, VideoStatus


SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
  video_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  first_seen TEXT NOT NULL,
  discovery_rank INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  note_path TEXT,
  content_hash TEXT
);
"""


class StateStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(SCHEMA)
        connection.close()

    def recover_interrupted(self) -> int:
        with sqlite3.connect(self.path) as connection:
            cursor = connection.execute(
                "UPDATE videos SET status = ? WHERE status = ?",
                (VideoStatus.PENDING.value, VideoStatus.PROCESSING.value),
            )
            recovered = cursor.rowcount
        connection.close()
        return recovered

    def upsert_discovered(self, videos: list[DiscoveredVideo]) -> set[str]:
        newly_inserted: set[str] = set()
        first_seen = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.path) as connection:
            for rank, video in enumerate(videos):
                exists = connection.execute(
                    "SELECT 1 FROM videos WHERE video_id = ?", (video.video_id,)
                ).fetchone()
                connection.execute(
                    """
                    INSERT INTO videos (video_id, title, url, first_seen, discovery_rank)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(video_id) DO UPDATE SET
                      title = excluded.title,
                      url = excluded.url,
                      discovery_rank = excluded.discovery_rank
                    """,
                    (video.video_id, video.title, video.url, first_seen, rank),
                )
                if exists is None:
                    newly_inserted.add(video.video_id)
        connection.close()
        return newly_inserted

    def claim_batch(
        self, new_ids: set[str], limit: int, max_attempts: int
    ) -> list[VideoRecord]:
        if limit <= 0:
            return []

        if new_ids:
            placeholders = ", ".join("?" for _ in new_ids)
            priority = f"CASE WHEN video_id IN ({placeholders}) THEN 0 ELSE 1 END"
            priority_parameters = tuple(new_ids)
        else:
            priority = "CASE WHEN 1 THEN 0 END"
            priority_parameters = ()

        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""
                SELECT * FROM videos
                WHERE status = ? AND attempts < ?
                ORDER BY {priority}, discovery_rank ASC, first_seen DESC, video_id ASC
                LIMIT ?
                """,
                (VideoStatus.PENDING.value, max_attempts, *priority_parameters, limit),
            ).fetchall()
            connection.executemany(
                "UPDATE videos SET status = ? WHERE video_id = ?",
                [(VideoStatus.PROCESSING.value, row["video_id"]) for row in rows],
            )
        connection.close()
        return [self._record(row, status=VideoStatus.PROCESSING) for row in rows]

    def mark_completed(self, video_id: str, note_path: str, content_hash: str) -> None:
        relative_path = self._relative_posix_path(note_path)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                UPDATE videos
                SET status = ?, note_path = ?, content_hash = ?, last_error = NULL
                WHERE video_id = ?
                """,
                (VideoStatus.COMPLETED.value, relative_path, content_hash, video_id),
            )
        connection.close()

    def mark_skipped(self, video_id: str, reason: str) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "UPDATE videos SET status = ?, last_error = ? WHERE video_id = ?",
                (VideoStatus.SKIPPED.value, reason[:500], video_id),
            )
        connection.close()

    def mark_failure(self, video_id: str, error: str, max_attempts: int) -> VideoStatus:
        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT attempts FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row is None:
                raise KeyError(video_id)
            attempts = row[0] + 1
            status = (
                VideoStatus.FAILED
                if attempts >= max_attempts
                else VideoStatus.PENDING
            )
            connection.execute(
                """
                UPDATE videos SET attempts = ?, status = ?, last_error = ?
                WHERE video_id = ?
                """,
                (attempts, status.value, error[:500], video_id),
            )
        connection.close()
        return status

    def completed_notes(self) -> list[VideoRecord]:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT * FROM videos
                WHERE status = ? AND note_path IS NOT NULL
                ORDER BY first_seen DESC, video_id ASC
                """,
                (VideoStatus.COMPLETED.value,),
            ).fetchall()
        connection.close()
        return [self._record(row) for row in rows]

    def claim_completed_for_regeneration(
        self, video_ids: list[str], max_attempts: int
    ) -> list[VideoRecord]:
        """Atomically reset and claim exactly the selected published rows."""
        selected = list(dict.fromkeys(video_ids))
        if not selected or any(
            not value
            or len(value) > 128
            or not value.isascii()
            or not value.isdigit()
            for value in selected
        ):
            raise ValueError("at least one bounded video id is required")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        placeholders = ", ".join("?" for _ in selected)
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT * FROM videos WHERE video_id IN ({placeholders})",
                selected,
            ).fetchall()
            by_id = {str(row["video_id"]): row for row in rows}
            if any(
                video_id not in by_id
                or by_id[video_id]["status"]
                not in {
                    VideoStatus.COMPLETED.value,
                    VideoStatus.PENDING.value,
                    VideoStatus.FAILED.value,
                    VideoStatus.PROCESSING.value,
                }
                or not by_id[video_id]["note_path"]
                or not by_id[video_id]["content_hash"]
                for video_id in selected
            ):
                raise ValueError("every selected video must have a published note")
            connection.execute(
                f"""
                UPDATE videos
                SET status = ?, attempts = 0, last_error = NULL
                WHERE video_id IN ({placeholders})
                """,
                (VideoStatus.PROCESSING.value, *selected),
            )
            claimed = connection.execute(
                f"SELECT * FROM videos WHERE video_id IN ({placeholders})",
                selected,
            ).fetchall()
            claimed_by_id = {str(row["video_id"]): row for row in claimed}
        return [self._record(claimed_by_id[video_id]) for video_id in selected]

    def restore_published_after_regeneration_failure(
        self,
        video_id: str,
        error: str,
        note_path: str,
        content_hash: str,
    ) -> None:
        """Restore the verified pre-regeneration publication metadata."""
        relative_path = self._relative_posix_path(note_path)
        if not content_hash:
            raise ValueError("content_hash must not be blank")
        with sqlite3.connect(self.path) as connection:
            cursor = connection.execute(
                """
                UPDATE videos
                SET status = ?, attempts = 0, last_error = ?,
                    note_path = ?, content_hash = ?
                WHERE video_id = ?
                """,
                (
                    VideoStatus.COMPLETED.value,
                    error[:500],
                    relative_path,
                    content_hash,
                    video_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(video_id)

    def pending_count(self, max_attempts: int) -> int:
        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM videos WHERE status = ? AND attempts < ?",
                (VideoStatus.PENDING.value, max_attempts),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def _record(row: sqlite3.Row, status: VideoStatus | None = None) -> VideoRecord:
        first_seen = datetime.fromisoformat(row["first_seen"])
        if first_seen.tzinfo is None:
            first_seen = first_seen.replace(tzinfo=timezone.utc)
        return VideoRecord(
            video_id=row["video_id"],
            title=row["title"],
            url=row["url"],
            first_seen=first_seen,
            discovery_rank=row["discovery_rank"],
            status=status or VideoStatus(row["status"]),
            attempts=row["attempts"],
            last_error=row["last_error"],
            note_path=row["note_path"],
            content_hash=row["content_hash"],
        )

    @staticmethod
    def _relative_posix_path(note_path: str) -> str:
        normalized = note_path.replace("\\", "/")
        posix_path = PurePosixPath(normalized)
        windows_path = PureWindowsPath(note_path)
        components = normalized.split("/")
        if (
            not normalized
            or normalized == "."
            or posix_path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or any(component in {".", ".."} for component in components)
        ):
            raise ValueError("note_path must be vault-relative")
        return str(posix_path)
