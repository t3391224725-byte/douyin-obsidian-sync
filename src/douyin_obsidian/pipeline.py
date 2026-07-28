"""Serial, resumable orchestration.  All dependencies are injectable for tests."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import portalocker

from douyin_obsidian.browser import BrowserSession
from douyin_obsidian.collector import collect_recent
from douyin_obsidian.config import AppConfig, validate_collection_url
from douyin_obsidian.media import UnsupportedContent, download_media, extract_audio, extract_frames, resolve_media_url
from douyin_obsidian.logging_utils import configure_logging
from douyin_obsidian.models import ProcessResult, RunSummary, VideoRecord, VideoStatus
from douyin_obsidian.ocr import LocalOcr, rapidocr_model_params
from douyin_obsidian.publisher import (
    find_published_note,
    publish_note,
    rebuild_index,
    restore_published_note,
    snapshot_published_note,
)
from douyin_obsidian.state import StateStore
from douyin_obsidian.summarizer import OllamaSummarizer
from douyin_obsidian.transcription import LocalTranscriber


@dataclass(frozen=True)
class Services:
    state: Any
    browser_factory: Callable[[AppConfig], Any]
    collector: Any
    media: Any
    transcriber: Any
    ocr: Any
    summarizer: Any
    publisher: Any


def _invoke(service: Any, name: str, *args: Any) -> Any:
    method = getattr(service, name, None)
    return method(*args) if callable(method) else service(*args)


def _cleanup_temp(temp_root: Path, target: Path) -> None:
    root = temp_root.resolve()
    resolved_target = target.resolve()
    if resolved_target.parent != root:
        raise ValueError("refusing to remove a directory outside the configured temp root")
    shutil.rmtree(resolved_target, ignore_errors=True)


def process_one(config: AppConfig, services: Services, session: Any, record: VideoRecord) -> ProcessResult:
    """Process one claimed row, recording terminal/ retryable state and always cleaning media."""
    target = config.temp_dir / record.video_id
    logger = __import__("logging").getLogger("douyin_obsidian")
    published_snapshot: Any | None = None
    publish_started = False
    try:
        if record.note_path is not None and record.content_hash is not None:
            published_snapshot = _invoke(
                services.publisher, "snapshot_published", record
            )
        existing = (
            _invoke_optional(services.publisher, "find_published", record)
            if record.note_path is None
            else None
        )
        if existing is not None:
            services.state.mark_completed(record.video_id, existing.relative_path, existing.content_hash)
            logger.info("stage=reconcile video=%s status=completed", record.video_id[-6:])
            return ProcessResult(record.video_id, VideoStatus.COMPLETED, existing, None)
        if target.parent.resolve() != config.temp_dir.resolve():
            raise ValueError("video_id must not escape the temporary root")
        target.mkdir(parents=True, exist_ok=False)
        audio, frames = _invoke(services.media, "prepare", session, record, target)
        transcript = _invoke(services.transcriber, "transcribe", audio)
        lines = _invoke(services.ocr, "extract", frames, config.frame_interval_seconds)
        card = _invoke(services.summarizer, "summarize", record.title, transcript, lines)
        publish_started = True
        note = _invoke(services.publisher, "publish", record, card, transcript, lines)
        services.state.mark_completed(record.video_id, note.relative_path, note.content_hash)
        logger.info("stage=publish video=%s status=completed", record.video_id[-6:])
        return ProcessResult(record.video_id, VideoStatus.COMPLETED, note, None)
    except UnsupportedContent as error:
        if published_snapshot is not None:
            return _restore_failed_regeneration(
                config,
                services,
                record,
                published_snapshot,
                publish_started,
                error,
            )
        services.state.mark_skipped(record.video_id, str(error))
        logger.info("stage=process video=%s status=skipped", record.video_id[-6:])
        return ProcessResult(record.video_id, VideoStatus.SKIPPED, None, str(error))
    except Exception as error:
        if published_snapshot is not None:
            return _restore_failed_regeneration(
                config,
                services,
                record,
                published_snapshot,
                publish_started,
                error,
            )
        status = services.state.mark_failure(record.video_id, str(error), config.max_attempts)
        logger.info("stage=process video=%s status=failed", record.video_id[-6:])
        return ProcessResult(record.video_id, status or VideoStatus.PENDING, None, str(error))
    finally:
        if target.exists():
            _cleanup_temp(config.temp_dir, target)


def _restore_failed_regeneration(
    config: AppConfig,
    services: Services,
    record: VideoRecord,
    snapshot: Any,
    publish_started: bool,
    error: Exception,
) -> ProcessResult:
    """Compensate file/state changes and report this regeneration as failed."""
    if record.note_path is None or record.content_hash is None:
        raise ValueError("regeneration rollback requires published note metadata")
    logger = __import__("logging").getLogger("douyin_obsidian")
    message = str(error)
    if publish_started:
        try:
            _invoke(services.publisher, "restore_published", snapshot)
        except Exception as rollback_error:
            combined = f"{message}; note rollback failed: {rollback_error}"
            status = services.state.mark_failure(
                record.video_id, combined, config.max_attempts
            )
            logger.info(
                "stage=process video=%s status=rollback_failed",
                record.video_id[-6:],
            )
            return ProcessResult(record.video_id, status, None, combined)
    services.state.restore_published_after_regeneration_failure(
        record.video_id,
        message,
        record.note_path,
        record.content_hash,
    )
    logger.info(
        "stage=process video=%s status=regeneration_preserved",
        record.video_id[-6:],
    )
    # Durable state remains completed for the index and exact explicit retry;
    # PENDING here describes only the failed result of this invocation.
    return ProcessResult(record.video_id, VideoStatus.PENDING, None, message)


def _invoke_optional(service: Any, name: str, *args: Any) -> Any:
    method = getattr(service, name, None)
    return method(*args) if callable(method) else None


def _real_services(config: AppConfig) -> Services:
    rapidocr_model_params(config.models_dir)

    def collect(session: BrowserSession, limit: int) -> Any:
        page = session.context.pages[0] if session.context.pages else session.context.new_page()
        return collect_recent(page, config.collection_url, limit)

    def media(session: BrowserSession, record: VideoRecord, directory: Path) -> tuple[Path, list[Path]]:
        page = session.context.new_page()
        try:
            source = resolve_media_url(page, record)
            video = download_media(session.context.request, source, directory / "video.mp4")
            audio = extract_audio(video, directory / "audio.wav")
            return audio, extract_frames(video, directory / "frames", config.frame_interval_seconds, config.max_frames)
        finally:
            page.close()

    def publish(record: VideoRecord, card: Any, transcript: Any, lines: Any) -> Any:
        return publish_note(config, record, card, transcript, lines, date.today())

    class Publisher:
        @staticmethod
        def publish(record: VideoRecord, card: Any, transcript: Any, lines: Any) -> Any:
            return publish_note(
                config,
                record,
                card,
                transcript,
                lines,
                date.today(),
                existing_relative_path=record.note_path,
            )

        @staticmethod
        def find_published(record: VideoRecord) -> Any:
            return find_published_note(config, record)

        @staticmethod
        def snapshot_published(record: VideoRecord) -> Any:
            return snapshot_published_note(config, record)

        @staticmethod
        def restore_published(snapshot: Any) -> None:
            restore_published_note(config, snapshot)

        @staticmethod
        def rebuild_index(completed: Any) -> None:
            rebuild_index(config, completed, datetime.now(timezone.utc))

    return Services(StateStore(config.database_path), lambda cfg: BrowserSession.open(cfg, headless=True), collect, media, LocalTranscriber(config.models_dir), LocalOcr(config.models_dir), OllamaSummarizer(config.ollama_url), Publisher())


def run_once(config: AppConfig, services: Services | None = None, discovery_limit: int | None = None, process_limit: int | None = None) -> RunSummary:
    discovered_limit = discovery_limit if discovery_limit is not None else config.initial_limit
    claimed_limit = process_limit if process_limit is not None else config.process_limit
    if not 1 <= discovered_limit <= 100:
        raise ValueError("discovery_limit must be between 1 and 100")
    if not 0 <= claimed_limit <= 20:
        raise ValueError("process_limit must be between 0 and 20")
    validate_collection_url(config.collection_url)
    config.ensure_directories()
    logger = configure_logging(config.logs_dir, config.log_retention_days)
    services = services or _real_services(config)
    lock = portalocker.Lock(str(config.runtime_root / "run.lock"), mode="a", timeout=0)
    try:
        lock.acquire()
    except portalocker.exceptions.LockException:
        return RunSummary(already_running=True)
    session: Any | None = None
    try:
        services.state.initialize()
        services.state.recover_interrupted()
        session = services.browser_factory(config)
        logger.info("stage=discover status=started")
        discovered = _invoke(services.collector, "collect", session, discovered_limit)
        discovered = list(discovered)
        new_ids = services.state.upsert_discovered(discovered)
        records = services.state.claim_batch(new_ids, claimed_limit, config.max_attempts)
        results = [process_one(config, services, session, record) for record in records]
        _invoke(services.publisher, "rebuild_index", services.state.completed_notes())
        logger.info("stage=index status=completed")
        return RunSummary(
            discovered=len(discovered), newly_registered=len(new_ids), claimed=len(records),
            completed=sum(item.status is VideoStatus.COMPLETED for item in results),
            skipped=sum(item.status is VideoStatus.SKIPPED for item in results),
            failed_this_run=sum(item.status in {VideoStatus.PENDING, VideoStatus.FAILED} for item in results),
            pending=services.state.pending_count(config.max_attempts),
        )
    finally:
        if session is not None:
            session.close()
        lock.release()


def run_selected(
    config: AppConfig,
    video_ids: list[str],
    services: Services | None = None,
) -> RunSummary:
    """Regenerate exactly selected published IDs while holding the normal run lock."""
    validate_collection_url(config.collection_url)
    if not 1 <= len(video_ids) <= 20:
        raise ValueError("between 1 and 20 video IDs are required")
    config.ensure_directories()
    logger = configure_logging(config.logs_dir, config.log_retention_days)
    services = services or _real_services(config)
    lock = portalocker.Lock(str(config.runtime_root / "run.lock"), mode="a", timeout=0)
    try:
        lock.acquire()
    except portalocker.exceptions.LockException:
        return RunSummary(already_running=True)
    session: Any | None = None
    try:
        services.state.initialize()
        session = services.browser_factory(config)
        records = services.state.claim_completed_for_regeneration(
            video_ids, config.max_attempts
        )
        results = [process_one(config, services, session, record) for record in records]
        _invoke(services.publisher, "rebuild_index", services.state.completed_notes())
        logger.info("stage=regenerate_index status=completed")
        return RunSummary(
            claimed=len(records),
            completed=sum(item.status is VideoStatus.COMPLETED for item in results),
            skipped=sum(item.status is VideoStatus.SKIPPED for item in results),
            failed_this_run=sum(
                item.status in {VideoStatus.PENDING, VideoStatus.FAILED}
                for item in results
            ),
            pending=services.state.pending_count(config.max_attempts),
        )
    finally:
        if session is not None:
            session.close()
        lock.release()
