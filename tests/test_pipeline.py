import hashlib
from datetime import date, datetime, timezone
from dataclasses import replace
from pathlib import Path

import pytest

from douyin_obsidian.config import AppConfig
from douyin_obsidian.browser import LoginRequired
from douyin_obsidian.media import UnsupportedContent
from douyin_obsidian.models import DiscoveredVideo, PublishedNote, VideoRecord, VideoStatus
from douyin_obsidian.pipeline import Services, process_one, run_once, run_selected
from douyin_obsidian.publisher import (
    restore_published_note,
    safe_filename,
    snapshot_published_note,
)


def config(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    return AppConfig(tmp_path, vault, tmp_path / "runtime", "https://www.douyin.com/user/self?showTab=collection", "http://localhost:11434", "local", 100, 20, 3, 2, 5, 5)


def record(video_id="123"):
    return VideoRecord(video_id, "title", "https://example.test/video/123", datetime.now(timezone.utc), 0, VideoStatus.PROCESSING, 0, None, None, None)


class State:
    def __init__(self, rows=None):
        self.rows = rows or [record()]
        self.calls = []
    def initialize(self): self.calls.append("initialize")
    def recover_interrupted(self): self.calls.append("recover")
    def upsert_discovered(self, videos): self.calls.append("upsert"); return {v.video_id for v in videos}
    def claim_batch(self, ids, limit, attempts): self.calls.append("claim"); return self.rows[:limit]
    def mark_completed(self, *args): self.calls.append("completed")
    def mark_skipped(self, *args): self.calls.append("skipped")
    def mark_failure(self, *args): self.calls.append("failed")
    def completed_notes(self): self.calls.append("notes"); return []
    def pending_count(self, attempts): self.calls.append("pending_count"); return 17


class Session:
    def __init__(self): self.closed = False
    def close(self): self.closed = True


def service_bundle(state, events, *, fail=None):
    def collect(session, limit): events.append("collect"); return [DiscoveredVideo("123", "title", "https://example.test/video/123")]
    def media(session, item, directory):
        events.append("media"); (directory / "temp.bin").write_text("x");
        if fail == "media": raise UnsupportedContent("image")
        return directory / "audio.wav", [directory / "frame.jpg"]
    def transcribe(audio): events.append("transcribe");
    def ocr(frames, interval_seconds): events.append("ocr"); return []
    def summarize(title, transcript, lines):
        events.append("summarize")
        if fail == "summarize": raise RuntimeError("no model")
        return object()
    class Publisher:
        def snapshot_published(self, item): return object()
        def restore_published(self, snapshot): events.append("restore")
        def publish(self, item, card, transcript, lines):
            events.append("publish")
            return PublishedNote(Path("note.md"), "notes/note.md", "hash")
        def rebuild_index(self, completed): events.append("index")
    return Services(state, lambda _: Session(), collect, media, transcribe, ocr, summarize, Publisher())


def seed_published(settings, state, video_id="123"):
    state.upsert_discovered(
        [DiscoveredVideo(video_id, f"title {video_id}", f"https://www.douyin.com/video/{video_id}")]
    )
    [claimed] = state.claim_batch({video_id}, limit=1, max_attempts=3)
    note_file = (
        settings.notes_root
        / "2026-07"
        / safe_filename(date(2026, 7, 29), claimed.title, video_id)
    )
    note_file.parent.mkdir(parents=True, exist_ok=True)
    old_bytes = f"old note {video_id}".encode()
    note_file.write_bytes(old_bytes)
    relative_path = note_file.relative_to(settings.vault_root).as_posix()
    old_hash = hashlib.sha256(old_bytes).hexdigest()
    state.mark_completed(video_id, relative_path, old_hash)
    return note_file, relative_path, old_hash, old_bytes


class VerifiedTestPublisher:
    def __init__(self, settings, *, fail_publish_once=False):
        self.settings = settings
        self.fail_publish_once = fail_publish_once
        self.index_snapshots = []

    def snapshot_published(self, item):
        return snapshot_published_note(self.settings, item)

    def restore_published(self, snapshot):
        restore_published_note(self.settings, snapshot)

    def publish(self, item, card, transcript, lines):
        path = self.settings.vault_root.joinpath(*item.note_path.split("/"))
        content = f"new note {item.video_id}".encode()
        path.write_bytes(content)
        if self.fail_publish_once:
            self.fail_publish_once = False
            raise RuntimeError("publisher failed after replacement")
        return PublishedNote(
            path,
            item.note_path,
            hashlib.sha256(content).hexdigest(),
        )

    def rebuild_index(self, completed):
        self.index_snapshots.append(
            [(item.video_id, item.note_path, item.content_hash) for item in completed]
        )


def test_success_processes_serially_cleans_temp_and_rebuilds_index(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    summary = run_once(settings, service_bundle(state, events), discovery_limit=1, process_limit=1)
    assert events == ["collect", "media", "transcribe", "ocr", "summarize", "publish", "index"]
    assert not (settings.temp_dir / "123").exists()
    assert state.calls[-3:] == ["completed", "notes", "pending_count"]
    assert summary.completed == 1
    assert summary.pending == 17


def test_requeued_completed_record_bypasses_reconciliation_and_regenerates(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    item = replace(record(), note_path="notes/existing.md", content_hash="old-hash")
    services = service_bundle(state, events)
    services.publisher.find_published = lambda _: (_ for _ in ()).throw(
        AssertionError("requeued records must not reconcile the old note")
    )

    result = process_one(settings, services, Session(), item)

    assert result.status is VideoStatus.COMPLETED
    assert "media" in events and "publish" in events


def test_run_selected_processes_only_requested_completed_ids_under_shared_lock(tmp_path):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    state.upsert_discovered(
        [
            DiscoveredVideo("999", "new pending", "https://www.douyin.com/video/999"),
            DiscoveredVideo("123", "selected", "https://www.douyin.com/video/123"),
            DiscoveredVideo("111", "backlog", "https://www.douyin.com/video/111"),
        ]
    )
    [selected] = state.claim_batch({"123"}, limit=1, max_attempts=3)
    state.mark_completed(selected.video_id, "notes/existing.md", "old-hash")
    events: list[str] = []
    services = service_bundle(state, events)
    services = replace(
        services,
        collector=lambda *args: (_ for _ in ()).throw(
            AssertionError("exact regeneration must not discover")
        ),
    )

    summary = run_selected(settings, ["123"], services)

    assert summary.claimed == 1 and summary.completed == 1
    assert events == ["media", "transcribe", "ocr", "summarize", "publish", "index"]
    remaining = state.claim_batch({"999"}, limit=10, max_attempts=3)
    assert {item.video_id for item in remaining} == {"111", "999"}


def test_run_selected_lock_contention_does_not_mutate_regeneration_state(
    tmp_path, monkeypatch
):
    import portalocker
    import douyin_obsidian.pipeline as pipeline

    settings = config(tmp_path)
    state = State()
    services = service_bundle(state, [])

    class Locked:
        def acquire(self):
            raise portalocker.exceptions.LockException()

    monkeypatch.setattr(pipeline.portalocker, "Lock", lambda *args, **kwargs: Locked())

    summary = run_selected(settings, ["123"], services)

    assert summary.already_running
    assert state.calls == []


def test_run_selected_recovers_crash_after_claim_without_touching_backlog(tmp_path):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    state.upsert_discovered(
        [
            DiscoveredVideo("999", "new", "https://www.douyin.com/video/999"),
            DiscoveredVideo("123", "selected", "https://www.douyin.com/video/123"),
            DiscoveredVideo("111", "backlog", "https://www.douyin.com/video/111"),
        ]
    )
    [published] = state.claim_batch({"123"}, limit=1, max_attempts=3)
    state.mark_completed(published.video_id, "notes/existing.md", "old-hash")
    state.claim_completed_for_regeneration(["123"], max_attempts=3)
    events: list[str] = []
    services = replace(
        service_bundle(state, events),
        collector=lambda *args: (_ for _ in ()).throw(
            AssertionError("recovery must not discover")
        ),
    )

    summary = run_selected(settings, ["123"], services)

    assert summary.completed == 1 and summary.claimed == 1
    assert events == ["media", "transcribe", "ocr", "summarize", "publish", "index"]
    unrelated = state.claim_batch({"999"}, limit=10, max_attempts=3)
    assert {item.video_id for item in unrelated} == {"111", "999"}


def test_regeneration_unsupported_preserves_old_index_until_same_command_succeeds(
    tmp_path,
):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    state.upsert_discovered(
        [
            DiscoveredVideo("123", "selected", "https://www.douyin.com/video/123"),
            DiscoveredVideo("111", "backlog", "https://www.douyin.com/video/111"),
        ]
    )
    [published] = state.claim_batch({"123"}, limit=1, max_attempts=3)
    old_path = "抖音收藏/视频笔记/2026-07/existing.md"
    note_file = settings.vault_root / Path(*old_path.split("/"))
    note_file.parent.mkdir(parents=True)
    note_file.write_text("old note", encoding="utf-8")
    state.mark_completed(published.video_id, old_path, "old-hash")
    media_calls = 0
    index_snapshots: list[list[tuple[str, str | None, str | None]]] = []

    def media(session, item, directory):
        nonlocal media_calls
        media_calls += 1
        (directory / "temp.bin").write_text("x")
        if media_calls == 1:
            raise UnsupportedContent("deleted after publication")
        return directory / "audio.wav", [directory / "frame.jpg"]

    class Publisher:
        def snapshot_published(self, item):
            return note_file.read_bytes()

        def restore_published(self, snapshot):
            note_file.write_bytes(snapshot)

        def publish(self, item, card, transcript, lines):
            note_file.write_text("new note", encoding="utf-8")
            return PublishedNote(note_file, old_path, "new-hash")

        def rebuild_index(self, completed):
            index_snapshots.append(
                [
                    (item.video_id, item.note_path, item.content_hash)
                    for item in completed
                ]
            )

    services = Services(
        state,
        lambda _: Session(),
        lambda *args: (_ for _ in ()).throw(AssertionError("must not discover")),
        media,
        lambda audio: [],
        lambda frames, interval: [],
        lambda title, transcript, lines: object(),
        Publisher(),
    )

    first = run_selected(settings, ["123"], services)
    [preserved] = state.completed_notes()
    assert note_file.read_text(encoding="utf-8") == "old note"
    second = run_selected(settings, ["123"], services)
    [replaced] = state.completed_notes()

    assert first.completed == 0 and first.failed_this_run == 1
    assert preserved.note_path == old_path and preserved.content_hash == "old-hash"
    assert index_snapshots[0] == [("123", old_path, "old-hash")]
    assert second.completed == 1 and second.failed_this_run == 0
    assert replaced.note_path == old_path and replaced.content_hash == "new-hash"
    assert index_snapshots[1] == [("123", old_path, "new-hash")]
    assert note_file.read_text(encoding="utf-8") == "new note"
    assert media_calls == 2
    [unrelated] = state.claim_batch({"111"}, limit=10, max_attempts=3)
    assert unrelated.video_id == "111"


@pytest.mark.parametrize("failure_stage", ["media", "summarizer", "publisher"])
def test_any_generic_regeneration_failure_preserves_publication_until_retry(
    tmp_path, failure_stage
):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    note_file, old_path, old_hash, old_bytes = seed_published(settings, state)
    publisher = VerifiedTestPublisher(
        settings, fail_publish_once=failure_stage == "publisher"
    )
    failed_once = False

    def media(session, item, directory):
        nonlocal failed_once
        if failure_stage == "media" and not failed_once:
            failed_once = True
            raise RuntimeError("generic media failure")
        return directory / "audio.wav", []

    def summarize(title, transcript, lines):
        nonlocal failed_once
        if failure_stage == "summarizer" and not failed_once:
            failed_once = True
            raise RuntimeError("generic summarizer failure")
        return object()

    services = Services(
        state,
        lambda _: Session(),
        lambda *args: (_ for _ in ()).throw(AssertionError("must not discover")),
        media,
        lambda audio: [],
        lambda frames, interval: [],
        summarize,
        publisher,
    )

    first = run_selected(settings, ["123"], services)
    [preserved] = state.completed_notes()

    assert first.completed == 0 and first.failed_this_run == 1
    assert (preserved.note_path, preserved.content_hash) == (old_path, old_hash)
    assert note_file.read_bytes() == old_bytes
    assert publisher.index_snapshots[0] == [("123", old_path, old_hash)]

    second = run_selected(settings, ["123"], services)
    [replaced] = state.completed_notes()

    assert second.completed == 1 and second.failed_this_run == 0
    assert replaced.content_hash != old_hash
    assert note_file.read_bytes() == b"new note 123"


def test_state_write_failure_rolls_back_note_bytes_database_and_index(tmp_path):
    from douyin_obsidian.state import StateStore

    class FailAfterStateWrite(StateStore):
        fail_next_completion = False

        def mark_completed(self, video_id, note_path, content_hash):
            super().mark_completed(video_id, note_path, content_hash)
            if self.fail_next_completion:
                self.fail_next_completion = False
                raise RuntimeError("state failed after commit")

    settings = config(tmp_path)
    state = FailAfterStateWrite(settings.database_path)
    state.initialize()
    note_file, old_path, old_hash, old_bytes = seed_published(settings, state)
    state.fail_next_completion = True
    publisher = VerifiedTestPublisher(settings)
    services = Services(
        state,
        lambda _: Session(),
        lambda *args: (_ for _ in ()).throw(AssertionError("must not discover")),
        lambda session, item, directory: (directory / "audio.wav", []),
        lambda audio: [],
        lambda frames, interval: [],
        lambda title, transcript, lines: object(),
        publisher,
    )

    first = run_selected(settings, ["123"], services)
    [preserved] = state.completed_notes()

    assert first.completed == 0 and first.failed_this_run == 1
    assert note_file.read_bytes() == old_bytes
    assert (preserved.note_path, preserved.content_hash) == (old_path, old_hash)
    assert publisher.index_snapshots[0] == [("123", old_path, old_hash)]

    second = run_selected(settings, ["123"], services)
    assert second.completed == 1
    assert note_file.read_bytes() == b"new note 123"


def test_exact_four_id_regeneration_recovers_legacy_pending_publications_only(
    tmp_path,
):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    selected_ids = ["101", "102", "103", "104"]
    for video_id in selected_ids:
        seed_published(settings, state, video_id)
        assert state.mark_failure(video_id, "legacy failure", 3) is VideoStatus.PENDING
    state.upsert_discovered(
        [DiscoveredVideo("999", "ordinary backlog", "https://www.douyin.com/video/999")]
    )
    publisher = VerifiedTestPublisher(settings)
    processed = []

    def media(session, item, directory):
        processed.append(item.video_id)
        return directory / "audio.wav", []

    services = Services(
        state,
        lambda _: Session(),
        lambda *args: (_ for _ in ()).throw(AssertionError("must not discover")),
        media,
        lambda audio: [],
        lambda frames, interval: [],
        lambda title, transcript, lines: object(),
        publisher,
    )

    summary = run_selected(settings, selected_ids, services)

    assert summary.claimed == 4 and summary.completed == 4
    assert processed == selected_ids
    assert {item.video_id for item in state.completed_notes()} == set(selected_ids)
    [backlog] = state.claim_batch({"999"}, limit=10, max_attempts=3)
    assert backlog.video_id == "999"


def test_legacy_pending_metadata_is_not_trusted_when_note_hash_mismatches(tmp_path):
    from douyin_obsidian.state import StateStore

    settings = config(tmp_path)
    state = StateStore(settings.database_path)
    state.initialize()
    note_file, _, _, _ = seed_published(settings, state)
    state.mark_failure("123", "legacy failure", 3)
    note_file.write_bytes(b"tampered")
    publisher = VerifiedTestPublisher(settings)
    services = Services(
        state,
        lambda _: Session(),
        lambda *args: (_ for _ in ()).throw(AssertionError("must not discover")),
        lambda *args: (_ for _ in ()).throw(
            AssertionError("invalid publication must fail before media")
        ),
        lambda audio: [],
        lambda frames, interval: [],
        lambda title, transcript, lines: object(),
        publisher,
    )

    summary = run_selected(settings, ["123"], services)

    assert summary.failed_this_run == 1
    assert state.completed_notes() == []
    assert publisher.index_snapshots == [[]]


def test_unsupported_content_is_skipped_and_cleaned(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    result = process_one(settings, service_bundle(state, events, fail="media"), Session(), record())
    assert result.status is VideoStatus.SKIPPED
    assert "skipped" in state.calls
    assert not (settings.temp_dir / "123").exists()


def test_model_failure_marks_failure_and_does_not_publish(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    result = process_one(settings, service_bundle(state, events, fail="summarize"), Session(), record())
    assert result.status is VideoStatus.PENDING
    assert "failed" in state.calls
    assert "publish" not in events


def test_run_limit_caps_claimed_records(tmp_path):
    settings = config(tmp_path); rows = [record("123"), record("456")]; state = State(rows); events = []
    summary = run_once(settings, service_bundle(state, events), process_limit=1)
    assert summary.claimed == 1


def test_login_required_stops_before_queue_claim(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    services = service_bundle(state, events)
    def blocked(session, limit):
        raise LoginRequired("login")
    services = Services(services.state, services.browser_factory, blocked, services.media, services.transcriber, services.ocr, services.summarizer, services.publisher)
    import pytest
    with pytest.raises(LoginRequired):
        run_once(settings, services)
    assert "claim" not in state.calls


def test_lock_contention_returns_already_running(tmp_path, monkeypatch):
    import portalocker
    settings = config(tmp_path); state = State(); events = []
    class Locked:
        def acquire(self): raise portalocker.exceptions.LockException()
    monkeypatch.setattr("douyin_obsidian.pipeline.portalocker.Lock", lambda *args, **kwargs: Locked())
    assert run_once(settings, service_bundle(state, events)).already_running


def test_ocr_receives_configured_frame_interval(tmp_path):
    settings = config(tmp_path); state = State(); events = []
    services = service_bundle(state, events)
    class Ocr:
        def extract(self, frames, interval_seconds):
            assert interval_seconds == settings.frame_interval_seconds
            events.append("ocr")
            return []
    services = Services(services.state, services.browser_factory, services.collector, services.media, services.transcriber, Ocr(), services.summarizer, services.publisher)
    assert process_one(settings, services, Session(), record()).status is VideoStatus.COMPLETED


def test_real_adapter_ocr_signature_receives_interval(tmp_path, monkeypatch):
    import douyin_obsidian.pipeline as pipeline
    settings = config(tmp_path); state = State(); events = []
    class Ocr:
        def extract(self, frames, interval_seconds):
            assert interval_seconds == settings.frame_interval_seconds
            return []
    class Transcriber:
        def transcribe(self, audio): return []
    class Summarizer:
        def summarize(self, title, transcript, lines): return object()
    monkeypatch.setattr(pipeline, "LocalOcr", lambda _: Ocr())
    monkeypatch.setattr(pipeline, "rapidocr_model_params", lambda _: {})
    monkeypatch.setattr(pipeline, "LocalTranscriber", lambda _: Transcriber())
    monkeypatch.setattr(pipeline, "OllamaSummarizer", lambda _: Summarizer())
    services = pipeline._real_services(settings)
    services = Services(state, services.browser_factory, services.collector, service_bundle(state, events).media, services.transcriber, services.ocr, services.summarizer, service_bundle(state, events).publisher)
    assert process_one(settings, services, Session(), record()).status is VideoStatus.COMPLETED


def test_real_services_fail_before_run_when_rapidocr_models_are_missing(
    tmp_path, monkeypatch
):
    import douyin_obsidian.pipeline as pipeline

    settings = config(tmp_path)
    browser_opened = False

    def forbidden_browser(*args, **kwargs):
        nonlocal browser_opened
        browser_opened = True
        raise AssertionError("browser must not open")

    monkeypatch.setattr(pipeline.BrowserSession, "open", forbidden_browser)
    with __import__("pytest").raises(FileNotFoundError, match="RapidOCR"):
        pipeline.run_once(settings)
    assert not browser_opened


def test_existing_published_note_reconciles_without_media_after_crash(tmp_path):
    from datetime import date
    from douyin_obsidian.publisher import publish_note
    from douyin_obsidian.models import TranscriptSegment
    from douyin_obsidian.study_note import EvidenceEntry, GroundedSummaryItem, StudyNote
    settings = config(tmp_path); state = State(); events = []
    point = GroundedSummaryItem(text="视频作者认为：材料重要", evidence_ids=[0])
    card = StudyNote(
        mode="summary",
        core_problem=GroundedSummaryItem(text="视频讨论材料作用。", evidence_ids=[0]),
        reasoning_steps=[],
        key_points=[point],
        conclusion=None,
        actions=[],
        evidence=[EvidenceEntry(
            evidence_id=0,
            source="transcript",
            text="材料重要",
            start=0.0,
            end=1.0,
            uncertain=False,
        )],
    )
    original = record("123")
    publish_note(settings, original, card, [TranscriptSegment(0, 1, "材料重要", False)], [], date(2026, 7, 28))
    changed = VideoRecord("123", "renamed", original.url, original.first_seen, 0, original.status, 0, None, None, None)
    services = service_bundle(state, events)
    from douyin_obsidian.publisher import find_published_note
    services.publisher.find_published = lambda item: find_published_note(settings, item)
    result = process_one(settings, services, Session(), changed)
    assert result.status is VideoStatus.COMPLETED
    assert events == []
    assert len(list(settings.notes_root.rglob("*.md"))) == 1


def test_wrong_link_digest_candidate_is_not_reconciled_and_media_proceeds(tmp_path):
    from datetime import date
    from douyin_obsidian.publisher import find_published_note, safe_filename
    settings = config(tmp_path); state = State(); events = []
    candidate = settings.notes_root / "2026-07" / safe_filename(date(2026, 7, 28), "manual", "123")
    candidate.parent.mkdir(parents=True)
    candidate.write_text("[原视频](https://www.douyin.com/video/999)\n", encoding="utf-8")
    services = service_bundle(state, events)
    services.publisher.find_published = lambda item: find_published_note(settings, item)
    assert process_one(settings, services, Session(), record()).status is VideoStatus.COMPLETED
    assert "media" in events


@__import__("pytest").mark.parametrize("discovery_limit,process_limit", [(0, 1), (101, 1), (1, -1), (1, 21)])
def test_run_once_rejects_limits_outside_contract(tmp_path, discovery_limit, process_limit):
    import pytest
    with pytest.raises(ValueError):
        run_once(config(tmp_path), service_bundle(State(), []), discovery_limit=discovery_limit, process_limit=process_limit)
