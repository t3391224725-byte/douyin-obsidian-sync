from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path

from douyin_obsidian.config import AppConfig
from douyin_obsidian.browser import LoginRequired
from douyin_obsidian.media import UnsupportedContent
from douyin_obsidian.models import DiscoveredVideo, PublishedNote, VideoRecord, VideoStatus
from douyin_obsidian.pipeline import Services, process_one, run_once, run_selected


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
        def publish(self, item, card, transcript, lines):
            events.append("publish")
            return PublishedNote(Path("note.md"), "notes/note.md", "hash")
        def rebuild_index(self, completed): events.append("index")
    return Services(state, lambda _: Session(), collect, media, transcribe, ocr, summarize, Publisher())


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
    from douyin_obsidian.summarizer import GroundedPoint, KnowledgeCard, SOURCE_WARNING
    from douyin_obsidian.models import TranscriptSegment
    settings = config(tmp_path); state = State(); events = []
    card = KnowledgeCard(overview="overview", key_points=[GroundedPoint(text="视频作者认为材料重要", evidence="材料重要")], facts=[], actions=["行动"], concepts=[], source_warning=SOURCE_WARNING)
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
