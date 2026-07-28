from datetime import datetime, timezone
from pathlib import Path

from douyin_obsidian.config import AppConfig
from douyin_obsidian.browser import LoginRequired
from douyin_obsidian.media import UnsupportedContent
from douyin_obsidian.models import DiscoveredVideo, PublishedNote, VideoRecord, VideoStatus
from douyin_obsidian.pipeline import Services, process_one, run_once


def config(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    return AppConfig(tmp_path, vault, tmp_path / "runtime", "https://example.test", "http://localhost:11434", "local", 100, 20, 3, 2, 5, 5)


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
    def ocr(frames): events.append("ocr"); return []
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
    assert state.calls[-2:] == ["completed", "notes"]
    assert summary.completed == 1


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
