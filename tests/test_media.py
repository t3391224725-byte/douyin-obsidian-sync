from pathlib import Path
import asyncio
import os
import subprocess
import threading
import time
import socket

import imageio_ffmpeg
import pytest

from douyin_obsidian.media import (
    MediaProcessingError,
    MediaSource,
    MediaTooLarge,
    MediaUnavailable,
    NoAudioStream,
    UnsupportedContent,
    build_audio_command,
    build_frames_command,
    download_media,
    extract_audio,
    extract_frames,
    is_video_response,
    resolve_media_url,
)


@pytest.fixture(autouse=True)
def approved_media_hosts_resolve_publicly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "douyin_obsidian.media.socket.getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))
        ],
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/video.mp4",
        "https://10.0.0.1/video.mp4",
        "https://evil.example/video.mp4",
        "https://douyinvod.com.attacker.test/video.mp4",
        "https://user@v3-web.douyinvod.com/video.mp4",
    ],
)
def test_media_url_policy_rejects_ip_private_and_unapproved_hosts(url: str) -> None:
    from douyin_obsidian.media import _require_approved_media_url

    with pytest.raises(MediaUnavailable):
        _require_approved_media_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://v3-web.douyinvod.com/video.mp4",
        "https://p3-sign.douyinpic.com/video.mp4",
        "https://v9-dy-o-abtest.zjcdn.com/video.mp4",
    ],
)
def test_media_url_policy_allows_known_douyin_media_hosts(url: str) -> None:
    from douyin_obsidian.media import _require_approved_media_url

    assert _require_approved_media_url(url) == url


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.1", "169.254.1.1", "192.0.2.1", "::1"],
)
def test_media_url_policy_rejects_nonpublic_dns_answers(address: str) -> None:
    from douyin_obsidian.media import _require_approved_media_url

    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    resolver = lambda *args, **kwargs: [
        (family, socket.SOCK_STREAM, 6, "", (address, 443))
    ]
    with pytest.raises(MediaUnavailable, match="public"):
        _require_approved_media_url(
            "https://v3-web.douyinvod.com/video.mp4", resolver=resolver
        )


def test_media_redirect_revalidates_destination_dns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from douyin_obsidian.media import _redirect_target

    import douyin_obsidian.media as media

    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    )
    with pytest.raises(MediaUnavailable, match="public"):
        _redirect_target(
            "https://v3-web.douyinvod.com/video.mp4",
            {"location": "https://v9-dy-o-abtest.zjcdn.com/next.mp4"},
        )


def test_media_downloader_disables_environment_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    import douyin_obsidian.media as media

    received: dict[str, object] = {}

    class Client:
        def __init__(self, **kwargs: object) -> None:
            received.update(kwargs)

        async def __aenter__(self) -> object:
            raise RuntimeError("stop after construction")

        async def __aexit__(self, *args: object) -> None:
            pass

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    with pytest.raises(RuntimeError, match="stop after construction"):
        asyncio.run(
            media._download_media_async(
                MediaSource("https://v3-web.douyinvod.com/video.mp4"),
                [],
                Path("target.mp4"),
                time.monotonic() + 1,
                100,
                threading.Event(),
            )
        )
    assert received["trust_env"] is False


def test_video_response_requires_video_mime_or_mp4_path() -> None:
    assert is_video_response("https://v3-web.douyinvod.com/x.mp4", "application/octet-stream")
    assert is_video_response("https://v3-web.douyinvod.com/x", "video/mp4")
    assert not is_video_response("https://v3-web.douyinvod.com/x.jpg", "image/jpeg")


def test_ffmpeg_commands_are_bounded_and_noninteractive(tmp_path: Path) -> None:
    audio = build_audio_command("ffmpeg", tmp_path / "in.mp4", tmp_path / "out.wav")
    frames = build_frames_command("ffmpeg", tmp_path / "in.mp4", tmp_path / "frames", 5, 120)
    assert audio[:4] == ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    assert ["-ac", "1", "-ar", "16000"] == audio[audio.index("-ac") : audio.index("-ac") + 4]
    assert any("select='not(mod(t,5))'" in argument for argument in frames)
    assert "120" in frames


def test_resolve_media_source_keeps_only_safe_request_headers() -> None:
    from douyin_obsidian.models import DiscoveredVideo

    class Response:
        url = "https://v3-web.douyinvod.com/play.mp4"
        ok = True
        headers = {"content-type": "video/mp4"}
        request = type(
            "Request",
            (),
            {
                "resource_type": "media",
                "headers": {
                    "referer": "https://www.douyin.com/video/1",
                    "USER-AGENT": "browser",
                    "Accept": "video/*",
                    "Cookie": "secret",
                    "Authorization": "secret",
                    "Host": "v3-web.douyinvod.com",
                    "Range": "bytes=0-",
                },
            },
        )()

    class Page:
        def on(self, event: str, listener: object) -> None:
            self.listener = listener

        def remove_listener(self, event: str, listener: object) -> None:
            return None

        def goto(self, *args: object, **kwargs: object) -> None:
            self.listener(Response())

        def locator(self, selector: str):
            return type("Body", (), {"inner_text": lambda self, **kwargs: ""})()

        def wait_for_timeout(self, timeout: int) -> None:
            raise AssertionError("source was captured")

    source = resolve_media_url(Page(), DiscoveredVideo("1", "title", "https://www.douyin.com/video/1"))
    assert isinstance(source, MediaSource)
    assert source.url == "https://v3-web.douyinvod.com/play.mp4"
    assert dict(source.headers) == {
        "Referer": "https://www.douyin.com/video/1",
        "User-Agent": "browser",
        "Accept": "video/*",
    }


def test_preflight_rejects_https_to_http_redirect_without_playwright_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    calls: list[tuple[str, str]] = []

    class HeadResponse:
        status = 302
        ok = False
        headers = {"location": "http://v3-web.douyinvod.com/video.mp4"}

    class Context:
        def head(self, url: str, **kwargs: object) -> HeadResponse:
            calls.append(("HEAD", url))
            assert kwargs["max_redirects"] == 0
            return HeadResponse()

        def get(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("Playwright GET must never be used")

        def storage_state(self) -> dict[str, list[object]]:
            return {"cookies": []}

    monkeypatch.setattr(media.httpx, "Client", lambda **kwargs: (_ for _ in ()).throw(AssertionError("no stream")))
    with pytest.raises(MediaUnavailable):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4")
    assert calls == [("HEAD", "https://v3-web.douyinvod.com/video.mp4")]


def test_stream_rejects_https_to_http_redirect_and_scopes_cookies_to_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    received: dict[str, object] = {}

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class StreamResponse:
        status_code = 302
        is_success = False
        headers = {"location": "http://v3-web.douyinvod.com/video.mp4"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class Client:
        def __init__(self, **kwargs: object) -> None:
            received.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str, **kwargs: object) -> StreamResponse:
            assert method == "GET"
            assert url == "https://v3-web.douyinvod.com/video.mp4"
            received.update(kwargs)
            return StreamResponse()

    class Context:
        def head(self, url: str, **kwargs: object) -> HeadResponse:
            assert url == "https://v3-web.douyinvod.com/video.mp4"
            return HeadResponse()

        def storage_state(self) -> dict[str, list[dict[str, object]]]:
            return {
                "cookies": [
                    {"name": "target", "value": "yes", "domain": "v3-web.douyinvod.com", "path": "/", "secure": True},
                    {"name": "other", "value": "no", "domain": "other.douyinvod.com", "path": "/", "secure": True},
                ]
            }

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    with pytest.raises(MediaUnavailable):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4")
    assert received["follow_redirects"] is False
    assert received["cookies"].get("target") == "yes"
    assert received["cookies"].get("other") is None


def test_download_total_deadline_stops_endless_small_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class StreamResponse:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def aiter_bytes(self):
            await asyncio.sleep(0.05)
            yield b"a"

    class Client:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, *args: object, **kwargs: object) -> StreamResponse:
            return StreamResponse()

    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse:
            return HeadResponse()

        def storage_state(self) -> dict[str, list[object]]:
            return {"cookies": []}

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    with pytest.raises(MediaUnavailable, match="deadline"):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4", total_timeout_seconds=0.01)


def test_download_forwards_safe_source_headers_and_refreshes_cookies_after_https_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    calls: list[dict[str, object]] = []

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class Redirect:
        status_code = 302
        is_success = False
        headers = {"location": "https://v9-dy-o-abtest.zjcdn.com/media.mp4"}

        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None

    class Success:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}

        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"ok"

    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, method: str, url: str, **kwargs: object):
            calls.append({"url": url, **kwargs})
            return Redirect() if len(calls) == 1 else Success()

    class Context:
        def __init__(self) -> None: self.reads = 0
        def head(self, url: str, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[dict[str, object]]]:
            self.reads += 1
            return {"cookies": [
                {"name": "origin", "value": "one", "domain": "v3-web.douyinvod.com", "path": "/"},
                {"name": "next", "value": "two", "domain": "v9-dy-o-abtest.zjcdn.com", "path": "/"},
            ]}

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    source = MediaSource("https://v3-web.douyinvod.com/media.mp4", (("Referer", "https://www.douyin.com/video/1"),))
    target = download_media(Context(), source, tmp_path / "video.mp4")
    assert target.read_bytes() == b"ok"
    assert calls[0]["headers"] == {"Referer": "https://www.douyin.com/video/1"}
    assert calls[0]["cookies"].get("origin") == "one"
    assert calls[0]["cookies"].get("next") is None
    assert calls[1]["cookies"].get("next") == "two"
    assert calls[1]["cookies"].get("origin") is None


def test_preflight_uses_remaining_deadline_as_head_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    times = iter([10.0, 10.0, 17.5])
    monkeypatch.setattr(media.time, "monotonic", lambda: next(times, 17.5))
    seen: list[int] = []

    class Context:
        def head(self, url: str, **kwargs: object):
            seen.append(kwargs["timeout"])
            return type("HeadResponse", (), {"status": 200, "ok": True, "headers": {}})()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    monkeypatch.setattr(media.httpx, "AsyncClient", lambda **kwargs: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(MediaUnavailable):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4", total_timeout_seconds=10)
    assert seen == [2_500]


def test_download_snapshots_playwright_state_before_worker_and_filters_manual_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import douyin_obsidian.media as media

    worker_threads: list[int] = []
    forwarded: list[dict[str, str]] = []

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self):
            worker_threads.append(threading.get_ident())
            yield b"ok"

    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response:
            forwarded.append(kwargs["headers"])
            return Response()

    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[dict[str, str]]]:
            assert threading.get_ident() == threading.main_thread().ident
            return {"cookies": []}

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    source = MediaSource("https://v3-web.douyinvod.com/video.mp4", (("Accept", "video/*"), ("Cookie", "secret")))
    assert download_media(Context(), source, tmp_path / "video.mp4").read_bytes() == b"ok"
    assert worker_threads and worker_threads[0] != threading.main_thread().ident
    assert forwarded == [{"Accept": "video/*"}]


def test_download_runs_while_sync_playwright_is_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import sync_playwright
    import douyin_obsidian.media as media

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"ok"

    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response: return Response()

    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    playwright = sync_playwright().start()
    try:
        assert download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4").is_file()
    finally:
        playwright.stop()


def test_timeout_cancels_late_worker_without_publishing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time as wall_time
    import douyin_obsidian.media as media

    entered_fsync = threading.Event()
    release_fsync = threading.Event()

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"late"

    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response: return Response()

    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    original_fsync = media.os.fsync
    def blocking_fsync(fd: int) -> None:
        entered_fsync.set()
        release_fsync.wait(1)
        original_fsync(fd)

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    monkeypatch.setattr(media.os, "fsync", blocking_fsync)
    target = tmp_path / "video.mp4"
    start = wall_time.monotonic()
    with pytest.raises(MediaUnavailable, match="deadline"):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", target, total_timeout_seconds=0.03)
    assert wall_time.monotonic() - start < 0.3
    assert entered_fsync.wait(0.2)
    release_fsync.set()
    for _ in range(30):
        if not target.exists() and not Path(f"{target}.partial").exists():
            break
        wall_time.sleep(0.02)
    assert not target.exists()
    assert not Path(f"{target}.partial").exists()


def test_main_can_delay_publication_past_worker_cleanup_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as wall_time
    import douyin_obsidian.media as media

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}
    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"published"
    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response: return Response()
    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    original_replace = media.os.replace
    def delayed_replace(source: str | Path, destination: str | Path) -> None:
        wall_time.sleep(0.25)
        original_replace(source, destination)

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    monkeypatch.setattr(media.os, "replace", delayed_replace)
    target = download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", tmp_path / "video.mp4", total_timeout_seconds=1)
    assert target.read_bytes() == b"published"


def test_replace_failure_cleans_partial_after_worker_relinquishes_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}
    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"never-publish"
    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response: return Response()
    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    monkeypatch.setattr(media.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("replace failed")))
    target = tmp_path / "video.mp4"
    with pytest.raises(OSError, match="replace failed"):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", target)
    assert not target.exists()
    assert not Path(f"{target}.partial").exists()


def test_worker_never_unlinks_partial_after_publication_ownership_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import douyin_obsidian.media as media

    worker_unlink = threading.Event()

    class HeadResponse:
        status = 200
        ok = True
        headers: dict[str, str] = {}

    class Response:
        status_code = 200
        is_success = True
        headers: dict[str, str] = {}

        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        async def aiter_bytes(self): yield b"handoff"

    class Client:
        def __init__(self, **kwargs: object) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args: object) -> None: return None
        def stream(self, *args: object, **kwargs: object) -> Response: return Response()

    class Context:
        def head(self, *args: object, **kwargs: object) -> HeadResponse: return HeadResponse()
        def storage_state(self) -> dict[str, list[object]]: return {"cookies": []}

    target = tmp_path / "video.mp4"
    partial = Path(f"{target}.partial")
    original_unlink = Path.unlink

    def tracked_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == partial and threading.current_thread().name == "douyin-media-download":
            worker_unlink.set()
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    monkeypatch.setattr(Path, "unlink", tracked_unlink)
    monkeypatch.setattr(media.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("replace failed")))

    with pytest.raises(OSError, match="replace failed"):
        download_media(Context(), "https://v3-web.douyinvod.com/video.mp4", target)

    assert not worker_unlink.wait(0.3)
    assert not target.exists()
    assert not partial.exists()


def test_download_rejects_oversize_before_writing(tmp_path: Path) -> None:
    class Response:
        is_success = True
        headers = {"content-length": "101"}

        async def aiter_bytes(self):
            yield b"x" * 101

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, *args: object, **kwargs: object) -> Response:
            return Response()

    class Request:
        def head(self, url: str, **kwargs: object):
            return type("HeadResponse", (), {"status": 200, "ok": True, "headers": {}})()

        def storage_state(self) -> dict[str, list[object]]:
            return {"cookies": []}

    import douyin_obsidian.media as media

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(media.httpx, "AsyncClient", lambda **kwargs: Client())

    try:
        with pytest.raises(MediaTooLarge):
            download_media(Request(), "https://v3-web.douyinvod.com/x.mp4", tmp_path / "x.mp4", max_bytes=100)
        assert not (tmp_path / "x.mp4").exists()
    finally:
        monkeypatch.undo()


@pytest.mark.parametrize("headers", [{"content-length": "3"}, {}], ids=["lying-length", "missing-length"])
def test_download_streams_with_session_cookies_and_stops_at_actual_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    import douyin_obsidian.media as media

    target = tmp_path / "nested" / "video.mp4"
    partial = Path(f"{target}.partial")
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"stale")
    received: dict[str, object] = {}

    class Response:
        is_success = True

        async def aiter_bytes(self):
            yield b"abc"
            yield b"def"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class Client:
        def __init__(self, **kwargs: object) -> None:
            received.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str, **kwargs: object):
            assert method == "GET"
            assert url == "https://v3-web.douyinvod.com/x.mp4"
            received.update(kwargs)
            return Response()

    class Request:
        def head(self, url: str, **kwargs: object):
            return type("HeadResponse", (), {"status": 200, "ok": True, "headers": {}})()

        def storage_state(self) -> dict[str, list[dict[str, str]]]:
            return {"cookies": [{"name": "session", "value": "secret", "domain": "douyinvod.com", "path": "/"}]}

    Response.headers = headers
    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    with pytest.raises(MediaTooLarge):
        download_media(Request(), "https://v3-web.douyinvod.com/x.mp4", target, max_bytes=5)
    assert received["cookies"].get("session") == "secret"
    assert not partial.exists()
    assert not target.exists()


@pytest.mark.parametrize("max_bytes", [0, -1, 524_288_001])
def test_download_rejects_invalid_limits_and_removes_stale_partial(
    tmp_path: Path, max_bytes: int
) -> None:
    target = tmp_path / "video.mp4"
    partial = Path(f"{target}.partial")
    partial.write_bytes(b"stale")
    with pytest.raises(ValueError):
        download_media(object(), "https://v3-web.douyinvod.com/x.mp4", target, max_bytes=max_bytes)
    assert not partial.exists()


def test_download_cleans_partial_for_status_timeout_and_write_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    class Request:
        def head(self, url: str, **kwargs: object):
            return type("HeadResponse", (), {"status": 200, "ok": True, "headers": {}})()

        def storage_state(self) -> dict[str, list[object]]:
            return {"cookies": []}

    class Response:
        headers: dict[str, str] = {}

        def __init__(self, success: bool, chunks: list[bytes] | None = None) -> None:
            self.is_success = success
            self._chunks = chunks or []

        async def aiter_bytes(self):
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class Client:
        response: Response

        def __init__(self, **kwargs: object) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, *args: object, **kwargs: object) -> Response:
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    monkeypatch.setattr(media.httpx, "AsyncClient", Client)
    original_fsync = os.fsync
    for response, expected in (
        (Response(False), MediaUnavailable),
        (TimeoutError("network timeout"), MediaUnavailable),
        (Response(True, [b"ok"]), OSError),
    ):
        target = tmp_path / f"{expected.__name__}.mp4"
        partial = Path(f"{target}.partial")
        partial.write_bytes(b"stale")
        Client.response = response
        if expected is OSError:
            monkeypatch.setattr(media.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk")))
        with pytest.raises(expected):
            download_media(Request(), "https://v3-web.douyinvod.com/x.mp4", target)
        assert not partial.exists()
        if expected is OSError:
            monkeypatch.setattr(media.os, "fsync", original_fsync)


def test_resolve_media_url_uses_only_successful_media_responses() -> None:
    from douyin_obsidian.models import DiscoveredVideo

    class Response:
        def __init__(self, url: str, ok: bool, resource_type: str) -> None:
            self.url = url
            self.ok = ok
            self.headers = {"content-type": "video/mp4"}
            self.request = type("Request", (), {"resource_type": resource_type})()

    class Page:
        def __init__(self) -> None:
            self.listeners: list[object] = []

        def on(self, event: str, listener: object) -> None:
            self.listeners.append(listener)

        def remove_listener(self, event: str, listener: object) -> None:
            self.listeners.remove(listener)

        def goto(self, *args: object, **kwargs: object) -> None:
            for response in [
                Response("https://v3-web.douyinvod.com/failed.mp4", False, "media"),
                Response("https://v3-web.douyinvod.com/asset.mp4", True, "script"),
                Response("https://v3-web.douyinvod.com/play.mp4", True, "media"),
            ]:
                for listener in self.listeners:
                    listener(response)

        def locator(self, selector: str):
            return type("Body", (), {"inner_text": lambda self, **kwargs: ""})()

        def wait_for_timeout(self, timeout: int) -> None:
            raise AssertionError("a playable response was already captured")

    assert resolve_media_url(Page(), DiscoveredVideo("1", "title", "https://www.douyin.com/video/1")).url == "https://v3-web.douyinvod.com/play.mp4"


def test_extract_audio_reports_no_audio_as_a_skip_and_removes_partial_output(
    tmp_path: Path
) -> None:
    video = tmp_path / "silent.mp4"
    audio = tmp_path / "audio.wav"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=16x16:r=2", "-t", "1", str(video),
        ],
        check=True, capture_output=True, text=True, timeout=30,
    )
    with pytest.raises(NoAudioStream):
        extract_audio(video, audio)
    assert not audio.exists()


def test_extract_frames_excludes_stale_files_and_cleans_partial_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for number in range(10):
        (frames_dir / f"stale-{number}.jpg").write_bytes(b"old")

    def generate(command: list[str], **kwargs: object) -> None:
        output_dir = Path(command[-1]).parent
        for number in range(3):
            (output_dir / f"{number:06d}.jpg").write_bytes(b"new")

    monkeypatch.setattr(media, "_run_ffmpeg", generate)
    results = extract_frames(tmp_path / "input.mp4", frames_dir, every_seconds=1, max_frames=2)
    assert len(results) == 2
    assert all("stale" not in path.name and path.is_file() for path in results)
    assert not list(frames_dir.glob(".partial-*"))


def test_ffmpeg_failure_cleans_partial_outputs_and_redacts_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import douyin_obsidian.media as media

    audio = tmp_path / "audio.wav"

    def fail(command: list[str], **kwargs: object) -> None:
        Path(command[-1]).write_bytes(b"partial")
        raise MediaProcessingError("failure at C:\\private\\input.mp4 and https://v3-web.douyinvod.com/x?token=secret")

    monkeypatch.setattr(media, "_run_ffmpeg", fail)
    with pytest.raises(MediaProcessingError):
        extract_audio(tmp_path / "input.mp4", audio)
    assert not audio.exists()
    assert "C:\\private" not in media._sanitized_stderr("C:\\private\\input.mp4 https://v3-web.douyinvod.com/x?token=secret")
    assert "token=secret" not in media._sanitized_stderr("C:\\private\\input.mp4 https://v3-web.douyinvod.com/x?token=secret")


def test_extracts_audio_and_frames_from_generated_local_media(tmp_path: Path) -> None:
    video = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    audio = extract_audio(video, tmp_path / "audio.wav")
    frames = extract_frames(video, tmp_path / "frames", every_seconds=1, max_frames=4)

    assert audio.is_file()
    assert frames
    assert all(frame.suffix == ".jpg" and frame.is_file() for frame in frames)
    assert all(path.is_relative_to(tmp_path) for path in [audio, *frames])
