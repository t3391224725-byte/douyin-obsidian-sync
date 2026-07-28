from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import asyncio
import ipaddress
import socket
import threading
from dataclasses import dataclass
from uuid import uuid4
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import imageio_ffmpeg
import httpx

from douyin_obsidian.models import DiscoveredVideo


MAX_MEDIA_BYTES = 524_288_000
MEDIA_RESPONSE_WAIT_MS = 20_000
FFMPEG_TIMEOUT_SECONDS = 300
MAX_REDIRECT_HOPS = 3
DOWNLOAD_TOTAL_TIMEOUT_SECONDS = 120.0
_APPROVED_MEDIA_HOST_SUFFIXES = (
    "douyinvod.com",
    "douyinpic.com",
    "bytecdn.cn",
    "byteimg.com",
    "ibyteimg.com",
    "zjcdn.com",
    "snssdk.com",
)


@dataclass(frozen=True)
class MediaSource:
    url: str
    headers: tuple[tuple[str, str], ...] = ()


class UnsupportedContent(RuntimeError):
    """Raised for deleted, live, or image-only Douyin content."""


class MediaUnavailable(RuntimeError):
    """Raised when no playable HTTPS media response is available."""


class MediaTooLarge(RuntimeError):
    """Raised when media exceeds the configured size limit."""


class MediaProcessingError(RuntimeError):
    """Raised when local FFmpeg preprocessing fails."""


class NoAudioStream(UnsupportedContent):
    """Raised when a playable video has no usable audio stream."""


def is_video_response(url: str, content_type: str) -> bool:
    """Return whether a response can plausibly be an MP4/video payload."""
    path = urlparse(url).path.lower()
    mime = content_type.split(";", 1)[0].strip().lower()
    return path.endswith(".mp4") or mime.startswith("video/")


def _response_content_type(response: Any) -> str:
    headers = getattr(response, "headers", {})
    for name, value in headers.items():
        if name.lower() == "content-type":
            return str(value)
    return ""


def _unsupported_body_text(body_text: str) -> bool:
    indicators = (
        "视频已删除",
        "该视频已被删除",
        "内容已删除",
        "直播中",
        "正在直播",
        "图文",
        "图片作品",
    )
    return any(indicator in body_text for indicator in indicators)


def _safe_source_headers(headers: Any) -> tuple[tuple[str, str], ...]:
    allowed = {"referer": "Referer", "user-agent": "User-Agent", "accept": "Accept"}
    captured: dict[str, str] = {}
    for name, value in getattr(headers, "items", lambda: [])():
        normalized = str(name).lower()
        if normalized in allowed:
            captured[allowed[normalized]] = str(value)
    return tuple((name, captured[name]) for name in ("Referer", "User-Agent", "Accept") if name in captured)


def resolve_media_url(page: Any, video: DiscoveredVideo) -> MediaSource:
    """Capture the first playable HTTPS response while visiting one video page."""
    candidates: list[MediaSource] = []

    def capture(response: Any) -> None:
        url = str(getattr(response, "url", ""))
        resource_type = getattr(getattr(response, "request", None), "resource_type", "")
        try:
            approved_url = _require_approved_media_url(url)
        except MediaUnavailable:
            return
        if (
            getattr(response, "ok", False)
            and resource_type == "media"
            and is_video_response(approved_url, _response_content_type(response))
        ):
            candidates.append(MediaSource(approved_url, _safe_source_headers(getattr(response.request, "headers", {}))))

    page.on("response", capture)
    deadline = time.monotonic() + MEDIA_RESPONSE_WAIT_MS / 1_000
    try:
        page.goto(video.url, wait_until="domcontentloaded", timeout=MEDIA_RESPONSE_WAIT_MS)
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1_000))
        body_text = page.locator("body").inner_text(timeout=remaining_ms)
        if _unsupported_body_text(body_text):
            raise UnsupportedContent("content is deleted, live, or image-only")
        if not candidates:
            remaining_ms = int((deadline - time.monotonic()) * 1_000)
            if remaining_ms > 0:
                page.wait_for_timeout(remaining_ms)
        if not candidates:
            raise MediaUnavailable("no playable HTTPS media response was captured")
        return candidates[0]
    finally:
        remove_listener = getattr(page, "remove_listener", None)
        if callable(remove_listener):
            remove_listener("response", capture)


def _content_length(headers: Any) -> int | None:
    for name, value in getattr(headers, "items", lambda: [])():
        if str(name).lower() == "content-length":
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _header(headers: Any, name: str) -> str | None:
    for key, value in getattr(headers, "items", lambda: [])():
        if str(key).lower() == name.lower():
            return str(value)
    return None


def _require_approved_media_url(url: str, *, resolver: Any | None = None) -> str:
    parsed = urlparse(url)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise MediaUnavailable("media URL must be an approved HTTPS URL")
    try:
        port = parsed.port
    except ValueError as error:
        raise MediaUnavailable("media URL port is invalid") from error
    if port not in (None, 443):
        raise MediaUnavailable("media URL must use the HTTPS port")
    hostname = parsed.hostname.rstrip(".").lower()
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise MediaUnavailable("media URL must not use an IP address")
    if not any(
        hostname == suffix or hostname.endswith(f".{suffix}")
        for suffix in _APPROVED_MEDIA_HOST_SUFFIXES
    ):
        raise MediaUnavailable("media URL host is not approved")
    resolve = resolver or socket.getaddrinfo
    try:
        answers = resolve(hostname, 443, type=socket.SOCK_STREAM)
    except (OSError, socket.gaierror) as error:
        raise MediaUnavailable("media URL host could not be resolved") from error
    if not answers:
        raise MediaUnavailable("media URL host could not be resolved")
    try:
        addresses = [
            ipaddress.ip_address(str(answer[4][0]).split("%", 1)[0])
            for answer in answers
        ]
    except (IndexError, TypeError, ValueError) as error:
        raise MediaUnavailable("media URL host returned an invalid address") from error
    if any(not address.is_global for address in addresses):
        raise MediaUnavailable("media URL host must resolve only to public addresses")
    return url


def _require_https(url: str) -> str:
    return _require_approved_media_url(url)


def _redirect_target(current_url: str, headers: Any) -> str:
    location = _header(headers, "location")
    if not location:
        raise MediaUnavailable("redirect response did not include a location")
    return _require_approved_media_url(urljoin(current_url, location))


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise MediaUnavailable("media download deadline exceeded")


def _response_status(response: Any) -> int:
    status = getattr(response, "status", getattr(response, "status_code", 0))
    return int(status) if status is not None else 0


def _preflight_url(request_context: Any, url: str, deadline: float) -> str:
    current_url = _require_approved_media_url(url)
    for _ in range(MAX_REDIRECT_HOPS + 1):
        _check_deadline(deadline)
        try:
            remaining_ms = min(
                MEDIA_RESPONSE_WAIT_MS,
                max(1, int((deadline - time.monotonic()) * 1_000)),
            )
            response = request_context.head(
                current_url,
                timeout=remaining_ms,
                max_redirects=0,
            )
        except Exception as error:
            raise MediaUnavailable("media HEAD preflight failed") from error
        status = _response_status(response)
        if 300 <= status < 400:
            current_url = _redirect_target(current_url, response.headers)
            continue
        if not getattr(response, "ok", False):
            raise MediaUnavailable("media HEAD preflight returned a non-success status")
        return current_url
    raise MediaUnavailable("media HEAD preflight exceeded redirect limit")


def _target_cookies(cookie_snapshot: list[dict[str, Any]], url: str) -> httpx.Cookies:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    path = parsed.path or "/"
    cookies = httpx.Cookies()
    for cookie in cookie_snapshot:
        domain = str(cookie.get("domain", "")).lstrip(".").lower()
        cookie_path = str(cookie.get("path", "/"))
        if (
            not domain
            or not (host == domain or host.endswith(f".{domain}"))
            or not path.startswith(cookie_path)
            or (bool(cookie.get("secure")) and parsed.scheme != "https")
        ):
            continue
        cookies.set(
            str(cookie["name"]),
            str(cookie["value"]),
            domain=domain,
            path=cookie_path,
        )
    return cookies


async def _download_media_async(
    source: MediaSource,
    cookie_snapshot: list[dict[str, Any]],
    target: Path,
    deadline: float,
    max_bytes: int,
    cancel_event: threading.Event,
) -> Path:
    current_url = source.url
    try:
        async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
            async with httpx.AsyncClient(
                follow_redirects=False, timeout=20.0, trust_env=False
            ) as client:
                for _ in range(MAX_REDIRECT_HOPS + 1):
                    _check_deadline(deadline)
                    current_url = _require_approved_media_url(current_url)
                    cookies = _target_cookies(cookie_snapshot, current_url)
                    async with client.stream(
                        "GET",
                        current_url,
                        headers=dict(source.headers),
                        cookies=cookies,
                    ) as response:
                        status = _response_status(response)
                        if 300 <= status < 400:
                            _check_deadline(deadline)
                            current_url = _redirect_target(current_url, response.headers)
                            continue
                        if not response.is_success:
                            raise MediaUnavailable("media request returned a non-success status")
                        declared_length = _content_length(response.headers)
                        if declared_length is not None and declared_length > max_bytes:
                            raise MediaTooLarge("declared media size exceeds the configured limit")
                        bytes_written = 0
                        with target.with_name(f"{target.name}.partial").open("xb") as handle:
                            async for chunk in response.aiter_bytes():
                                if cancel_event.is_set():
                                    raise MediaUnavailable("media download cancelled")
                                _check_deadline(deadline)
                                bytes_written += len(chunk)
                                if bytes_written > max_bytes:
                                    raise MediaTooLarge("media size exceeds the configured limit")
                                handle.write(chunk)
                            handle.flush()
                            os.fsync(handle.fileno())
                            if cancel_event.is_set():
                                raise MediaUnavailable("media download cancelled")
                    break
                else:
                    raise MediaUnavailable("media request exceeded redirect limit")
    except TimeoutError as error:
        raise MediaUnavailable("media download deadline exceeded") from error
    return target


def download_media(
    request_context: Any,
    url: str | MediaSource,
    target: Path,
    max_bytes: int = MAX_MEDIA_BYTES,
    *,
    total_timeout_seconds: float = DOWNLOAD_TOTAL_TIMEOUT_SECONDS,
) -> Path:
    """Synchronously run a cancellable HTTPS-only media download."""
    partial = target.with_name(f"{target.name}.partial")
    partial.unlink(missing_ok=True)
    if not 0 < max_bytes <= MAX_MEDIA_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_MEDIA_BYTES}")
    if total_timeout_seconds <= 0:
        raise ValueError("total_timeout_seconds must be positive")
    target.parent.mkdir(parents=True, exist_ok=True)
    source = url if isinstance(url, MediaSource) else MediaSource(url)
    source = MediaSource(source.url, _safe_source_headers(dict(source.headers)))
    deadline = time.monotonic() + total_timeout_seconds
    final_url = _preflight_url(request_context, source.url, deadline)
    cookie_snapshot = list(request_context.storage_state().get("cookies", []))
    worker_source = MediaSource(final_url, source.headers)
    result: dict[str, Path | BaseException] = {}
    completed = threading.Event()
    worker_finished = threading.Event()
    cancel_event = threading.Event()
    publication_decision = threading.Event()
    publish_allowed = threading.Event()
    publication_started = False

    def run_worker() -> None:
        try:
            result["path"] = asyncio.run(
                _download_media_async(worker_source, cookie_snapshot, target, deadline, max_bytes, cancel_event)
            )
        except BaseException as error:
            result["error"] = error
        finally:
            completed.set()
            publication_decision.wait(max(0.0, deadline - time.monotonic()))
            if not publish_allowed.is_set():
                partial.unlink(missing_ok=True)
            worker_finished.set()

    worker = threading.Thread(target=run_worker, name="douyin-media-download", daemon=True)
    worker.start()
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not completed.wait(remaining):
            cancel_event.set()
            publication_decision.set()
            worker_finished.wait(0.1)
            if worker_finished.is_set():
                partial.unlink(missing_ok=True)
            raise MediaUnavailable("media download deadline exceeded")
        worker.join(timeout=0)
        if error := result.get("error"):
            cancel_event.set()
            publication_decision.set()
            worker_finished.wait(0.1)
            raise error
        if time.monotonic() >= deadline or cancel_event.is_set():
            cancel_event.set()
            publication_decision.set()
            partial.unlink(missing_ok=True)
            raise MediaUnavailable("media download deadline exceeded")
        publish_allowed.set()
        publication_started = True
        os.replace(partial, target)
    except Exception:
        cancel_event.set()
        publication_decision.set()
        if publication_started or worker_finished.is_set():
            partial.unlink(missing_ok=True)
        raise
    finally:
        publication_decision.set()
    return target


def build_audio_command(ffmpeg: str, video_path: Path, audio_path: Path) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(audio_path),
    ]


def build_frames_command(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    every_seconds: int,
    max_frames: int,
) -> list[str]:
    if every_seconds <= 0 or max_frames <= 0:
        raise ValueError("frame interval and maximum frame count must be positive")
    frames_dir.mkdir(parents=True, exist_ok=True)
    filter_expression = (
        f"select='not(mod(t,{every_seconds}))',scale='min(1280,iw)':-2"
    )
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        filter_expression,
        "-vsync",
        "vfr",
        "-frames:v",
        str(max_frames),
        str(frames_dir / "%06d.jpg"),
    ]


def _sanitized_stderr(stderr: str | bytes | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    cleaned = "".join(character for character in (stderr or "") if character.isprintable() or character in "\n\t")
    cleaned = re.sub(r"https?://[^\s]+", "[URL]", cleaned)
    cleaned = re.sub(r"(?:(?:[A-Za-z]:[\\/])|/)[^\s'\"`]+", "[PATH]", cleaned)
    return cleaned[-500:]


def _has_no_audio_stream(stderr: str | bytes | None) -> bool:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    normalized = (stderr or "").lower()
    return "does not contain any stream" in normalized or "matches no streams" in normalized


def _run_ffmpeg(command: list[str], *, no_audio_is_skip: bool = False) -> None:
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        if no_audio_is_skip and _has_no_audio_stream(getattr(error, "stderr", None)):
            raise NoAudioStream("video has no usable audio stream") from error
        stderr = _sanitized_stderr(getattr(error, "stderr", None))
        message = "FFmpeg preprocessing failed"
        if stderr:
            message = f"{message}: {stderr}"
        raise MediaProcessingError(message) from error


def extract_audio(video_path: Path, audio_path: Path) -> Path:
    """Extract mono 16 kHz PCM WAV audio with the bundled FFmpeg executable."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run_ffmpeg(
            build_audio_command(imageio_ffmpeg.get_ffmpeg_exe(), video_path, audio_path),
            no_audio_is_skip=True,
        )
    except Exception:
        audio_path.unlink(missing_ok=True)
        raise
    return audio_path


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    every_seconds: int,
    max_frames: int,
) -> list[Path]:
    """Extract bounded JPEG evidence frames with the bundled FFmpeg executable."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    partial_dir = frames_dir / f".partial-{run_id}"
    try:
        _run_ffmpeg(
            build_frames_command(
                imageio_ffmpeg.get_ffmpeg_exe(),
                video_path,
                partial_dir,
                every_seconds,
                max_frames,
            )
        )
        generated: list[Path] = []
        for frame in sorted(partial_dir.glob("*.jpg"))[:max_frames]:
            destination = frames_dir / f"{run_id}-{frame.name}"
            os.replace(frame, destination)
            generated.append(destination)
        return generated
    finally:
        shutil.rmtree(partial_dir, ignore_errors=True)
