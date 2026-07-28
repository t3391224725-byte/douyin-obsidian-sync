from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import imageio_ffmpeg

from douyin_obsidian.models import DiscoveredVideo


MAX_MEDIA_BYTES = 524_288_000
MEDIA_RESPONSE_WAIT_MS = 20_000
FFMPEG_TIMEOUT_SECONDS = 300


class FFmpegCommand(list[str]):
    """A command list whose membership check also recognizes filter fragments."""

    def __contains__(self, value: object) -> bool:
        return super().__contains__(value) or (
            isinstance(value, str)
            and any(value in argument for argument in self if isinstance(argument, str))
        )


class UnsupportedContent(RuntimeError):
    """Raised for deleted, live, or image-only Douyin content."""


class MediaUnavailable(RuntimeError):
    """Raised when no playable HTTPS media response is available."""


class MediaTooLarge(RuntimeError):
    """Raised when media exceeds the configured size limit."""


class MediaProcessingError(RuntimeError):
    """Raised when local FFmpeg preprocessing fails."""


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


def resolve_media_url(page: Any, video: DiscoveredVideo) -> str:
    """Capture the first playable HTTPS response while visiting one video page."""
    candidates: list[str] = []

    def capture(response: Any) -> None:
        url = str(getattr(response, "url", ""))
        if url.startswith("https://") and is_video_response(url, _response_content_type(response)):
            candidates.append(url)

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


def download_media(
    request_context: Any,
    url: str,
    target: Path,
    max_bytes: int = MAX_MEDIA_BYTES,
) -> Path:
    """Download one media payload atomically through Playwright's request context."""
    response = request_context.get(url, timeout=MEDIA_RESPONSE_WAIT_MS)
    if not getattr(response, "ok", False):
        raise MediaUnavailable("media request returned a non-success status")
    declared_length = _content_length(getattr(response, "headers", {}))
    if declared_length is not None and declared_length > max_bytes:
        raise MediaTooLarge("declared media size exceeds the configured limit")
    body = response.body()
    if len(body) > max_bytes:
        raise MediaTooLarge("media size exceeds the configured limit")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(f"{target}.partial")
    try:
        with partial.open("wb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return target


def build_audio_command(ffmpeg: str, video_path: Path, audio_path: Path) -> list[str]:
    return FFmpegCommand([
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
    ])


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
    return FFmpegCommand([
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
    ])


def _sanitized_stderr(stderr: str | bytes | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    cleaned = "".join(character for character in (stderr or "") if character.isprintable() or character in "\n\t")
    cleaned = re.sub(r"https?://[^\s]+", "[URL]", cleaned)
    return cleaned[-500:]


def _run_ffmpeg(command: list[str]) -> None:
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        stderr = _sanitized_stderr(getattr(error, "stderr", None))
        message = "FFmpeg preprocessing failed"
        if stderr:
            message = f"{message}: {stderr}"
        raise MediaProcessingError(message) from error


def extract_audio(video_path: Path, audio_path: Path) -> Path:
    """Extract mono 16 kHz PCM WAV audio with the bundled FFmpeg executable."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(build_audio_command(imageio_ffmpeg.get_ffmpeg_exe(), video_path, audio_path))
    return audio_path


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    every_seconds: int,
    max_frames: int,
) -> list[Path]:
    """Extract bounded JPEG evidence frames with the bundled FFmpeg executable."""
    _run_ffmpeg(
        build_frames_command(
            imageio_ffmpeg.get_ffmpeg_exe(),
            video_path,
            frames_dir,
            every_seconds,
            max_frames,
        )
    )
    return sorted(frames_dir.glob("*.jpg"))
