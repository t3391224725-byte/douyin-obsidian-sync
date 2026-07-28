from pathlib import Path
import subprocess

import imageio_ffmpeg
import pytest

from douyin_obsidian.media import (
    MediaTooLarge,
    build_audio_command,
    build_frames_command,
    download_media,
    extract_audio,
    extract_frames,
    is_video_response,
)


def test_video_response_requires_video_mime_or_mp4_path() -> None:
    assert is_video_response("https://cdn/x.mp4", "application/octet-stream")
    assert is_video_response("https://cdn/x", "video/mp4")
    assert not is_video_response("https://cdn/x.jpg", "image/jpeg")


def test_ffmpeg_commands_are_bounded_and_noninteractive(tmp_path: Path) -> None:
    audio = build_audio_command("ffmpeg", tmp_path / "in.mp4", tmp_path / "out.wav")
    frames = build_frames_command("ffmpeg", tmp_path / "in.mp4", tmp_path / "frames", 5, 120)
    assert audio[:4] == ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    assert ["-ac", "1", "-ar", "16000"] == audio[audio.index("-ac") : audio.index("-ac") + 4]
    assert "select='not(mod(t,5))'" in frames
    assert "120" in frames


def test_download_rejects_oversize_before_writing(tmp_path: Path) -> None:
    class Response:
        ok = True
        headers = {"content-length": "101"}

        def body(self) -> bytes:
            return b"x" * 101

    class Request:
        def get(self, url: str, **kwargs: object) -> Response:
            return Response()

    with pytest.raises(MediaTooLarge):
        download_media(Request(), "https://cdn/x.mp4", tmp_path / "x.mp4", max_bytes=100)
    assert not (tmp_path / "x.mp4").exists()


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
