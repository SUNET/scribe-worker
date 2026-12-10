import io
import os
import subprocess
import tempfile
import wave

from utils.log import get_logger
from utils.settings import get_settings

settings = get_settings()


def _run_cmd_pipe(command: list[str]) -> bytes:
    """
    Run a command and return its stdout as bytes.
    Raises an exception with stderr details on failure.
    """
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {result.stderr.decode(errors='replace')}"
        )

    return result.stdout


def _run_cmd_tempfile(command: list[str]) -> bytes:
    """
    Run an ffmpeg command, writing output to a temp MP4 file (needed for
    +faststart, which requires seekable output), and return its bytes.
    The output path is appended to the command.
    Raises an exception with stderr details on failure.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        result = subprocess.run(
            [*command, "-y", tmp.name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Command failed (exit {result.returncode}): "
                f"{result.stderr.decode(errors='replace')}"
            )

        return tmp.read()


def has_video_stream(input_path: str) -> bool:
    """
    Check if the input file contains a video stream using ffprobe.
    Attached pictures (e.g. album art in MP3s) are not counted as video.
    """
    ffprobe_path = (
        os.path.join(os.path.dirname(settings.FFMPEG_PATH), "ffprobe")
        if os.path.dirname(settings.FFMPEG_PATH)
        else "ffprobe"
    )

    try:
        result = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "stream_disposition=attached_pic",
                "-of",
                "csv=p=0",
                input_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            return False
        return any(
            line.strip() == b"0" for line in result.stdout.splitlines()
        )
    except Exception:
        return False


def downscale_video(input_path: str) -> bytes:
    """
    Downscale video to a smaller size.
    Returns the MP4 data as bytes.
    """
    command = [
        settings.FFMPEG_PATH,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        input_path,
        "-vf",
        "scale=-2:240:flags=bilinear",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "24",
        "-keyint_min",
        "24",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-movflags",
        "+faststart",
    ]

    return _run_cmd_tempfile(command)


def downsample_audio(input_path: str) -> bytes:
    """
    Downsample audio to an MP4 with faststart (moov atom at the start).
    Uses a temp file since faststart requires a seekable output.
    Returns the MP4 data as bytes.
    """
    command = [
        settings.FFMPEG_PATH,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        input_path,
        "-vn",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-movflags",
        "+faststart",
    ]

    return _run_cmd_tempfile(command)


def transcode_to_wav(input_path: str) -> bytes:
    """
    Transcode to 16kHz mono signed 16-bit PCM wrapped in a WAV header.
    Returns WAV data as bytes.
    """
    command = [
        settings.FFMPEG_PATH,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        input_path,
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]

    pcm_data = _run_cmd_pipe(command)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_data)
    return buf.getvalue()
