"""Video ingest module — ffmpeg decode, frame sampling, audio extraction.

Extracts frames at configurable FPS and optionally extracts audio for ASR.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoMeta:
    """Metadata extracted from input video."""

    path: str
    width: int
    height: int
    fps: float
    duration_seconds: float
    total_frames: int
    has_audio: bool
    codec: str = ""


@dataclass
class SampledFrames:
    """Result of frame sampling."""

    meta: VideoMeta
    frames: list[np.ndarray] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    audio_path: str | None = None


def probe_video(video_path: str | Path) -> VideoMeta:
    """Extract video metadata using ffprobe."""
    video_path = str(video_path)
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)

    video_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])

    # Parse FPS from r_frame_rate (e.g., "30000/1001")
    fps_parts = video_stream.get("r_frame_rate", "30/1").split("/")
    fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else float(fps_parts[0])

    duration = float(info["format"].get("duration", 0))
    total_frames = int(video_stream.get("nb_frames", int(duration * fps)))

    return VideoMeta(
        path=video_path,
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        fps=fps,
        duration_seconds=duration,
        total_frames=total_frames,
        has_audio=has_audio,
        codec=video_stream.get("codec_name", ""),
    )


def extract_audio(video_path: str | Path, output_dir: str | Path | None = None) -> str | None:
    """Extract audio track as WAV for ASR processing."""
    video_path = str(video_path)
    meta = probe_video(video_path)
    if not meta.has_audio:
        return None

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="roadsense_audio_")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = str(output_dir / "audio.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        audio_path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return audio_path


def burn_timestamp(frame: np.ndarray, timestamp: float, height: int = 30) -> np.ndarray:
    """Burn a timestamp bar into the bottom of a frame.

    Cosmos Reason 2 is trained to read bottom-of-frame timestamps for
    temporal localization.
    """
    h, w = frame.shape[:2]
    result = frame.copy()

    # Black bar at bottom
    result[h - height : h, :] = 0

    # Format timestamp
    minutes = int(timestamp // 60)
    seconds = timestamp % 60
    ts_text = f"{minutes:02d}:{seconds:05.2f}"

    # Use OpenCV putText (simple, no font dependencies)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    text_size = cv2.getTextSize(ts_text, font, font_scale, thickness)[0]
    text_x = (w - text_size[0]) // 2
    text_y = h - (height - text_size[1]) // 2

    cv2.putText(result, ts_text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)
    return result


def sample_frames(
    video_path: str | Path,
    sample_fps: float = 2.0,
    extract_audio_track: bool = True,
    output_dir: str | Path | None = None,
) -> SampledFrames:
    """Sample frames from video at given FPS rate.

    Returns raw frames for analysis. Use burn_timestamp() on individual frames
    when saving keyframes for Cosmos (to avoid interfering with perception analysis).

    Args:
        video_path: Path to input video file.
        sample_fps: Target sampling rate (frames per second).
        extract_audio_track: Whether to extract audio for ASR.
        output_dir: Directory for audio output.

    Returns:
        SampledFrames with decoded frames, timestamps, and optional audio path.
    """
    video_path = str(video_path)
    meta = probe_video(video_path)

    # Calculate frame interval
    frame_interval = max(1, int(round(meta.fps / sample_fps)))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    frame_indices: list[int] = []

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                timestamp = frame_idx / meta.fps
                # Store raw frame — timestamps burned only when saving keyframes
                frames.append(frame)
                timestamps.append(timestamp)
                frame_indices.append(frame_idx)

            frame_idx += 1
    finally:
        cap.release()

    # Extract audio if requested
    audio_path = None
    if extract_audio_track:
        audio_path = extract_audio(video_path, output_dir)

    return SampledFrames(
        meta=meta,
        frames=frames,
        timestamps=timestamps,
        frame_indices=frame_indices,
        audio_path=audio_path,
    )


def save_keyframe(frame: np.ndarray, output_path: str | Path) -> str:
    """Save a single frame as JPEG."""
    output_path = str(output_path)
    cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return output_path
