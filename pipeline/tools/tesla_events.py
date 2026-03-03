"""Tesla event.json parser — extracts vehicle-native context from SavedClips.

Tesla SavedClips directories contain an event.json with metadata about
the trigger event: reason, acceleration, GPS coordinates, city, timestamp.

This data enriches Cosmos analysis with ground-truth vehicle intelligence
that vision alone cannot provide.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from pipeline.evidence_schema import TeslaEventContext

logger = logging.getLogger(__name__)

# Regex to extract acceleration value from trigger reason strings
# e.g. "sentry_aware_accel_0.490456" -> 0.490456
_ACCEL_RE = re.compile(r"accel[_]?([\d.]+)")

# Tesla SavedClips folder name is a timestamp: "2025-09-24_14-11-23"
_FOLDER_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")

# Time-of-day categories based on hour
_TIME_OF_DAY_RANGES = [
    (5, 9, "morning_rush"),
    (9, 12, "midday"),
    (12, 16, "afternoon"),
    (16, 19, "evening_rush"),
    (19, 22, "evening"),
    (22, 5, "night"),  # wraps around midnight
]


def _classify_time_of_day(hour: int) -> str:
    """Classify hour into a time-of-day category."""
    if 5 <= hour < 9:
        return "morning_rush"
    if 9 <= hour < 12:
        return "midday"
    if 12 <= hour < 16:
        return "afternoon"
    if 16 <= hour < 19:
        return "evening_rush"
    if 19 <= hour < 22:
        return "evening"
    return "night"


def _extract_accel(reason: str) -> Optional[float]:
    """Extract acceleration value (in g) from a trigger reason string."""
    match = _ACCEL_RE.search(reason)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _parse_trigger_reason(reason: str) -> tuple[str, bool, bool]:
    """Parse trigger reason into (human_readable, is_sentry, is_user_saved).

    Returns a cleaned-up description of the trigger event.
    """
    reason_lower = reason.lower()

    is_sentry = "sentry" in reason_lower
    is_user_saved = "user_interaction" in reason_lower

    # Map known trigger prefixes to human-readable descriptions
    if "sentry_aware_accel" in reason_lower:
        accel = _extract_accel(reason)
        accel_str = f" ({accel:.2f}g)" if accel else ""
        return f"Sentry Mode — acceleration detected{accel_str}", is_sentry, is_user_saved
    if "sentry_aware_object" in reason_lower:
        return "Sentry Mode — object detection", is_sentry, is_user_saved
    if "sentry_aware" in reason_lower:
        return "Sentry Mode — alert triggered", is_sentry, is_user_saved
    if "user_interaction_honk" in reason_lower:
        return "Driver saved — horn honk", is_sentry, True
    if "user_interaction_dashcam" in reason_lower:
        return "Driver saved — dashcam icon tapped", is_sentry, True
    if "user_interaction" in reason_lower:
        return "Driver saved — manual trigger", is_sentry, True

    # Fallback: clean up underscores
    return reason.replace("_", " ").strip(), is_sentry, is_user_saved


def _parse_timestamp(event_data: dict, folder_path: Optional[Path] = None) -> Optional[datetime]:
    """Extract timestamp from event.json or infer from folder name."""
    # Try event.json "timestamp" field first
    ts_str = event_data.get("timestamp")
    if ts_str:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S%z"):
            try:
                return datetime.strptime(ts_str, fmt)
            except ValueError:
                continue

    # Fallback: parse from folder name (e.g. "2025-09-24_14-11-23")
    if folder_path:
        match = _FOLDER_TS_RE.search(folder_path.name)
        if match:
            try:
                return datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                pass

    return None


def parse_tesla_event(event_json_path: str | Path) -> Optional[TeslaEventContext]:
    """Parse a Tesla event.json file into a TeslaEventContext.

    Args:
        event_json_path: Path to the event.json file.

    Returns:
        TeslaEventContext if parsing succeeds, None otherwise.
    """
    event_json_path = Path(event_json_path)
    if not event_json_path.exists():
        return None

    try:
        with open(event_json_path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to parse {event_json_path}: {e}")
        return None

    # Extract fields
    reason_raw = data.get("reason", "")
    trigger_description, is_sentry, is_user_saved = _parse_trigger_reason(reason_raw)
    trigger_accel = _extract_accel(reason_raw)

    # GPS
    latitude = None
    longitude = None
    for lat_key in ("est_lat", "lat", "latitude"):
        if lat_key in data:
            try:
                latitude = float(data[lat_key])
            except (ValueError, TypeError):
                pass
            break
    for lon_key in ("est_lon", "lon", "longitude"):
        if lon_key in data:
            try:
                longitude = float(data[lon_key])
            except (ValueError, TypeError):
                pass
            break

    city = data.get("city", None)
    street = data.get("street", None) or None  # empty string -> None

    # Timestamp
    event_ts = _parse_timestamp(data, event_json_path.parent)
    event_timestamp = event_ts.isoformat() if event_ts else None

    # Time-of-day and day-of-week
    time_of_day = None
    day_of_week = None
    if event_ts:
        time_of_day = _classify_time_of_day(event_ts.hour)
        day_of_week = event_ts.strftime("%A")

    # Cameras available
    cameras = []
    parent = event_json_path.parent
    for cam in ("front", "back", "left_repeater", "right_repeater"):
        if list(parent.glob(f"*-{cam}.mp4")):
            cameras.append(cam)

    return TeslaEventContext(
        event_timestamp=event_timestamp,
        trigger_reason=trigger_description,
        trigger_reason_raw=reason_raw,
        trigger_accel=trigger_accel,
        city=city,
        street=street,
        latitude=latitude,
        longitude=longitude,
        time_of_day=time_of_day,
        day_of_week=day_of_week,
        cameras_available=cameras,
        is_sentry_event=is_sentry,
        is_user_saved=is_user_saved,
    )


def discover_event_json(video_path: str | Path) -> Optional[Path]:
    """Auto-discover event.json near a video file.

    Search strategy:
    1. Same directory as the video file
    2. Parent directory (video may be in samples/ but event.json alongside)
    3. Sibling directory matching the Tesla SavedClips folder pattern

    Args:
        video_path: Path to the video file.

    Returns:
        Path to event.json if found, None otherwise.
    """
    video_path = Path(video_path).resolve()
    video_dir = video_path.parent

    # 1. Same directory
    candidate = video_dir / "event.json"
    if candidate.exists():
        return candidate

    # 2. Check if there's an event.json named after the video
    # e.g., video = "tesla_saved_2025-09-24_14-11-23.mp4"
    #        event = "tesla_saved_2025-09-24_14-11-23_event.json"
    stem = video_path.stem
    candidate = video_dir / f"{stem}_event.json"
    if candidate.exists():
        return candidate

    # 3. Extract timestamp from video name -> look for SavedClips folder
    match = _FOLDER_TS_RE.search(stem)
    if match:
        folder_ts = match.group(1)
        # Look in parent directory for a folder matching this timestamp
        for sibling in video_dir.parent.iterdir():
            if sibling.is_dir() and folder_ts in sibling.name:
                candidate = sibling / "event.json"
                if candidate.exists():
                    return candidate

    return None
