"""Traffic control detection and compliance analysis.

Uses YOLO detections for stop signs and traffic lights, plus
color classification for light state (red/yellow/green).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from pipeline.evidence_schema import BBox, DetectedObject, TrafficControl, TrafficControlType

logger = logging.getLogger(__name__)

# Map YOLO class names to traffic control types
CONTROL_CLASS_MAP = {
    "stop sign": TrafficControlType.STOP_SIGN,
    "traffic light": None,  # Needs color classification
}


def classify_traffic_light_color(
    frame: np.ndarray,
    bbox: BBox,
) -> TrafficControlType | None:
    """Classify traffic light color from the bounding box region."""
    h, w = frame.shape[:2]
    x1 = max(0, int(bbox.x1))
    y1 = max(0, int(bbox.y1))
    x2 = min(w, int(bbox.x2))
    y2 = min(h, int(bbox.y2))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Define color ranges in HSV
    # Red (wraps around 0)
    red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    red_count = cv2.countNonZero(cv2.bitwise_or(red_mask1, red_mask2))

    # Yellow
    yellow_mask = cv2.inRange(hsv, np.array([15, 100, 100]), np.array([35, 255, 255]))
    yellow_count = cv2.countNonZero(yellow_mask)

    # Green
    green_mask = cv2.inRange(hsv, np.array([40, 50, 50]), np.array([90, 255, 255]))
    green_count = cv2.countNonZero(green_mask)

    total_pixels = roi.shape[0] * roi.shape[1]
    if total_pixels == 0:
        return None

    # Classify based on dominant color
    counts = {
        TrafficControlType.RED_LIGHT: red_count,
        TrafficControlType.YELLOW_LIGHT: yellow_count,
        TrafficControlType.GREEN_LIGHT: green_count,
    }

    best_type = max(counts, key=counts.get)
    best_ratio = counts[best_type] / total_pixels

    if best_ratio < 0.05:  # Minimum color presence (5% of bbox area)
        return None

    return best_type


def extract_traffic_controls(
    detections: list[DetectedObject],
    frames: list[np.ndarray],
    timestamps: list[float],
    frame_indices: list[int],
) -> list[TrafficControl]:
    """Extract traffic control detections from YOLO results.

    Enriches traffic light detections with color classification.
    Deduplicates to report each unique control at most once per 3-second window.
    """
    # Build frame lookup
    frame_map = {idx: frame for idx, frame in zip(frame_indices, frames)}

    raw_controls = []

    for det in detections:
        if det.label == "stop sign":
            raw_controls.append(
                TrafficControl(
                    timestamp=det.timestamp,
                    frame_idx=det.frame_idx,
                    control_type=TrafficControlType.STOP_SIGN,
                    bbox=det.bbox,
                    obeyed=None,  # Determined by motion analysis
                )
            )

        elif det.label == "traffic light":
            frame = frame_map.get(det.frame_idx)
            if frame is not None:
                light_type = classify_traffic_light_color(frame, det.bbox)
                if light_type is not None:
                    raw_controls.append(
                        TrafficControl(
                            timestamp=det.timestamp,
                            frame_idx=det.frame_idx,
                            control_type=light_type,
                            bbox=det.bbox,
                            obeyed=None,
                        )
                    )

    # Deduplicate: report each control type at most once per 3-second window
    cooldown = 3.0
    last_reported: dict[str, float] = {}
    controls = []
    for tc in sorted(raw_controls, key=lambda c: c.timestamp):
        key = tc.control_type.value
        last_time = last_reported.get(key)
        if last_time is not None and (tc.timestamp - last_time) < cooldown:
            continue
        last_reported[key] = tc.timestamp
        controls.append(tc)

    logger.info(
        f"Traffic controls: {len(controls)} reported (from {len(raw_controls)} raw detections)"
    )
    return controls
