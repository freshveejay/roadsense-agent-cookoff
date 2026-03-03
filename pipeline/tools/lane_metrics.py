"""Lane position analysis using Hough line detection.

Heuristic-based lane departure detection — no ML model needed.
Analyzes lane markings in the lower portion of dashcam frames.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from pipeline.evidence_schema import LaneDriftDirection, LaneMetrics

logger = logging.getLogger(__name__)

# ROI: bottom 40% of frame, full width
ROI_TOP_RATIO = 0.6

# Hough line parameters — tuned for 1280x960 dashcam frames
CANNY_LOW = 50
CANNY_HIGH = 150
HOUGH_THRESHOLD = 80
HOUGH_MIN_LINE_LENGTH = 120
HOUGH_MAX_LINE_GAP = 30

# Lane departure thresholds
# Only trigger departures when BOTH lines detected (reliable measurement)
DEPARTURE_DRIFT_THRESHOLD = 0.6


def _preprocess_roi(frame: np.ndarray) -> tuple[np.ndarray, int]:
    """Extract and preprocess the road ROI from a frame."""
    h, w = frame.shape[:2]
    roi_top = int(h * ROI_TOP_RATIO)

    roi = frame[roi_top:h, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

    return edges, roi_top


def _detect_lane_lines(edges: np.ndarray) -> tuple[list, list]:
    """Detect left and right lane lines using Hough transform."""
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )

    if lines is None:
        return [], []

    h, w = edges.shape
    center_x = w // 2
    left_lines = []
    right_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        # Filter near-horizontal lines
        if abs(y2 - y1) < 10:
            continue

        slope = (y2 - y1) / (x2 - x1 + 1e-6)

        # Filter by slope angle (lane lines are ~30-70 degrees)
        if abs(slope) < 0.3 or abs(slope) > 3.0:
            continue

        mid_x = (x1 + x2) / 2
        if mid_x < center_x and slope < 0:
            left_lines.append(line[0])
        elif mid_x > center_x and slope > 0:
            right_lines.append(line[0])

    return left_lines, right_lines


def _estimate_drift(
    left_lines: list,
    right_lines: list,
    frame_width: int,
) -> tuple[LaneDriftDirection, float]:
    """Estimate lane drift from detected lane lines."""
    center_x = frame_width / 2

    if not left_lines and not right_lines:
        return LaneDriftDirection.CENTER, 0.0

    # Calculate average x-position of lane line bottoms
    left_x = None
    right_x = None

    if left_lines:
        left_bottoms = []
        for x1, y1, x2, y2 in left_lines:
            bottom = x1 if y1 > y2 else x2
            left_bottoms.append(bottom)
        left_x = np.mean(left_bottoms)

    if right_lines:
        right_bottoms = []
        for x1, y1, x2, y2 in right_lines:
            bottom = x1 if y1 > y2 else x2
            right_bottoms.append(bottom)
        right_x = np.mean(right_bottoms)

    if left_x is not None and right_x is not None:
        lane_center = (left_x + right_x) / 2
        lane_width = right_x - left_x
        if lane_width > 0:
            drift = (center_x - lane_center) / (lane_width / 2)
            drift = np.clip(drift, -1, 1)
            if drift > 0.15:
                return LaneDriftDirection.RIGHT, abs(drift)
            elif drift < -0.15:
                return LaneDriftDirection.LEFT, abs(drift)
            return LaneDriftDirection.CENTER, abs(drift)

    elif left_x is not None:
        # Only left line — estimate relative position but cap magnitude
        # With one line, we can't reliably detect departures, so cap at low magnitude
        drift = (center_x - left_x) / center_x
        return LaneDriftDirection.RIGHT, min(abs(drift) * 0.5, 0.4)

    elif right_x is not None:
        # Only right line — estimate relative position but cap magnitude
        drift = (right_x - center_x) / center_x
        return LaneDriftDirection.LEFT, min(abs(drift) * 0.5, 0.4)

    return LaneDriftDirection.CENTER, 0.0


def analyze_lane(
    frame: np.ndarray,
    timestamp: float,
    frame_idx: int,
) -> LaneMetrics:
    """Analyze lane position for a single frame."""
    edges, roi_top = _preprocess_roi(frame)
    left_lines, right_lines = _detect_lane_lines(edges)

    drift_dir, drift_mag = _estimate_drift(left_lines, right_lines, frame.shape[1])

    both_lines = len(left_lines) > 0 and len(right_lines) > 0
    return LaneMetrics(
        timestamp=timestamp,
        frame_idx=frame_idx,
        drift_direction=drift_dir,
        drift_magnitude=drift_mag,
        left_line_detected=len(left_lines) > 0,
        right_line_detected=len(right_lines) > 0,
        # Only flag departure when both lines are detected (reliable measurement)
        departure_detected=both_lines and drift_mag > DEPARTURE_DRIFT_THRESHOLD,
    )


def analyze_lanes(
    frames: list[np.ndarray],
    timestamps: list[float],
    frame_indices: list[int],
) -> list[LaneMetrics]:
    """Analyze lane position across a sequence of frames."""
    metrics = []
    for frame, ts, idx in zip(frames, timestamps, frame_indices):
        m = analyze_lane(frame, ts, idx)
        metrics.append(m)

    departures = sum(1 for m in metrics if m.departure_detected)
    logger.info(f"Lane analysis: {departures} departures from {len(frames)} frames")
    return metrics
