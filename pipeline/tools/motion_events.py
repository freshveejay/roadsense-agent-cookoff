"""Optical flow → motion events (hard_brake, hard_accel, swerve, jerk).

Uses Farneback dense optical flow (CPU-based, no TensorRT dependency).
Analyzes ego-motion patterns from frame-to-frame flow fields.

Calibrated for Tesla dashcam (1280x960 @ 36fps) sampled at 2fps.
Raw flow magnitudes range 0-8+ for driving footage at this sample rate.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from pipeline.evidence_schema import MotionEvent, MotionType

logger = logging.getLogger(__name__)

# Thresholds calibrated on Tesla Model Y dashcam at 2fps sampling.
# Based on raw (un-normalized) optical flow mean component values in the road ROI.
# Typical ranges: mean_mag 0-14, vertical -4 to +4, horizontal -4 to +4.
# Tuned to flag only significant events (~10-20 per 2.5 min clip).
HARD_BRAKE_THRESHOLD = 3.5  # Vertical component > this = hard braking
HARD_ACCEL_THRESHOLD = 3.5  # Vertical component < -this = hard accel
SWERVE_THRESHOLD = 4.0  # |Horizontal component| > this = swerve/sharp turn
JERK_THRESHOLD = 6.0  # |Delta mean_mag| > this = sudden jerk
MOTION_MIN_THRESHOLD = 3.0  # Mean magnitude below this = stationary/steady


def compute_optical_flow(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
) -> np.ndarray:
    """Compute Farneback dense optical flow between two frames.

    Returns:
        Raw flow array of shape (H, W, 2) — flow_x and flow_y in pixels.
    """
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    return flow


def classify_motion(
    flow: np.ndarray,
    prev_mean_mag: float | None = None,
) -> tuple[MotionType, float, float, float]:
    """Classify ego-motion from raw optical flow field.

    Analyzes the lower-center region of the frame (road surface area)
    where ego-motion signal is strongest and sky/static objects are excluded.

    Returns:
        (event_type, normalized_magnitude, mean_mag, mean_angle)
    """
    h, w = flow.shape[:2]

    # Focus on lower-center: bottom 60% height, middle 60% width
    y_start, y_end = int(h * 0.4), h
    x_start, x_end = int(w * 0.2), int(w * 0.8)
    roi = flow[y_start:y_end, x_start:x_end]

    mag, ang = cv2.cartToPolar(roi[..., 0], roi[..., 1])
    mean_mag = float(np.mean(mag))
    mean_angle = float(np.mean(ang * 180 / np.pi))

    # Decompose into directional components using raw flow vectors
    vertical = float(np.mean(roi[..., 1]))  # +y = downward in image = forward motion
    horizontal = float(np.mean(roi[..., 0]))  # +x = rightward in image

    # Skip near-stationary frames first — jerk should only fire when moving
    if mean_mag < MOTION_MIN_THRESHOLD:
        return MotionType.STEADY, 0.0, mean_mag, mean_angle

    # Check for jerk (sudden change in overall magnitude) — only when above motion threshold
    if prev_mean_mag is not None:
        jerk = abs(mean_mag - prev_mean_mag)
        if jerk > JERK_THRESHOLD:
            norm = min(jerk / 4.0, 1.0)  # Consistent /4.0 normalization
            return MotionType.JERK, norm, mean_mag, mean_angle

    # Check for swerve (strong lateral flow)
    if abs(horizontal) > SWERVE_THRESHOLD:
        norm = min(abs(horizontal) / 4.0, 1.0)
        return MotionType.SWERVE, norm, mean_mag, mean_angle

    # Check for hard brake (scene expanding outward = deceleration)
    # When braking hard, flow vectors point outward from center → positive vertical in lower region
    if vertical > HARD_BRAKE_THRESHOLD:
        norm = min(vertical / 4.0, 1.0)
        return MotionType.HARD_BRAKE, norm, mean_mag, mean_angle

    # Check for hard acceleration (scene contracting inward)
    if vertical < -HARD_ACCEL_THRESHOLD:
        norm = min(abs(vertical) / 4.0, 1.0)
        return MotionType.HARD_ACCEL, norm, mean_mag, mean_angle

    return MotionType.STEADY, 0.0, mean_mag, mean_angle


def analyze_motion(
    frames: list[np.ndarray],
    timestamps: list[float],
    frame_indices: list[int],
) -> list[MotionEvent]:
    """Analyze ego-motion across a sequence of frames.

    Args:
        frames: Decoded video frames (BGR).
        timestamps: Timestamp for each frame.
        frame_indices: Original frame index for each frame.

    Returns:
        List of MotionEvents (only non-STEADY events).
    """
    if len(frames) < 2:
        return []

    events = []
    prev_mean_mag = None

    for i in range(1, len(frames)):
        flow = compute_optical_flow(frames[i - 1], frames[i])
        event_type, magnitude, mean_mag, mean_angle = classify_motion(flow, prev_mean_mag)

        if event_type != MotionType.STEADY:
            events.append(
                MotionEvent(
                    timestamp=timestamps[i],
                    frame_idx=frame_indices[i],
                    event_type=event_type,
                    magnitude=magnitude,
                    flow_magnitude_mean=mean_mag,
                    flow_angle_mean=mean_angle,
                )
            )

        prev_mean_mag = mean_mag

    logger.info(f"Motion analysis: {len(events)} events from {len(frames)} frames")
    return events
