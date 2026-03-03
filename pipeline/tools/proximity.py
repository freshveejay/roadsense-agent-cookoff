"""Proximity / Time-to-Collision (TTC) estimation.

Uses bounding box growth rate across tracked objects as a proxy for
approach speed and TTC. No depth model needed.
"""

from __future__ import annotations

import logging
from collections import defaultdict


from pipeline.evidence_schema import DetectedObject, ProximityAlert, Severity

logger = logging.getLogger(__name__)

# Focal length estimate for typical dashcam (pixels)
# Used for rough distance estimation: distance ~ (real_width * focal_length) / bbox_width
TYPICAL_VEHICLE_WIDTH_M = 1.8
ESTIMATED_FOCAL_LENGTH = 800  # rough estimate, calibrate per camera

# TTC thresholds
TTC_CRITICAL = 1.5  # seconds
TTC_HIGH = 3.0
TTC_MEDIUM = 5.0


def estimate_distance(bbox_width: float, object_class: str = "car") -> float:
    """Rough distance estimate from bbox width."""
    real_width = {
        "car": 1.8,
        "truck": 2.5,
        "bus": 2.5,
        "motorcycle": 0.8,
        "bicycle": 0.6,
        "person": 0.5,
    }.get(object_class, 1.5)

    if bbox_width < 1:
        return 100.0  # very far

    return (real_width * ESTIMATED_FOCAL_LENGTH) / bbox_width


def compute_ttc(
    bbox_growth_rate: float,
) -> float | None:
    """Estimate time-to-collision from bbox area growth rate.

    Uses the time-to-contact (tau) approximation:
        TTC = area / (d_area/dt) = 1 / growth_rate

    where growth_rate = (d_area/dt) / area (fractional area change per second).
    """
    if bbox_growth_rate <= 0:
        return None  # Object is receding or static

    if bbox_growth_rate < 0.01:
        return None  # Negligible approach

    ttc = 1.0 / bbox_growth_rate
    return min(ttc, 30.0)  # Cap at 30s


def classify_severity(ttc: float | None, distance: float) -> Severity:
    """Classify proximity severity."""
    if ttc is not None:
        if ttc < TTC_CRITICAL:
            return Severity.CRITICAL
        elif ttc < TTC_HIGH:
            return Severity.HIGH
        elif ttc < TTC_MEDIUM:
            return Severity.MEDIUM

    if distance < 5.0:
        return Severity.HIGH
    elif distance < 10.0:
        return Severity.MEDIUM

    return Severity.LOW


def analyze_proximity(
    detections: list[DetectedObject],
    frame_timestamps: list[float],
    sample_fps: float = 2.0,
) -> list[ProximityAlert]:
    """Analyze proximity and TTC for tracked objects.

    Groups detections by track_id and computes bbox growth rates
    to estimate approach speed and TTC.
    """
    # Group detections by track ID
    tracks: dict[int, list[DetectedObject]] = defaultdict(list)
    for det in detections:
        if det.track_id is not None:
            tracks[det.track_id].append(det)

    alerts = []
    # Deduplicate: suppress repeated alerts from the same track within a cooldown window
    last_alert_time: dict[int, float] = {}
    alert_cooldown = 3.0  # seconds

    for track_id, track_dets in tracks.items():
        if len(track_dets) < 2:
            continue

        track_dets.sort(key=lambda d: d.timestamp)

        # Compute bbox areas over time
        for i in range(1, len(track_dets)):
            prev = track_dets[i - 1]
            curr = track_dets[i]

            prev_area = (prev.bbox.x2 - prev.bbox.x1) * (prev.bbox.y2 - prev.bbox.y1)
            curr_area = (curr.bbox.x2 - curr.bbox.x1) * (curr.bbox.y2 - curr.bbox.y1)
            dt = curr.timestamp - prev.timestamp

            if dt <= 0:
                continue

            growth_rate = (curr_area - prev_area) / (prev_area * dt + 1e-6)
            curr_width = curr.bbox.x2 - curr.bbox.x1
            distance = estimate_distance(curr_width, curr.label)
            ttc = compute_ttc(growth_rate)
            severity = classify_severity(ttc, distance)

            # Only report non-low severity, with per-track cooldown
            if severity != Severity.LOW:
                last_time = last_alert_time.get(track_id)
                if last_time is not None and (curr.timestamp - last_time) < alert_cooldown:
                    continue  # Suppress duplicate alert for same track
                last_alert_time[track_id] = curr.timestamp
                alerts.append(
                    ProximityAlert(
                        timestamp=curr.timestamp,
                        frame_idx=curr.frame_idx,
                        target_label=curr.label,
                        target_track_id=track_id,
                        distance_proxy=distance,
                        ttc_seconds=ttc,
                        bbox_growth_rate=growth_rate,
                        severity=severity,
                    )
                )

    logger.info(f"Proximity analysis: {len(alerts)} alerts from {len(tracks)} tracks")
    return alerts
