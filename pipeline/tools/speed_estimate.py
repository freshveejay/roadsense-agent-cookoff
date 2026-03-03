"""Speed estimation from optical flow magnitudes.

Converts flow_magnitude_mean values from motion events into approximate
vehicle speed (km/h). Calibrated for Tesla Model Y front camera:
- Resolution: 1280x960
- FOV: ~120 degrees horizontal
- Mount height: ~1.2m
- Sample rate: 2fps

Empirical calibration (Tesla MY @ 2fps):
  flow_mag ~3.0  ≈ 30 km/h  (residential)
  flow_mag ~6.0  ≈ 60 km/h  (arterial)

The relationship is approximately linear in the 20-80 km/h urban range.
Above ~8.0 flow_mag, readings become unreliable due to camera shake,
lighting changes, and perspective distortion near the frame edges.
Below ~2.0 flow_mag the vehicle is near-stationary (traffic lights, parking).

IMPORTANT: These are rough approximations, NOT ground-truth speed.
Commercial systems (Nexar, Lytx) use GPS/accelerometers for speed.
We use optical flow as a supplementary signal for Cosmos reasoning.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pipeline.evidence_schema import SpeedEstimate

if TYPE_CHECKING:
    from pipeline.evidence_schema import MotionEvent

logger = logging.getLogger(__name__)

# Calibration: speed = flow_mag * FLOW_TO_SPEED_FACTOR
# Derived from: 3.0 flow -> 30 km/h, 6.0 -> 60 km/h
FLOW_TO_SPEED_FACTOR = 10.0

# Below this flow magnitude, vehicle is effectively stationary
STATIONARY_THRESHOLD = 1.5

# Maximum reasonable speed (km/h) for urban driving — all our footage is
# Burbank/LA surface streets. This prevents camera shake and lighting
# artifacts from producing absurd speed estimates.
MAX_SPEED_KPH = 100.0

# Confidence factors
HIGH_CONFIDENCE_RANGE = (2.5, 8.0)  # Flow range where calibration is most reliable

# Speed category thresholds (km/h)
SPEED_CATEGORIES = [
    (0, "stationary"),
    (15, "low speed"),
    (40, "residential"),
    (65, "urban arterial"),
    (90, "highway"),
]


def classify_speed(speed_kph: float) -> str:
    """Classify a speed into a human-readable category."""
    category = "highway"
    for threshold, label in SPEED_CATEGORIES:
        if speed_kph <= threshold:
            return label
        category = label
    return category


def estimate_speed_from_flow(flow_magnitude_mean: float) -> tuple[float, float, str]:
    """Convert a single flow magnitude to speed estimate.

    Args:
        flow_magnitude_mean: Mean optical flow magnitude from motion analysis.

    Returns:
        (speed_kph, confidence, category) where confidence is 0.0-1.0.
    """
    if flow_magnitude_mean < STATIONARY_THRESHOLD:
        return 0.0, 0.8, "stationary"

    speed_kph = flow_magnitude_mean * FLOW_TO_SPEED_FACTOR
    speed_kph = min(speed_kph, MAX_SPEED_KPH)

    # Confidence based on calibration range
    if HIGH_CONFIDENCE_RANGE[0] <= flow_magnitude_mean <= HIGH_CONFIDENCE_RANGE[1]:
        confidence = 0.6
    elif flow_magnitude_mean < HIGH_CONFIDENCE_RANGE[0]:
        confidence = 0.4  # Low speed, harder to calibrate
    else:
        confidence = 0.3  # Above reliable range, capped

    category = classify_speed(speed_kph)
    return round(speed_kph, 1), confidence, category


def estimate_speeds(
    motion_events: list["MotionEvent"],
    all_flow_magnitudes: list[tuple[float, float]] | None = None,
) -> list[SpeedEstimate]:
    """Estimate vehicle speeds from motion event flow magnitudes.

    Uses flow_magnitude_mean from motion events plus any additional
    flow readings from steady-state frames.

    Args:
        motion_events: List of MotionEvents with flow_magnitude_mean.
        all_flow_magnitudes: Optional list of (timestamp, flow_mag) for ALL
            sampled frames (including steady-state). If provided, gives
            a more complete speed profile.

    Returns:
        List of SpeedEstimate sorted by timestamp.
    """
    estimates = []

    if all_flow_magnitudes:
        # Use all flow readings for a complete profile
        for timestamp, flow_mag in all_flow_magnitudes:
            speed_kph, confidence, _category = estimate_speed_from_flow(flow_mag)
            estimates.append(
                SpeedEstimate(
                    timestamp=timestamp,
                    speed_kph=speed_kph,
                    confidence=confidence,
                    source="optical_flow",
                )
            )
    else:
        # Fall back to motion events only (sparse)
        for evt in motion_events:
            if evt.flow_magnitude_mean > 0:
                speed_kph, confidence, _category = estimate_speed_from_flow(evt.flow_magnitude_mean)
                estimates.append(
                    SpeedEstimate(
                        timestamp=evt.timestamp,
                        speed_kph=speed_kph,
                        confidence=confidence,
                        source="optical_flow",
                    )
                )

    estimates.sort(key=lambda e: e.timestamp)

    if estimates:
        speeds = [e.speed_kph for e in estimates if e.speed_kph > 0]
        if speeds:
            avg = sum(speeds) / len(speeds)
            logger.info(
                f"Speed estimation: {len(estimates)} readings, "
                f"avg={avg:.0f} km/h, max={max(speeds):.0f} km/h"
            )

    return estimates
