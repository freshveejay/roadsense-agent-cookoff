"""Event-driven keyframe selection + timestamp burning.

Selects the most informative frames for Cosmos analysis based on
detected events (incidents, proximity alerts, lane departures, etc.).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from pipeline.evidence_schema import (
    EvidenceBundle,
    Keyframe,
    LaneMetrics,
    MotionEvent,
    MotionType,
    ProximityAlert,
    Severity,
    TrafficControl,
)
from pipeline.ingest import burn_timestamp, save_keyframe

logger = logging.getLogger(__name__)

# Maximum keyframes to select
MAX_KEYFRAMES = 16

# Minimum seconds between consecutive keyframes
MIN_INTERVAL = 1.0


def _score_frame(
    timestamp: float,
    motion_events: list[MotionEvent],
    proximity_alerts: list[ProximityAlert],
    lane_metrics: list[LaneMetrics],
    traffic_controls: list[TrafficControl],
) -> tuple[float, str]:
    """Score a frame's importance for keyframe selection.

    Returns (score, reason) tuple.
    """
    score = 0.0
    reasons = []

    # Check motion events at this timestamp (within 0.5s window)
    for me in motion_events:
        if abs(me.timestamp - timestamp) < 0.5:
            if me.event_type in (MotionType.HARD_BRAKE, MotionType.JERK):
                score += 0.8
                reasons.append(f"{me.event_type.value} (mag={me.magnitude:.2f})")
            elif me.event_type == MotionType.SWERVE:
                score += 0.7
                reasons.append(f"swerve (mag={me.magnitude:.2f})")
            elif me.event_type == MotionType.HARD_ACCEL:
                score += 0.4
                reasons.append(f"hard_accel (mag={me.magnitude:.2f})")

    # Check proximity alerts
    for pa in proximity_alerts:
        if abs(pa.timestamp - timestamp) < 0.5:
            if pa.severity == Severity.CRITICAL:
                score += 1.0
                reasons.append(f"critical proximity: {pa.target_label}")
            elif pa.severity == Severity.HIGH:
                score += 0.7
                reasons.append(f"high proximity: {pa.target_label}")

    # Check lane departures
    for lm in lane_metrics:
        if abs(lm.timestamp - timestamp) < 0.5 and lm.departure_detected:
            score += 0.6
            reasons.append(f"lane departure {lm.drift_direction.value}")

    # Check traffic controls
    for tc in traffic_controls:
        if abs(tc.timestamp - timestamp) < 0.5:
            score += 0.5
            reasons.append(f"{tc.control_type.value}")

    reason = "; ".join(reasons) if reasons else "periodic sample"
    return score, reason


def select_keyframes(
    frames: list[np.ndarray],
    timestamps: list[float],
    frame_indices: list[int],
    evidence: EvidenceBundle,
    output_dir: str | Path,
    max_keyframes: int = MAX_KEYFRAMES,
) -> list[Keyframe]:
    """Select and save the most informative keyframes.

    Combines event-driven selection (high-scoring frames) with
    periodic sampling to ensure coverage.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Score all frames
    scored = []
    for frame, ts, idx in zip(frames, timestamps, frame_indices):
        score, reason = _score_frame(
            ts,
            evidence.motion_events,
            evidence.proximity_alerts,
            evidence.lane_metrics,
            evidence.traffic_controls,
        )
        scored.append((score, ts, idx, frame, reason))

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Select keyframes with minimum interval constraint
    selected: list[Keyframe] = []
    selected_times: list[float] = []

    for score, ts, idx, frame, reason in scored:
        if len(selected) >= max_keyframes:
            break

        # Check minimum interval
        if any(abs(ts - st) < MIN_INTERVAL for st in selected_times):
            continue

        # Burn timestamp and save the keyframe (timestamps only for Cosmos, not analysis)
        kf_path = str(output_dir / f"keyframe_{idx:06d}.jpg")
        stamped_frame = burn_timestamp(frame, ts)
        save_keyframe(stamped_frame, kf_path)

        selected.append(
            Keyframe(
                timestamp=ts,
                frame_idx=idx,
                path=kf_path,
                reason=reason if reason else "periodic sample",
                risk_score=min(score, 1.0),
            )
        )
        selected_times.append(ts)

    # If we have fewer than desired, add periodic samples
    if len(selected) < max_keyframes // 2:
        interval = max(1, len(frames) // (max_keyframes // 2))
        for i in range(0, len(frames), interval):
            if len(selected) >= max_keyframes:
                break
            ts = timestamps[i]
            if any(abs(ts - st) < MIN_INTERVAL for st in selected_times):
                continue

            kf_path = str(output_dir / f"keyframe_{frame_indices[i]:06d}.jpg")
            stamped_frame = burn_timestamp(frames[i], ts)
            save_keyframe(stamped_frame, kf_path)

            selected.append(
                Keyframe(
                    timestamp=ts,
                    frame_idx=frame_indices[i],
                    path=kf_path,
                    reason="periodic sample",
                    risk_score=0.0,
                )
            )
            selected_times.append(ts)

    # Sort by timestamp
    selected.sort(key=lambda kf: kf.timestamp)
    logger.info(f"Selected {len(selected)} keyframes")
    return selected
