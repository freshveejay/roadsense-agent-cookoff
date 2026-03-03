"""Canonical data contract for the RoadSense evidence pipeline.

Every perception tool writes to these schemas. The EvidenceBundle is the
single artifact passed to Cosmos Reason 2 for analysis.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class MotionType(str, Enum):
    HARD_BRAKE = "hard_brake"
    HARD_ACCEL = "hard_accel"
    SWERVE = "swerve"
    JERK = "jerk"
    STEADY = "steady"


class LaneDriftDirection(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class TrafficControlType(str, Enum):
    STOP_SIGN = "stop_sign"
    RED_LIGHT = "red_light"
    YELLOW_LIGHT = "yellow_light"
    GREEN_LIGHT = "green_light"
    SPEED_LIMIT = "speed_limit"
    YIELD = "yield"


# ---------------------------------------------------------------------------
# Perception tool outputs
# ---------------------------------------------------------------------------


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0


class DetectedObject(BaseModel):
    """Single object detection from YOLO."""

    timestamp: float = Field(..., description="Seconds from video start")
    frame_idx: int
    label: str = Field(..., description="YOLO class name (car, person, truck, ...)")
    bbox: BBox
    track_id: Optional[int] = Field(None, description="Tracking ID across frames")


class MotionEvent(BaseModel):
    """Ego-motion event derived from optical flow."""

    timestamp: float
    frame_idx: int
    event_type: MotionType
    magnitude: float = Field(..., description="Normalized intensity 0-1")
    flow_magnitude_mean: float = Field(0.0, description="Mean optical flow magnitude")
    flow_angle_mean: float = Field(0.0, description="Mean optical flow angle (degrees)")


class LaneMetrics(BaseModel):
    """Lane position metrics from Hough line analysis."""

    timestamp: float
    frame_idx: int
    drift_direction: LaneDriftDirection
    drift_magnitude: float = Field(..., description="Normalized drift 0-1 (0=center, 1=departed)")
    left_line_detected: bool = False
    right_line_detected: bool = False
    departure_detected: bool = False


class ProximityAlert(BaseModel):
    """Time-to-collision proxy from bbox growth rate."""

    timestamp: float
    frame_idx: int
    target_label: str
    target_track_id: Optional[int] = None
    distance_proxy: float = Field(..., description="Estimated distance in meters (rough)")
    ttc_seconds: Optional[float] = Field(None, description="Time-to-collision estimate")
    bbox_growth_rate: float = Field(0.0, description="Bbox area change rate per second")
    severity: Severity = Severity.LOW


class TrafficControl(BaseModel):
    """Detected traffic control device."""

    timestamp: float
    frame_idx: int
    control_type: TrafficControlType
    bbox: BBox
    obeyed: Optional[bool] = Field(None, description="Whether driver appeared to obey")


class AudioSegment(BaseModel):
    """Transcribed audio segment from Parakeet ASR."""

    start_time: float
    end_time: float
    text: str
    confidence: float = 0.0


class SpeedEstimate(BaseModel):
    """Estimated vehicle speed from optical flow calibration."""

    timestamp: float
    speed_kph: float = Field(..., description="Estimated speed in km/h")
    confidence: float = Field(0.5, description="Confidence 0-1 in the estimate")
    source: str = Field("optical_flow", description="Data source for the estimate")


class TeslaEventContext(BaseModel):
    """Vehicle-native context parsed from Tesla event.json.

    Provides ground-truth metadata that vision analysis cannot infer:
    trigger reason, acceleration, GPS, and temporal context.
    """

    event_timestamp: Optional[str] = Field(None, description="ISO timestamp of the event")
    trigger_reason: str = Field("", description="Human-readable trigger description")
    trigger_reason_raw: str = Field("", description="Raw trigger string from event.json")
    trigger_accel: Optional[float] = Field(None, description="Trigger acceleration in g")
    city: Optional[str] = None
    street: Optional[str] = Field(None, description="Street name from newer firmware events")
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    time_of_day: Optional[str] = Field(
        None,
        description="morning_rush/midday/afternoon/evening_rush/evening/night",
    )
    day_of_week: Optional[str] = Field(None, description="Monday, Tuesday, etc.")
    cameras_available: list[str] = Field(default_factory=list)
    is_sentry_event: bool = False
    is_user_saved: bool = False


# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------


class Keyframe(BaseModel):
    """Event-driven selected keyframe with burned timestamp."""

    timestamp: float
    frame_idx: int
    path: str = Field(..., description="Path to saved keyframe image")
    reason: str = Field(..., description="Why this frame was selected")
    risk_score: float = Field(0.0, description="Risk score 0-1 at this moment")


# ---------------------------------------------------------------------------
# Evidence Bundle — the complete input to Cosmos
# ---------------------------------------------------------------------------


class EvidenceBundle(BaseModel):
    """Complete evidence package assembled from all perception tools.

    This is the canonical artifact passed to Cosmos Reason 2 for analysis.
    """

    video_path: str
    duration_seconds: float
    fps: float
    frame_count: int
    sample_fps: float = 2.0

    # Perception outputs
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    motion_events: list[MotionEvent] = Field(default_factory=list)
    lane_metrics: list[LaneMetrics] = Field(default_factory=list)
    proximity_alerts: list[ProximityAlert] = Field(default_factory=list)
    traffic_controls: list[TrafficControl] = Field(default_factory=list)
    audio_segments: list[AudioSegment] = Field(default_factory=list)
    keyframes: list[Keyframe] = Field(default_factory=list)

    # Vehicle-native context
    tesla_context: Optional[TeslaEventContext] = None
    speed_estimates: list[SpeedEstimate] = Field(default_factory=list)

    def summary_stats(self) -> dict:
        """Quick stats for logging / prompt construction."""
        return {
            "total_objects": len(self.detected_objects),
            "motion_events": len(self.motion_events),
            "lane_departures": sum(1 for lm in self.lane_metrics if lm.departure_detected),
            "proximity_alerts": sum(
                1
                for pa in self.proximity_alerts
                if pa.severity in (Severity.HIGH, Severity.CRITICAL)
            ),
            "traffic_controls": len(self.traffic_controls),
            "audio_segments": len(self.audio_segments),
            "keyframes": len(self.keyframes),
        }


# ---------------------------------------------------------------------------
# Report schema — output from Cosmos
# ---------------------------------------------------------------------------


class Incident(BaseModel):
    """Single safety incident identified by Cosmos Reason 2."""

    id: str = Field(..., description="Unique incident ID, e.g. INC-001")
    timestamp_start: float
    timestamp_end: float
    title: str
    description: str
    severity: Severity
    risk_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., description="Cosmos chain-of-thought reasoning")
    evidence_refs: list[str] = Field(
        default_factory=list,
        description="References to evidence types used: [motion_events, proximity, lane_metrics, ...]",
    )
    recommendations: list[str] = Field(default_factory=list)
    physics: Optional[dict] = Field(
        None,
        description="Physical calculations (stopping distance, reaction time, etc.)",
    )


class CounterfactualAnalysis(BaseModel):
    """What-if analysis for an incident."""

    incident_id: str
    scenario: str = Field(..., description="The hypothetical scenario")
    outcome: str = Field(..., description="What would have happened")
    risk_reduction: float = Field(..., description="Risk reduction factor 0-1")
    reasoning: str


class DriverProfile(BaseModel):
    """Aggregated driver behavior profile across multiple clips."""

    total_clips: int
    total_duration_seconds: float
    recurring_patterns: list[str] = Field(default_factory=list)
    risk_score_trend: list[float] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    overall_risk_score: float = Field(..., ge=0.0, le=1.0)


class PositiveObservation(BaseModel):
    """Positive driving behavior identified by Cosmos Reason 2."""

    title: str
    description: str
    timestamp_range: Optional[str] = Field(None, description="e.g. '00:10 — 00:45' or 'throughout'")
    evidence_refs: list[str] = Field(default_factory=list)


class SafetyReport(BaseModel):
    """Complete safety report — the final pipeline output."""

    video_path: str
    duration_seconds: float
    analysis_timestamp: str
    overall_risk_score: float = Field(..., ge=0.0, le=1.0)
    summary: str
    evidence_interpretation: str = Field(
        default="",
        description="2-3 sentence natural language summary of what the evidence means",
    )
    positive_observations: list[PositiveObservation] = Field(default_factory=list)
    incidents: list[Incident] = Field(default_factory=list)
    counterfactuals: list[CounterfactualAnalysis] = Field(default_factory=list)
    driver_profile: Optional[DriverProfile] = None
    tesla_context: Optional[TeslaEventContext] = None
    evidence_summary: dict = Field(default_factory=dict)
    model_used: str = "nvidia/cosmos-reason2-8b"
    processing_time_seconds: Optional[float] = None
