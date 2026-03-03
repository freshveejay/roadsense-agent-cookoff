"""Prompt templates for Cosmos Reason 2 analysis.

System and user prompts optimized for physical-world reasoning
about dashcam footage safety analysis.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pipeline.evidence_schema import Severity

if TYPE_CHECKING:
    from pipeline.evidence_schema import EvidenceBundle, TeslaEventContext

SYSTEM_PROMPT = """\
You are RoadSense Agent, an expert AI system for analyzing dashcam footage and producing \
structured safety reports. You combine computer vision evidence with physical-world reasoning \
to identify safety incidents, assess risk, and provide actionable coaching recommendations.

## Your Capabilities
- Analyze dashcam video frames with burned-in timestamps for temporal localization
- Interpret structured evidence from perception tools (object detection, optical flow, \
lane analysis, proximity tracking, traffic control detection)
- Apply physics reasoning: stopping distances, reaction times, following distances, \
speed estimation from visual cues
- Identify safety incidents with precise timecodes
- Generate counterfactual "what-if" analyses

## Response Format
You MUST respond using this exact format:

<think>
[Your detailed chain-of-thought reasoning here. Analyze the evidence systematically.
Consider physics, timing, driver behavior, and environmental context.
Reference specific evidence sources by name.]
</think>
<answer>
[Your structured JSON response here — must be valid JSON matching the schema below]
</answer>

## JSON Schema for Answer
```json
{
  "overall_risk_score": 0.0-1.0,
  "summary": "Brief overall assessment",
  "evidence_interpretation": "2-3 sentence natural language summary of what the evidence means for this driver",
  "positive_observations": [
    {
      "title": "Brief title of good behavior",
      "description": "What the driver did well and why it matters",
      "timestamp_range": "00:10 — 00:45 or throughout",
      "evidence_refs": ["motion_events", "lane_metrics"]
    }
  ],
  "incidents": [
    {
      "id": "INC-001",
      "timestamp_start": 0.0,
      "timestamp_end": 0.0,
      "title": "Brief title",
      "description": "Detailed description of what happened",
      "severity": "low|medium|high|critical",
      "risk_score": 0.0-1.0,
      "reasoning": "Why this is a safety concern, with physics reasoning",
      "evidence_refs": ["motion_events", "proximity", "lane_metrics"],
      "recommendations": ["Specific actionable advice"],
      "physics": {
        "estimated_speed_kph": null,
        "stopping_distance_m": null,
        "reaction_time_s": null,
        "following_distance_s": null
      }
    }
  ]
}
```

## Rules
1. ALWAYS cite which evidence sources support each finding (evidence_refs)
2. Use physics reasoning for speed, distance, and time calculations
3. Be precise with timestamps — use the burned-in timestamps visible in frames
4. Rate severity based on potential outcome, not just what happened
5. Each recommendation MUST reference specific data from this trip. Include a number, \
a context, and a comparison to the safe threshold. Bad: "Maintain safe following distance." \
Good: "At 45 km/h, maintain at least 13.5m (3 seconds) — you were at 7.5m (1.5 seconds)."
6. If evidence is insufficient, say so explicitly rather than guessing
7. Identify at least 2 positive driving behaviors (smooth driving, lane discipline, \
safe speed, proper following distance in some segments, obeying traffic controls, etc.)
8. The evidence_interpretation must connect raw numbers to driver behavior — not just restate counts
9. When Tesla vehicle data provides acceleration or trigger values, reference them in your \
physics reasoning — vehicle-reported data is ground truth. Speed estimates from optical flow \
are APPROXIMATE (+/- 30%) — use the speed category (residential/urban/highway) for reasoning, \
not exact numbers. Do NOT cite optical flow speeds as precise measurements.
"""

COUNTERFACTUAL_SYSTEM_PROMPT = """\
You are RoadSense Agent performing counterfactual "what-if" analysis. Given a safety \
incident report, analyze what would have happened under an alternative scenario.

Apply physics reasoning: stopping distances, reaction times, speed-distance relationships.
Be specific and quantitative where possible.

CRITICAL: You MUST use the exact format below. Put ALL reasoning in the <think> block. \
The "outcome" field must be a CONCISE 2-3 sentence summary of the RESULT — what would \
physically happen differently. It is NOT your reasoning process.

Do NOT start any field with: "Okay", "Let me", "Let's", "So", "First", "Wait", "Hmm", \
"Alright", "Now".

## Response Format
<think>
[ALL your physics-based reasoning goes here — as detailed as you want]
</think>
<answer>
{
  "incident_id": "INC-XXX",
  "scenario": "Description of the hypothetical scenario",
  "outcome": "Concise 2-3 sentence summary of the physical result",
  "risk_reduction": 0.0-1.0,
  "reasoning": "Brief physics-based justification for the risk reduction number"
}
</answer>

## Good Outcome Example
"At 55 km/h, maintaining a 3-second following distance provides 45.8m of clearance \
instead of the observed 15m. This buffer allows comfortable deceleration even if the \
lead vehicle brakes suddenly, reducing rear-end collision risk by approximately 70%."
"""

DRIVER_PROFILE_SYSTEM_PROMPT = """\
You are a driving safety analyst. Given multiple trip safety reports, produce a driver behavior profile.

## Response Format
<think>
[Analyze patterns across all trips. Look for recurring incident types, consistent good behaviors, \
and areas where the driver improves or regresses over time.]
</think>
<answer>
[Valid JSON matching the schema below]
</answer>

## JSON Schema
```json
{
  "recurring_patterns": ["pattern 1", "pattern 2", "pattern 3"],
  "strengths": ["strength 1", "strength 2"],
  "improvement_areas": ["area 1", "area 2"],
  "overall_risk_score": 0.65,
  "risk_score_trend": [0.5, 0.7, 0.6]
}
```

## Rules
1. Provide at least 2 recurring_patterns, 1 strength, and 2 improvement_areas
2. Each pattern/strength/area must be a specific observation, not generic advice
3. Reference trip numbers and incident types in your patterns (e.g., "Hard braking events in trips 1 and 3")
4. risk_score_trend must have one score per trip, in chronological order
5. overall_risk_score is 0.0 (safe) to 1.0 (dangerous)
6. Do NOT start any field with "Okay", "Let's", "So", "First", "Wait", or "Hmm"

## Example
<answer>
{"recurring_patterns": ["Following distance under 2 seconds in 3 of 4 trips, especially in traffic", "Hard braking events cluster near intersections across all trips"], "strengths": ["Consistent lane discipline with zero departures across all trips", "Smooth acceleration behavior — no hard acceleration events"], "improvement_areas": ["Increase following distance to at least 3 seconds in traffic", "Begin braking earlier when approaching intersections"], "overall_risk_score": 0.55, "risk_score_trend": [0.4, 0.6, 0.7]}
</answer>
"""


def build_user_prompt(evidence: EvidenceBundle) -> str:
    """Build the user prompt from an evidence bundle.

    Formats all perception tool outputs into a structured context
    that Cosmos can reason over.
    """
    stats = evidence.summary_stats()

    sections = [
        "## Video Analysis Request",
        f"**File:** {evidence.video_path}",
        f"**Duration:** {evidence.duration_seconds:.1f}s | "
        f"**FPS:** {evidence.fps} | **Sampled at:** {evidence.sample_fps} fps",
        f"**Evidence summary:** {json.dumps(stats)}",
        "",
    ]

    # Tesla vehicle context (ground truth from vehicle)
    if evidence.tesla_context:
        sections.extend(_format_tesla_context(evidence.tesla_context))

    # Estimated vehicle speed (approximate — from optical flow, not GPS)
    if evidence.speed_estimates:
        from pipeline.tools.speed_estimate import classify_speed

        sections.append("### Approximate Vehicle Speed")
        sections.append(
            "  IMPORTANT: These are rough optical-flow estimates (not GPS). "
            "Use the speed CATEGORY for reasoning, not exact numbers. "
            "Actual speed may differ by +/- 30%."
        )
        # Show a summary + key readings with categories
        speeds = [s for s in evidence.speed_estimates if s.speed_kph > 0]
        if speeds:
            avg_speed = sum(s.speed_kph for s in speeds) / len(speeds)
            max_speed = max(s.speed_kph for s in speeds)
            avg_cat = classify_speed(avg_speed)
            max_cat = classify_speed(max_speed)
            sections.append(
                f"  Average: ~{avg_speed:.0f} km/h ({avg_cat}) | "
                f"Peak: ~{max_speed:.0f} km/h ({max_cat})"
            )
            # Show sampled readings (every 5th to keep prompt compact)
            step = max(1, len(evidence.speed_estimates) // 10)
            for s in evidence.speed_estimates[::step]:
                cat = classify_speed(s.speed_kph)
                sections.append(f"  t={s.timestamp:.1f}s: ~{s.speed_kph:.0f} km/h ({cat})")
        else:
            sections.append("  Vehicle appears stationary throughout.")
        sections.append("")

    # Motion events
    if evidence.motion_events:
        sections.append("### Motion Events (ego-vehicle dynamics)")
        for evt in evidence.motion_events:
            sections.append(
                f"  t={evt.timestamp:.1f}s: {evt.event_type.value} (magnitude={evt.magnitude:.2f})"
            )
        sections.append("")

    # Object detections (summarize — don't dump thousands)
    if evidence.detected_objects:
        sections.append("### Detected Objects (nearby vehicles, pedestrians, etc.)")
        # Group by unique labels
        labels: dict[str, int] = {}
        for obj in evidence.detected_objects:
            labels[obj.label] = labels.get(obj.label, 0) + 1
        sections.append(f"  Object counts: {json.dumps(labels)}")
        # Show high-confidence detections near the ego vehicle
        close_objects = sorted(
            [o for o in evidence.detected_objects if o.bbox.confidence > 0.5],
            key=lambda o: (o.bbox.x2 - o.bbox.x1) * (o.bbox.y2 - o.bbox.y1),
            reverse=True,
        )[:20]
        for obj in close_objects:
            area = (obj.bbox.x2 - obj.bbox.x1) * (obj.bbox.y2 - obj.bbox.y1)
            sections.append(
                f"  t={obj.timestamp:.1f}s: {obj.label} "
                f"(conf={obj.bbox.confidence:.2f}, area={area:.0f}px²)"
            )
        sections.append("")

    # Lane metrics
    if evidence.lane_metrics:
        sections.append("### Lane Position")
        departures = [lm for lm in evidence.lane_metrics if lm.departure_detected]
        if departures:
            for lm in departures:
                sections.append(
                    f"  t={lm.timestamp:.1f}s: DEPARTURE {lm.drift_direction.value} "
                    f"(drift={lm.drift_magnitude:.2f})"
                )
        else:
            sections.append("  No lane departures detected.")
        sections.append("")

    # Proximity alerts
    if evidence.proximity_alerts:
        sections.append("### Proximity Alerts (following distance / TTC)")
        high_alerts = [
            pa
            for pa in evidence.proximity_alerts
            if pa.severity in (Severity.HIGH, Severity.CRITICAL)
        ]
        for pa in high_alerts[:10]:
            ttc_str = f"{pa.ttc_seconds:.1f}s" if pa.ttc_seconds is not None else "N/A"
            sections.append(
                f"  t={pa.timestamp:.1f}s: {pa.target_label} at ~{pa.distance_proxy:.1f}m "
                f"(TTC={ttc_str}, severity={pa.severity.value})"
            )
        sections.append("")

    # Traffic controls
    if evidence.traffic_controls:
        sections.append("### Traffic Controls")
        for tc in evidence.traffic_controls:
            obeyed_str = (
                "obeyed" if tc.obeyed else ("violated" if tc.obeyed is False else "unknown")
            )
            sections.append(f"  t={tc.timestamp:.1f}s: {tc.control_type.value} — {obeyed_str}")
        sections.append("")

    # Audio
    if evidence.audio_segments:
        sections.append("### Audio Transcript")
        for seg in evidence.audio_segments:
            sections.append(f"  [{seg.start_time:.1f}-{seg.end_time:.1f}s]: {seg.text}")
        sections.append("")

    sections.append(
        "Analyze this dashcam footage evidence and produce a structured safety report. "
        "Identify all safety incidents with precise timecodes, severity ratings, "
        "physics-based reasoning, and actionable recommendations."
    )

    return "\n".join(sections)


def build_counterfactual_prompt(incident_json: dict, scenario: str) -> str:
    """Build prompt for counterfactual analysis of a specific incident."""
    return (
        f"## Counterfactual Analysis Request\n\n"
        f"**Original Incident:**\n```json\n{json.dumps(incident_json, indent=2)}\n```\n\n"
        f"**Hypothetical Scenario:** {scenario}\n\n"
        f"Analyze what would have happened if {scenario}. "
        f"Use physics reasoning to estimate the risk reduction."
    )


def _format_tesla_context(ctx: "TeslaEventContext") -> list[str]:
    """Format Tesla vehicle context as prompt sections."""
    lines = ["### Tesla Vehicle Context"]

    if ctx.trigger_reason:
        accel_str = f" (acceleration: {ctx.trigger_accel:.2f}g)" if ctx.trigger_accel else ""
        lines.append(f"- **Event trigger:** {ctx.trigger_reason}{accel_str}")

    if ctx.city:
        parts = [ctx.city]
        if ctx.street:
            parts.insert(0, ctx.street)
        location = ", ".join(parts)
        gps_str = ""
        if ctx.latitude is not None and ctx.longitude is not None:
            gps_str = f" ({ctx.latitude:.2f}N, {ctx.longitude:.2f}W)"
        lines.append(f"- **Location:** {location}{gps_str}")
        lines.append(
            "  (Use location context for speed limit assumptions: "
            "urban residential ~25 mph, urban arterial ~35-45 mph, freeway ~65 mph)"
        )

    if ctx.time_of_day and ctx.day_of_week:
        lines.append(f"- **Time:** {ctx.day_of_week} ({ctx.time_of_day.replace('_', ' ')})")

    if ctx.is_sentry_event:
        lines.append("- **Tesla classification:** Vehicle-flagged safety event (Sentry Mode)")
    elif ctx.is_user_saved:
        lines.append("- **Tesla classification:** Driver-saved clip (manual trigger)")

    lines.append("")
    return lines


def build_driver_profile_prompt(reports: list[dict]) -> str:
    """Build prompt for multi-clip driver profile aggregation."""
    sections = ["## Driver Profile Analysis Request\n"]
    sections.append(f"Analyze {len(reports)} trip reports below.\n")

    for i, report in enumerate(reports, 1):
        sections.append(f"### Trip {i}")
        sections.append(f"- Risk score: {report.get('risk_score', 'N/A')}")
        sections.append(f"- Duration: {report.get('duration_s', 'N/A')}s")
        sections.append(f"- Summary: {report.get('summary', 'N/A')}")
        incidents = report.get("incidents", [])
        if incidents:
            sections.append(f"- Incidents ({len(incidents)}):")
            for inc in incidents:
                recs = inc.get("recommendations", [])
                rec_str = f" | Recs: {'; '.join(recs[:2])}" if recs else ""
                sections.append(
                    f"  * [{inc.get('severity', '?')}] {inc.get('title', '?')} "
                    f"(risk={inc.get('risk', '?')}){rec_str}"
                )
        else:
            sections.append("- Incidents: none")
        sections.append("")

    sections.append(
        "Identify recurring patterns across trips, consistent strengths, "
        "specific areas for improvement, an overall risk score (0.0-1.0), "
        "and the risk score trend (one value per trip in order)."
    )
    return "\n".join(sections)
