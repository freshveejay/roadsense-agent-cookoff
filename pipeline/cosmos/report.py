"""Report generation — JSON + Markdown rendering from Cosmos output."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from pipeline.cosmos.text_utils import clean_reasoning_leakage, strip_think_tags
from pipeline.evidence_schema import (
    Incident,
    PositiveObservation,
    SafetyReport,
    Severity,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from pipeline.cosmos.cosmos_client import CosmosResponse
    from pipeline.evidence_schema import EvidenceBundle


def build_report(
    cosmos_response: "CosmosResponse",
    evidence: "EvidenceBundle",
    processing_time: float | None = None,
) -> SafetyReport:
    """Build a SafetyReport from Cosmos response + evidence bundle."""
    data = cosmos_response.answer_json or {}

    incidents = []
    for inc_data in data.get("incidents", []):
        try:
            incidents.append(Incident(**inc_data))
        except Exception as e:
            logger.warning(f"Skipping malformed incident: {e}")

    # Parse positive observations
    positives = []
    for pos_data in data.get("positive_observations", []):
        try:
            positives.append(PositiveObservation(**pos_data))
        except Exception as e:
            logger.warning(f"Skipping malformed positive observation: {e}")

    # Clamp risk score to [0, 1]
    raw_risk = data.get("overall_risk_score", 0.5)
    risk_score = max(0.0, min(1.0, float(raw_risk))) if isinstance(raw_risk, (int, float)) else 0.5

    # Evidence interpretation — use Cosmos output or generate programmatically
    evidence_interpretation = data.get("evidence_interpretation", "")
    if not evidence_interpretation:
        evidence_interpretation = _generate_evidence_interpretation(
            evidence.summary_stats(), evidence.duration_seconds, incidents
        )

    return SafetyReport(
        video_path=evidence.video_path,
        duration_seconds=evidence.duration_seconds,
        analysis_timestamp=datetime.now(timezone.utc).isoformat(),
        overall_risk_score=risk_score,
        summary=data.get("summary", "Analysis complete."),
        evidence_interpretation=evidence_interpretation,
        positive_observations=positives,
        incidents=incidents,
        tesla_context=evidence.tesla_context,
        evidence_summary=evidence.summary_stats(),
        processing_time_seconds=processing_time or cosmos_response.elapsed_seconds,
    )


def _generate_evidence_interpretation(
    stats: dict, duration: float, incidents: list[Incident]
) -> str:
    """Generate a human-readable evidence interpretation from stats."""
    parts = []
    mins = duration / 60

    # Duration + incident density
    inc_count = len(incidents)
    if inc_count == 0:
        parts.append(f"Over {mins:.1f} minutes of driving, no safety incidents were identified.")
    else:
        highest = max(incidents, key=lambda i: i.risk_score)
        parts.append(
            f"Over {mins:.1f} minutes of driving, {inc_count} safety "
            f"{'incident was' if inc_count == 1 else 'incidents were'} identified, "
            f"with the most significant being a {highest.severity.value}-severity "
            f"{highest.title.lower()}."
        )

    # Dominant evidence type
    evidence_counts = {
        "proximity alerts": stats.get("proximity_alerts", 0),
        "motion events": stats.get("motion_events", 0),
        "lane departures": stats.get("lane_departures", 0),
        "traffic controls": stats.get("traffic_controls", 0),
    }
    dominant = max(evidence_counts, key=evidence_counts.get)  # type: ignore[arg-type]
    dominant_count = evidence_counts[dominant]

    if dominant_count > 0:
        parts.append(
            f"The primary evidence source was {dominant} ({dominant_count} detected), "
            f"alongside {stats.get('total_objects', 0)} tracked objects in the scene."
        )

    return " ".join(parts)


def render_markdown(report: SafetyReport) -> str:
    """Render a SafetyReport as readable Markdown."""
    video_name = Path(report.video_path).name
    lines = [
        "# RoadSense Safety Report",
        "",
        f"**Video:** `{video_name}`  ",
        f"**Duration:** {report.duration_seconds:.1f}s  ",
        f"**Analyzed:** {report.analysis_timestamp}  ",
        f"**Model:** {report.model_used}  ",
    ]

    if report.processing_time_seconds:
        lines.append(f"**Processing time:** {report.processing_time_seconds:.1f}s  ")

    # Tesla vehicle context
    if report.tesla_context:
        ctx = report.tesla_context
        lines.append("")
        if ctx.trigger_reason:
            accel_str = f" ({ctx.trigger_accel:.2f}g)" if ctx.trigger_accel else ""
            lines.append(f"**Event:** {ctx.trigger_reason}{accel_str}  ")
        if ctx.city:
            loc_parts = [ctx.city]
            if ctx.street:
                loc_parts.insert(0, ctx.street)
            location = ", ".join(loc_parts)
            gps_str = ""
            if ctx.latitude is not None and ctx.longitude is not None:
                gps_str = f" ({ctx.latitude:.2f}N, {ctx.longitude:.2f}W)"
            lines.append(f"**Location:** {location}{gps_str}  ")
        if ctx.time_of_day and ctx.day_of_week:
            lines.append(f"**Time:** {ctx.day_of_week} ({ctx.time_of_day.replace('_', ' ')})  ")

    # Risk score with visual indicator
    risk_pct = int(report.overall_risk_score * 100)
    risk_bar = _risk_bar(report.overall_risk_score)
    lines.extend(
        [
            "",
            f"## Overall Risk: {risk_pct}% {risk_bar}",
            "",
            f"> {report.summary}",
            "",
        ]
    )

    # Evidence interpretation
    if report.evidence_interpretation:
        lines.extend(
            [
                f"> **Evidence Summary:** {report.evidence_interpretation}",
                "",
            ]
        )

    # Positive observations
    if report.positive_observations:
        lines.append("## Good Driving")
        lines.append("")
        for pos in report.positive_observations:
            time_str = f" ({pos.timestamp_range})" if pos.timestamp_range else ""
            lines.extend(
                [
                    f"### [GOOD] {pos.title}{time_str}",
                    "",
                    pos.description,
                    "",
                ]
            )

    # Incidents
    if report.incidents:
        lines.append(f"## Incidents ({len(report.incidents)})")
        lines.append("")

        for inc in sorted(report.incidents, key=lambda i: i.timestamp_start):
            severity_emoji = _severity_indicator(inc.severity)
            clean_desc = strip_think_tags(inc.description)
            lines.extend(
                [
                    f"### {severity_emoji} {inc.id}: {inc.title}",
                    f"**Time:** {_format_time(inc.timestamp_start)} — {_format_time(inc.timestamp_end)}  ",
                    f"**Severity:** {inc.severity.value} | **Risk:** {int(inc.risk_score * 100)}%  ",
                    f"**Evidence:** {', '.join(_normalize_evidence_refs(inc.evidence_refs))}  ",
                    "",
                    clean_desc,
                    "",
                ]
            )

            if inc.reasoning:
                clean_reasoning = strip_think_tags(inc.reasoning)
                lines.extend(
                    [
                        "<details><summary>Reasoning chain</summary>",
                        "",
                        clean_reasoning,
                        "",
                        "</details>",
                        "",
                    ]
                )

            if inc.physics:
                lines.append("**Physics:**")
                for k, v in inc.physics.items():
                    if v is not None:
                        lines.append(f"  - {k}: {v}")
                lines.append("")

            if inc.recommendations:
                lines.append("**Recommendations:**")
                for rec in inc.recommendations:
                    lines.append(f"  - {rec}")
                lines.append("")

    # Counterfactuals
    if report.counterfactuals:
        lines.extend(["## What-If Analysis", ""])
        for cf in report.counterfactuals:
            reduction_pct = int(cf.risk_reduction * 100)
            clean_scenario = strip_think_tags(cf.scenario)
            clean_outcome = strip_think_tags(cf.outcome)
            lines.extend(
                [
                    f"### {cf.incident_id}: {clean_scenario}",
                    f"**Risk reduction:** {reduction_pct}%  ",
                    "",
                    clean_outcome,
                    "",
                ]
            )

    # Evidence summary
    lines.extend(
        [
            "## Evidence Summary",
            "",
            "| Source | Count |",
            "|--------|-------|",
        ]
    )
    for key, val in report.evidence_summary.items():
        lines.append(f"| {key} | {val} |")

    lines.extend(["", "---", "*Generated by RoadSense Agent*"])
    return "\n".join(lines)


# Normalize evidence_ref names from Cosmos output to match evidence_summary keys
_EVIDENCE_REF_ALIASES = {
    "proximity": "proximity_alerts",
    "proximity_alert": "proximity_alerts",
    "lane_metrics": "lane_departures",
    "lane_metric": "lane_departures",
    "lane_departure": "lane_departures",
    "motion_event": "motion_events",
    "motion": "motion_events",
    "traffic_control": "traffic_controls",
    "detected_object": "detected_objects",
    "objects": "detected_objects",
    "audio": "audio_segments",
    "keyframe": "keyframes",
}


def _normalize_evidence_refs(refs: list[str]) -> list[str]:
    """Normalize evidence ref names to match evidence_summary keys."""
    return [_EVIDENCE_REF_ALIASES.get(r, r) for r in refs]


def _clean_report_data(data: dict) -> dict:
    """Strip <think>/<answer> tags, normalize refs, and sanitize paths."""
    # Strip think tags from text fields
    if "counterfactuals" in data:
        for cf in data["counterfactuals"]:
            for field in ("scenario",):
                if field in cf and isinstance(cf[field], str):
                    cf[field] = strip_think_tags(cf[field])
            # Clean reasoning leakage from outcome and reasoning fields
            for field in ("outcome", "reasoning"):
                if field in cf and isinstance(cf[field], str):
                    cf[field] = clean_reasoning_leakage(cf[field])
    if "incidents" in data:
        for inc in data["incidents"]:
            if "description" in inc and isinstance(inc["description"], str):
                inc["description"] = strip_think_tags(inc["description"])
            # Clean reasoning leakage from reasoning field
            if "reasoning" in inc and isinstance(inc["reasoning"], str):
                inc["reasoning"] = clean_reasoning_leakage(inc["reasoning"])
            # Normalize evidence_refs
            if "evidence_refs" in inc and isinstance(inc["evidence_refs"], list):
                inc["evidence_refs"] = _normalize_evidence_refs(inc["evidence_refs"])
    if "summary" in data and isinstance(data["summary"], str):
        data["summary"] = strip_think_tags(data["summary"])
    if "evidence_interpretation" in data and isinstance(data["evidence_interpretation"], str):
        data["evidence_interpretation"] = strip_think_tags(data["evidence_interpretation"])
    if "positive_observations" in data:
        for pos in data["positive_observations"]:
            for field in ("title", "description"):
                if field in pos and isinstance(pos[field], str):
                    pos[field] = strip_think_tags(pos[field])

    # Store only the filename, not the full absolute path (privacy + portability)
    if "video_path" in data and isinstance(data["video_path"], str):
        data["video_path"] = Path(data["video_path"]).name

    return data


def save_report(report: SafetyReport, output_dir: str | Path) -> tuple[str, str]:
    """Save report as both JSON and Markdown."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = str(output_dir / "report.json")
    md_path = str(output_dir / "report.md")

    report_data = _clean_report_data(report.model_dump())
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    with open(md_path, "w") as f:
        f.write(render_markdown(report))

    return json_path, md_path


def _risk_bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    return f"[{'=' * filled}{' ' * (width - filled)}]"


def _severity_indicator(severity: Severity) -> str:
    return {
        Severity.LOW: "[LOW]",
        Severity.MEDIUM: "[MED]",
        Severity.HIGH: "[HIGH]",
        Severity.CRITICAL: "[CRIT]",
    }.get(severity, "[???]")


def _format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:05.2f}"
