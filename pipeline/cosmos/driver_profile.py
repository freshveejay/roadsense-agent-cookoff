"""Multi-clip driver profile aggregation.

Processes 2-3 clips and generates recurring pattern analysis.
"""

from __future__ import annotations

import logging
from collections import Counter

from pipeline.cosmos.cosmos_client import CosmosClient
from pipeline.cosmos.prompt import (
    DRIVER_PROFILE_SYSTEM_PROMPT,
    build_driver_profile_prompt,
)
from pipeline.evidence_schema import DriverProfile, SafetyReport

logger = logging.getLogger(__name__)


def _synthesize_fallback_profile(reports: list[SafetyReport]) -> dict:
    """Extract patterns from incident data when Cosmos returns empty fields."""
    # Count incident keywords across all reports
    keyword_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    all_recs: list[str] = []

    for report in reports:
        for inc in report.incidents:
            title_lower = inc.title.lower()
            for keyword in (
                "braking",
                "brake",
                "following",
                "tailgating",
                "proximity",
                "lane",
                "swerve",
                "speed",
                "acceleration",
                "red light",
                "pedestrian",
                "cyclist",
                "intersection",
            ):
                if keyword in title_lower or keyword in inc.description.lower():
                    keyword_counts[keyword] += 1
            severity_counts[inc.severity.value] += 1
            all_recs.extend(inc.recommendations[:2])

    # Build recurring patterns from top keywords
    patterns = []
    for keyword, count in keyword_counts.most_common(4):
        if count >= 2:
            patterns.append(f"Recurring {keyword} events across {count} incidents")
        elif count == 1:
            patterns.append(f"{keyword.title()} event detected in trip data")
    if not patterns:
        patterns = ["Multiple safety events detected across trips"]

    # Strengths: identify what's absent
    strengths = []
    if not keyword_counts.get("lane") and not keyword_counts.get("swerve"):
        strengths.append("Consistent lane discipline — no lane departure events")
    if not keyword_counts.get("speed"):
        strengths.append("No speeding events detected across analyzed trips")
    if not keyword_counts.get("acceleration"):
        strengths.append("Smooth acceleration behavior throughout trips")
    if not strengths:
        strengths.append("Complied with detected traffic controls")

    # Improvement areas from top recommendations
    improvements = list(dict.fromkeys(all_recs))[:3]  # Deduplicated, top 3
    if not improvements:
        if keyword_counts.get("proximity") or keyword_counts.get("following"):
            improvements.append("Maintain at least 3-second following distance")
        if keyword_counts.get("braking") or keyword_counts.get("brake"):
            improvements.append("Anticipate stops earlier to reduce hard braking")
        if not improvements:
            improvements.append("Continue monitoring for emerging safety patterns")

    return {
        "recurring_patterns": patterns[:4],
        "strengths": strengths[:3],
        "improvement_areas": improvements[:3],
    }


def aggregate_driver_profile(
    client: CosmosClient,
    reports: list[SafetyReport],
) -> DriverProfile:
    """Generate a driver profile from multiple trip reports."""
    report_dicts = []
    for report in reports:
        report_dicts.append(
            {
                "duration_s": round(report.duration_seconds),
                "risk_score": report.overall_risk_score,
                "summary": report.summary[:300],
                "incidents": [
                    {
                        "title": inc.title,
                        "severity": inc.severity.value,
                        "risk": inc.risk_score,
                        "recommendations": inc.recommendations[:2],
                    }
                    for inc in report.incidents
                ],
            }
        )

    prompt = build_driver_profile_prompt(report_dicts)
    logger.info(f"Generating driver profile from {len(reports)} trips")

    response = client.analyze(
        system_prompt=DRIVER_PROFILE_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.3,
        max_tokens=4096,
    )

    data = response.answer_json or {}

    # Check if critical fields are empty — retry once if so
    list_fields = ("recurring_patterns", "strengths", "improvement_areas")
    all_empty = all(not data.get(f) for f in list_fields)

    if all_empty and data:
        logger.warning("Driver profile: all list fields empty — retrying with reinforced prompt")
        retry_prompt = (
            prompt + "\n\nIMPORTANT: You MUST provide at least 2 recurring_patterns, "
            "1 strength, and 2 improvement_areas. Do NOT leave any array empty."
        )
        response = client.analyze(
            system_prompt=DRIVER_PROFILE_SYSTEM_PROMPT,
            user_prompt=retry_prompt,
            temperature=0.4,
            max_tokens=4096,
        )
        data = response.answer_json or {}

    # If still empty, synthesize from incident data
    all_empty = all(not data.get(f) for f in list_fields)
    if all_empty:
        logger.warning("Driver profile: using fallback synthesis from incident data")
        fallback = _synthesize_fallback_profile(reports)
        for field in list_fields:
            if not data.get(field):
                data[field] = fallback.get(field, [])

    if not data:
        logger.warning("Driver profile: Cosmos did not return valid JSON, using defaults")
    else:
        logger.info(f"Driver profile: parsed {len(data)} fields from Cosmos response")

    return DriverProfile(
        total_clips=len(reports),
        total_duration_seconds=sum(r.duration_seconds for r in reports),
        recurring_patterns=data.get("recurring_patterns", []),
        risk_score_trend=data.get(
            "risk_score_trend",
            [r.overall_risk_score for r in reports],
        ),
        strengths=data.get("strengths", []),
        improvement_areas=data.get("improvement_areas", []),
        overall_risk_score=data.get(
            "overall_risk_score",
            sum(r.overall_risk_score for r in reports) / max(len(reports), 1),
        ),
    )
