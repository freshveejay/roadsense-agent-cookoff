"""Counterfactual "what-if" analysis module.

One extra Cosmos call per incident to analyze alternative scenarios.
"""

from __future__ import annotations

import logging

from pipeline.cosmos.cosmos_client import CosmosClient
from pipeline.cosmos.prompt import (
    COUNTERFACTUAL_SYSTEM_PROMPT,
    build_counterfactual_prompt,
)
from pipeline.cosmos.text_utils import clean_reasoning_leakage, strip_think_tags
from pipeline.evidence_schema import CounterfactualAnalysis, Incident

logger = logging.getLogger(__name__)


def _synthesize_counterfactual_outcome(incident: Incident, scenario: str) -> str:
    """Generate a physics-based counterfactual outcome without Cosmos.

    Used as fallback when the model fails to produce a valid outcome.
    """
    physics = incident.physics or {}
    speed = physics.get("estimated_speed_kph")
    stopping_dist = physics.get("stopping_distance_m")

    title_lower = incident.title.lower()
    parts = []

    if "following" in scenario.lower() or "following" in title_lower or "tailgating" in title_lower:
        if speed:
            safe_dist = round(speed * 0.833, 1)  # 3 seconds at speed
            parts.append(
                f"At {speed} km/h, maintaining a 3-second following distance would require "
                f"~{safe_dist}m of clearance."
            )
        parts.append(
            "This buffer provides adequate reaction time for emergency braking "
            "and significantly reduces rear-end collision risk."
        )
    elif "braking" in scenario.lower() or "brake" in title_lower:
        if stopping_dist:
            reduced = round(stopping_dist * 0.7, 1)
            parts.append(
                f"Beginning braking 1 second earlier would reduce the stopping distance "
                f"from ~{stopping_dist}m to ~{reduced}m."
            )
        parts.append(
            "Earlier braking reduces deceleration force, improves vehicle stability, "
            "and increases the safety margin at the stop point."
        )
    elif "lane" in title_lower or "swerve" in title_lower:
        parts.append(
            "Correcting lane position within the first 0.5 seconds of drift would keep "
            "the vehicle centered with minimal steering input required."
        )
        parts.append("This reduces the risk of encroaching into adjacent lanes or road edges.")
    elif "speed" in title_lower:
        if speed:
            safe_stop = round(speed * 0.5, 1)
            parts.append(
                f"Traveling at the posted limit instead of ~{speed} km/h would reduce "
                f"stopping distance by approximately {safe_stop}m."
            )
        parts.append("Lower speeds provide more reaction time and reduce collision severity.")
    else:
        if speed:
            parts.append(
                f"At {speed} km/h, the additional 2 seconds of reaction time would provide "
                f"~{round(speed / 1.8, 1)}m of extra clearance."
            )
        parts.append(
            f"Applying the scenario '{scenario}' would reduce the severity of this incident "
            f"by allowing more time and distance for corrective action."
        )

    return " ".join(parts)


def _clean_outcome(text: str, incident: Incident, scenario: str) -> str:
    """Clean an outcome string, using smart extraction and synthesis fallback."""
    cleaned = clean_reasoning_leakage(text, max_length=500)

    # If cleaning stripped everything, synthesize a meaningful outcome
    if not cleaned or len(cleaned) < 20:
        logger.warning(
            f"Counterfactual outcome too short after cleaning — synthesizing for {incident.id}"
        )
        return _synthesize_counterfactual_outcome(incident, scenario)

    return cleaned


# Default counterfactual scenarios per incident type
DEFAULT_SCENARIOS = {
    "tailgating": "the driver maintained a 3-second following distance",
    "following": "the driver maintained a 3-second following distance",
    "hard_brake": "the driver began braking 1 second earlier",
    "hard brake": "the driver began braking 1 second earlier",
    "hard_accel": "the driver accelerated gradually instead of suddenly",
    "lane_departure": "the driver corrected within the first 0.5 seconds of drift",
    "lane departure": "the driver corrected within the first 0.5 seconds of drift",
    "speeding": "the driver was traveling at the posted speed limit",
    "red_light": "the driver stopped at the red light",
    "red light": "the driver stopped at the red light",
    "distraction": "the driver was fully attentive to the road",
    "proximity": "the driver maintained a 3-meter lateral buffer",
    "bicycle": "the driver maintained a 3-meter lateral buffer from the cyclist",
    "pedestrian": "the driver slowed to walking speed near the pedestrian",
    "swerve": "the driver maintained a steady, centered lane position",
}


def select_scenario(incident: Incident) -> str:
    """Select the most relevant counterfactual scenario for an incident."""
    title_lower = incident.title.lower()
    desc_lower = incident.description.lower()
    combined = f"{title_lower} {desc_lower}"

    for keyword, scenario in DEFAULT_SCENARIOS.items():
        if keyword in combined:
            return scenario

    return "the driver had 2 additional seconds of reaction time"


def analyze_counterfactual(
    client: CosmosClient,
    incident: Incident,
    scenario: str | None = None,
) -> CounterfactualAnalysis:
    """Run counterfactual analysis for a single incident."""
    if scenario is None:
        scenario = select_scenario(incident)

    prompt = build_counterfactual_prompt(incident.model_dump(), scenario)
    logger.info(f"Counterfactual analysis for {incident.id}: {scenario}")

    response = client.analyze(
        system_prompt=COUNTERFACTUAL_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.3,
        max_tokens=4096,
    )

    data = response.answer_json or {}

    # Strip any <think>/<answer> tags that leaked into the response fields
    raw_outcome = data.get("outcome", response.answer) or ""
    raw_reasoning = data.get("reasoning", response.thinking) or ""
    raw_scenario = data.get("scenario", scenario) or scenario

    return CounterfactualAnalysis(
        incident_id=data.get("incident_id", incident.id),
        scenario=strip_think_tags(raw_scenario),
        outcome=_clean_outcome(raw_outcome, incident, scenario),
        risk_reduction=data.get("risk_reduction", 0.5),
        reasoning=clean_reasoning_leakage(raw_reasoning),
    )


def analyze_all_counterfactuals(
    client: CosmosClient,
    incidents: list[Incident],
    max_incidents: int = 3,
) -> list[CounterfactualAnalysis]:
    """Run counterfactual analysis for the top incidents by severity."""
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_incidents = sorted(
        incidents,
        key=lambda i: (severity_order.get(i.severity.value, 4), -i.risk_score),
    )[:max_incidents]

    results = []
    for incident in sorted_incidents:
        try:
            cf = analyze_counterfactual(client, incident)
            results.append(cf)
        except Exception as e:
            logger.error(f"Counterfactual analysis failed for {incident.id}: {e}")

    return results
