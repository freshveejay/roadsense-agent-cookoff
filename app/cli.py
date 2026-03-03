"""RoadSense Agent CLI — main entrypoint.

Commands:
  analyze   - Analyze a single dashcam video
  profile   - Generate driver profile from multiple clips
  serve     - Launch web viewer
  health    - Check Cosmos endpoint health
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

load_dotenv()

console = Console()


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
def cli(verbose: bool):
    """RoadSense Agent — AI-powered dashcam safety analysis."""
    _setup_logging(verbose)


@cli.command()
@click.argument("video", type=click.Path(exists=True))
@click.option(
    "-o", "--output", type=click.Path(), default="./outputs", help="Output directory for reports"
)
@click.option("--fps", type=float, default=2.0, help="Frame sampling rate")
@click.option("--no-cache", is_flag=True, help="Disable caching")
@click.option("--keyframes-only", is_flag=True, help="Only extract keyframes, skip Cosmos")
@click.option(
    "--counterfactual/--no-counterfactual", default=True, help="Run counterfactual what-if analysis"
)
def analyze(
    video: str,
    output: str,
    fps: float,
    no_cache: bool,
    keyframes_only: bool,
    counterfactual: bool,
):
    """Analyze a single dashcam video clip."""
    from pipeline.ingest import sample_frames
    from pipeline.evidence_schema import EvidenceBundle
    from pipeline.tools.motion_events import analyze_motion
    from pipeline.tools.lane_metrics import analyze_lanes
    from pipeline.tools.detect_objects import ObjectDetector
    from pipeline.tools.proximity import analyze_proximity
    from pipeline.tools.traffic_controls import extract_traffic_controls
    from pipeline.tools.keyframes import select_keyframes
    from pipeline.tools.tesla_events import discover_event_json, parse_tesla_event
    from pipeline.tools.speed_estimate import estimate_speeds
    from pipeline.cosmos.cosmos_client import CosmosClient
    from pipeline.cosmos.prompt import SYSTEM_PROMPT, build_user_prompt
    from pipeline.cosmos.report import build_report, save_report
    from pipeline.cosmos.counterfactual import analyze_all_counterfactuals

    video_path = Path(video).resolve()
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir = output_dir / "keyframes"

    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        # Step 1: Ingest
        task = progress.add_task("Ingesting video...", total=None)
        sampled = sample_frames(video_path, sample_fps=fps, output_dir=str(output_dir))
        progress.update(
            task,
            completed=True,
            description=f"Ingested: {len(sampled.frames)} frames from {sampled.meta.duration_seconds:.1f}s video",
        )

        console.print(
            f"  Video: {sampled.meta.width}x{sampled.meta.height} @ "
            f"{sampled.meta.fps:.1f}fps, codec={sampled.meta.codec}"
        )

        # Initialize evidence bundle
        evidence = EvidenceBundle(
            video_path=str(video_path),
            duration_seconds=sampled.meta.duration_seconds,
            fps=sampled.meta.fps,
            frame_count=sampled.meta.total_frames,
            sample_fps=fps,
        )

        # Step 1b: Auto-discover Tesla event.json
        event_json = discover_event_json(video_path)
        if event_json:
            tesla_ctx = parse_tesla_event(event_json)
            if tesla_ctx:
                evidence.tesla_context = tesla_ctx
                console.print(f"  Tesla context: {tesla_ctx.trigger_reason}")
                if tesla_ctx.city:
                    console.print(f"  Location: {tesla_ctx.city}")
                if tesla_ctx.time_of_day:
                    console.print(f"  Time: {tesla_ctx.day_of_week} {tesla_ctx.time_of_day}")

        # Step 2: Perception pipeline (parallel where possible)
        task = progress.add_task("Running motion analysis...", total=None)
        evidence.motion_events = analyze_motion(
            sampled.frames, sampled.timestamps, sampled.frame_indices
        )
        progress.update(
            task, completed=True, description=f"Motion: {len(evidence.motion_events)} events"
        )

        task = progress.add_task("Running lane analysis...", total=None)
        evidence.lane_metrics = analyze_lanes(
            sampled.frames, sampled.timestamps, sampled.frame_indices
        )
        departures = sum(1 for lm in evidence.lane_metrics if lm.departure_detected)
        progress.update(task, completed=True, description=f"Lanes: {departures} departures")

        task = progress.add_task("Running object detection...", total=None)
        detector = ObjectDetector()
        evidence.detected_objects = detector.detect_with_tracking(
            sampled.frames, sampled.timestamps, sampled.frame_indices
        )
        progress.update(
            task,
            completed=True,
            description=f"Objects: {len(evidence.detected_objects)} detections",
        )

        task = progress.add_task("Analyzing proximity...", total=None)
        evidence.proximity_alerts = analyze_proximity(
            evidence.detected_objects, sampled.timestamps, fps
        )
        progress.update(
            task, completed=True, description=f"Proximity: {len(evidence.proximity_alerts)} alerts"
        )

        task = progress.add_task("Detecting traffic controls...", total=None)
        evidence.traffic_controls = extract_traffic_controls(
            evidence.detected_objects, sampled.frames, sampled.timestamps, sampled.frame_indices
        )
        progress.update(
            task, completed=True, description=f"Traffic controls: {len(evidence.traffic_controls)}"
        )

        # Step 2b: Speed estimation from optical flow
        task = progress.add_task("Estimating vehicle speed...", total=None)
        evidence.speed_estimates = estimate_speeds(evidence.motion_events)
        speed_count = len([s for s in evidence.speed_estimates if s.speed_kph > 0])
        progress.update(task, completed=True, description=f"Speed: {speed_count} readings")

        # Step 3: Keyframe selection
        task = progress.add_task("Selecting keyframes...", total=None)
        evidence.keyframes = select_keyframes(
            sampled.frames, sampled.timestamps, sampled.frame_indices, evidence, keyframes_dir
        )
        progress.update(
            task, completed=True, description=f"Keyframes: {len(evidence.keyframes)} selected"
        )

        # Save evidence bundle
        evidence_path = output_dir / "evidence.json"
        with open(evidence_path, "w") as f:
            json.dump(evidence.model_dump(), f, indent=2, default=str)
        console.print(f"  Evidence saved: {evidence_path}")

        if keyframes_only:
            console.print("[bold green]Keyframe extraction complete.[/bold green]")
            return

        # Step 4: Cosmos analysis
        task = progress.add_task("Consulting Cosmos Reason 2...", total=None)

        cache_db = None if no_cache else str(output_dir / "cache.db")
        with CosmosClient(cache_db=cache_db) as client:
            if not client.health_check():
                console.print("[bold red]Cosmos endpoint unreachable![/bold red]")
                console.print(f"  URL: {client.api_url}")
                sys.exit(1)

            user_prompt = build_user_prompt(evidence)
            # Send top 8 keyframes by risk score to avoid overwhelming the model
            top_keyframes = sorted(evidence.keyframes, key=lambda k: k.risk_score, reverse=True)[:8]
            keyframe_paths = [kf.path for kf in top_keyframes]

            cosmos_response = client.analyze(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=keyframe_paths,
            )
            progress.update(
                task,
                completed=True,
                description=f"Cosmos: responded in {cosmos_response.elapsed_seconds:.1f}s",
            )

            # Step 5: Build report
            task = progress.add_task("Generating report...", total=None)
            processing_time = time.time() - start_time
            report = build_report(cosmos_response, evidence, processing_time)

            # Step 6: Counterfactual analysis
            if counterfactual and report.incidents:
                progress.update(task, description="Running counterfactual analysis...")
                report.counterfactuals = analyze_all_counterfactuals(client, report.incidents)

        json_path, md_path = save_report(report, output_dir)
        progress.update(task, completed=True, description="Report generated")

    # Print summary
    elapsed = time.time() - start_time
    console.print()
    console.print("[bold green]Analysis complete![/bold green]")
    console.print(f"  Risk score: {report.overall_risk_score:.0%}")
    console.print(f"  Incidents: {len(report.incidents)}")
    console.print(f"  Processing time: {elapsed:.1f}s")
    console.print(f"  Report: {md_path}")
    console.print(f"  JSON: {json_path}")


@cli.command()
@click.argument("report_dirs", nargs=-1, type=click.Path(exists=True))
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    default="./outputs/profile",
    help="Profile output directory",
)
def profile(report_dirs: tuple[str, ...], output: str):
    """Generate a driver profile from multiple analysis reports.

    Pass the output directories from previous 'roadsense analyze' runs.
    Example: roadsense profile outputs/trip1 outputs/trip2 outputs/trip3
    """
    from pipeline.cosmos.cosmos_client import CosmosClient
    from pipeline.cosmos.driver_profile import aggregate_driver_profile
    from pipeline.evidence_schema import SafetyReport

    if len(report_dirs) < 2:
        console.print("[bold red]Need at least 2 report directories for driver profile.[/bold red]")
        console.print(
            "Run 'roadsense analyze' on each clip first, then pass the output directories."
        )
        sys.exit(1)

    # Load existing reports
    reports = []
    for report_dir in report_dirs:
        report_path = Path(report_dir) / "report.json"
        if not report_path.exists():
            console.print(f"[yellow]Skipping {report_dir}: no report.json found[/yellow]")
            continue
        with open(report_path) as f:
            data = json.load(f)
        reports.append(SafetyReport(**data))

    if len(reports) < 2:
        console.print("[bold red]Need at least 2 valid reports.[/bold red]")
        sys.exit(1)

    console.print(f"Generating driver profile from {len(reports)} trips...")

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    with CosmosClient(cache_db=str(output_dir / "cache.db")) as client:
        if not client.health_check():
            console.print("[bold red]Cosmos endpoint unreachable![/bold red]")
            sys.exit(1)

        driver_profile = aggregate_driver_profile(client, reports)

    # Save profile
    profile_path = output_dir / "driver_profile.json"
    with open(profile_path, "w") as f:
        json.dump(driver_profile.model_dump(), f, indent=2, default=str)

    console.print()
    console.print("[bold green]Driver Profile Generated![/bold green]")
    console.print(f"  Overall risk: {driver_profile.overall_risk_score:.0%}")
    console.print(f"  Trips analyzed: {driver_profile.total_clips}")
    if driver_profile.recurring_patterns:
        console.print("  Recurring patterns:")
        for p in driver_profile.recurring_patterns:
            console.print(f"    - {p}")
    if driver_profile.improvement_areas:
        console.print("  Areas for improvement:")
        for area in driver_profile.improvement_areas:
            console.print(f"    - {area}")
    console.print(f"  Profile saved: {profile_path}")


@cli.command()
@click.option(
    "--host", default="127.0.0.1", help="Host to bind to (use 0.0.0.0 for all interfaces)"
)
@click.option("--port", type=int, default=8787, help="Port to serve on")
@click.option(
    "--output-dir", type=click.Path(), default="./outputs", help="Directory containing reports"
)
def serve(host: str, port: int, output_dir: str):
    """Launch the web viewer for browsing reports."""
    import uvicorn
    from app.web.server import create_app

    app = create_app(output_dir=output_dir)
    console.print(f"[bold green]RoadSense Web Viewer[/bold green] at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


@cli.command()
def health():
    """Check Cosmos endpoint connectivity."""
    from pipeline.cosmos.cosmos_client import CosmosClient

    with CosmosClient() as client:
        console.print(f"Checking Cosmos at {client.api_url}...")

        if client.health_check():
            console.print("[bold green]Cosmos is healthy![/bold green]")
            console.print(f"  Model: {client.model}")
        else:
            console.print("[bold red]Cosmos is unreachable![/bold red]")
            sys.exit(1)


if __name__ == "__main__":
    cli()
