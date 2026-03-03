"""FastAPI web viewer for RoadSense reports.

Supports multi-report browsing across output subdirectories.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

# Allowed report directory name pattern (alphanumeric, hyphens, underscores)
_SAFE_DIR_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def _validate_report_name(name: str) -> None:
    """Validate a report directory name to prevent path traversal."""
    if not _SAFE_DIR_RE.match(name):
        raise HTTPException(400, "Invalid report name")


def create_app(output_dir: str = "./outputs") -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(title="RoadSense Agent", version="0.1.0")
    output_path = Path(output_dir).resolve()

    # CORS — restrictive: same-origin only
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=[],
    )

    # Security headers
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' blob:; "
            "style-src 'self'; "
            "script-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'"
        )
        return response

    # Serve static files
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        index_file = STATIC_DIR / "index.html"
        return HTMLResponse(
            content=index_file.read_text(),
            headers={"Content-Type": "text/html; charset=utf-8"},
        )

    @app.get("/api/reports")
    async def list_reports():
        """List all available reports with summary metadata."""
        if not output_path.exists():
            return []
        reports = []
        for sub in sorted(output_path.iterdir()):
            # Guard against symlinks escaping the output directory
            if not sub.resolve().is_relative_to(output_path):
                continue
            report_file = sub / "report.json"
            if sub.is_dir() and report_file.exists():
                try:
                    with open(report_file) as f:
                        data = json.load(f)
                    incidents = data.get("incidents", [])
                    severity_breakdown = {}
                    for inc in incidents:
                        sev = inc.get("severity", "unknown")
                        severity_breakdown[sev] = severity_breakdown.get(sev, 0) + 1
                    entry = {
                        "name": sub.name,
                        "video_path": data.get("video_path", ""),
                        "overall_risk_score": data.get("overall_risk_score", 0),
                        "duration_seconds": data.get("duration_seconds", 0),
                        "incident_count": len(incidents),
                        "incident_severity_breakdown": severity_breakdown,
                        "analysis_timestamp": data.get("analysis_timestamp", ""),
                    }
                    # Include Tesla context summary if available
                    tesla_ctx = data.get("tesla_context")
                    if tesla_ctx:
                        entry["tesla_context_summary"] = {
                            "city": tesla_ctx.get("city"),
                            "time_of_day": tesla_ctx.get("time_of_day"),
                            "trigger_reason": tesla_ctx.get("trigger_reason"),
                            "is_sentry_event": tesla_ctx.get("is_sentry_event", False),
                        }
                    reports.append(entry)
                except (json.JSONDecodeError, OSError):
                    continue
        return reports

    @app.get("/api/reports/{report_name}")
    async def get_report(report_name: str):
        """Get a specific report by name."""
        _validate_report_name(report_name)
        report_path = output_path / report_name / "report.json"
        if not report_path.exists():
            raise HTTPException(404, f"Report '{report_name}' not found.")
        with open(report_path) as f:
            return json.load(f)

    @app.get("/api/reports/{report_name}/evidence")
    async def get_evidence(report_name: str):
        _validate_report_name(report_name)
        evidence_path = output_path / report_name / "evidence.json"
        if not evidence_path.exists():
            raise HTTPException(404, "No evidence found.")
        with open(evidence_path) as f:
            return json.load(f)

    @app.get("/api/reports/{report_name}/keyframes")
    async def list_keyframes(report_name: str):
        _validate_report_name(report_name)
        kf_dir = output_path / report_name / "keyframes"
        if not kf_dir.exists():
            return []

        # Try to enrich with metadata from evidence.json
        metadata = {}
        evidence_path = output_path / report_name / "evidence.json"
        if evidence_path.exists():
            try:
                with open(evidence_path) as f:
                    evidence = json.load(f)
                for kf in evidence.get("keyframes", []):
                    filename = Path(kf.get("path", "")).name
                    if filename:
                        metadata[filename] = {
                            "timestamp": kf.get("timestamp", 0),
                            "reason": kf.get("reason", ""),
                            "risk_score": kf.get("risk_score", 0),
                        }
            except (json.JSONDecodeError, OSError):
                pass

        result = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for f in sorted(kf_dir.glob(ext)):
                entry = {"filename": f.name}
                if f.name in metadata:
                    entry.update(metadata[f.name])
                result.append(entry)
        result.sort(key=lambda e: e["filename"])
        return result

    @app.get("/api/reports/{report_name}/keyframes/{filename}")
    async def get_keyframe(report_name: str, filename: str):
        _validate_report_name(report_name)
        kf_path = (output_path / report_name / "keyframes" / filename).resolve()
        jail = (output_path / report_name / "keyframes").resolve()
        if not kf_path.is_relative_to(jail):
            raise HTTPException(403, "Access denied")
        if not kf_path.exists():
            raise HTTPException(404, "Keyframe not found")
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }
        media_type = mime_types.get(kf_path.suffix.lower(), "image/jpeg")
        return FileResponse(str(kf_path), media_type=media_type)

    @app.get("/api/reports/{report_name}/markdown")
    async def get_report_markdown(report_name: str):
        _validate_report_name(report_name)
        md_path = output_path / report_name / "report.md"
        if not md_path.exists():
            raise HTTPException(404, "No markdown report found.")
        return {"markdown": md_path.read_text()}

    @app.get("/api/batch-status")
    async def batch_status():
        """Get batch processing progress for the dashboard."""
        progress_file = output_path / ".batch_progress"
        result = {
            "active": False,
            "status": "idle",
            "total": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "current": "",
            "eta_minutes": "",
            "started": "",
            "updated": "",
            "completed_reports": [],
        }

        # Read progress file if it exists
        if progress_file.exists():
            try:
                with open(progress_file) as f:
                    progress = json.load(f)
                result.update(progress)
                result["active"] = progress.get("status") == "running"
            except (json.JSONDecodeError, OSError):
                pass

        # Scan completed reports for the feed
        if output_path.exists():
            completed = []
            for sub in sorted(output_path.iterdir(), reverse=True):
                if sub.name.startswith(".") or sub.name.startswith("_"):
                    continue
                if not sub.resolve().is_relative_to(output_path):
                    continue
                report_file = sub / "report.json"
                if sub.is_dir() and report_file.exists():
                    try:
                        with open(report_file) as f:
                            data = json.load(f)
                        entry = {
                            "name": sub.name,
                            "video_path": data.get("video_path", ""),
                            "risk_score": data.get("overall_risk_score", 0),
                            "incidents": len(data.get("incidents", [])),
                            "duration": data.get("duration_seconds", 0),
                        }
                        ctx = data.get("tesla_context")
                        if ctx:
                            entry["city"] = ctx.get("city", "")
                            entry["trigger"] = ctx.get("trigger_reason", "")
                            entry["time_of_day"] = ctx.get("time_of_day", "")
                        completed.append(entry)
                    except (json.JSONDecodeError, OSError):
                        continue
            result["completed_reports"] = completed[:50]  # Last 50

        return result

    @app.get("/api/profile")
    async def get_profile():
        """Get the latest driver profile if available."""
        if not output_path.exists():
            raise HTTPException(404, "No output directory found.")
        # Search for most recent profile
        for sub in sorted(output_path.iterdir(), reverse=True):
            if not sub.resolve().is_relative_to(output_path):
                continue
            profile_file = sub / "driver_profile.json"
            if sub.is_dir() and profile_file.exists():
                with open(profile_file) as f:
                    return json.load(f)
        raise HTTPException(404, "No driver profile found.")

    # --- Legacy single-report endpoints (backward compat) ---

    @app.get("/api/report")
    async def get_report_legacy():
        """Legacy: get report from root output dir."""
        report_path = output_path / "report.json"
        if not report_path.exists():
            raise HTTPException(404, "No report found. Run 'roadsense analyze' first.")
        with open(report_path) as f:
            return json.load(f)

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": "0.2.0"}

    return app
