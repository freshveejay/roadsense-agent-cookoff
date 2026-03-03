# RoadSense Agent

AI-powered dashcam safety analysis using NVIDIA Cosmos Reason 2 on DGX Spark.

RoadSense Agent watches dashcam footage and produces timecoded safety reports with physical-world reasoning. It uses a structured perception pipeline to extract evidence from video, then sends that evidence to Cosmos Reason 2 for physics-grounded incident analysis, counterfactual "what-if" scenarios, and actionable driving recommendations.

## Architecture

```
Video (MP4) --> [1] Ingest (ffmpeg, 2fps sampling)
                    |
                    +--> [2a] YOLOv11 object detection (GPU)   --+
                    +--> [2b] Farneback optical flow (CPU)      --+-- parallel
                    +--> [2c] Lane departure heuristic (CPU)    --+
                    +--> [2d] Traffic control detection (CPU)   --+
                    +--> [2e] Proximity / TTC estimation        --+
                    |
                    v
               [3] Evidence Assembly
                    evidence.json + keyframes with burned timestamps
                    |
                    v
               [4] Cosmos Reason 2 (8B, vLLM)
                    system prompt + evidence + keyframe images
                    --> <think>reasoning chain</think>
                    --> <answer>{structured report JSON}</answer>
                    |
                    v
               [5] Report: report.json + report.md
               [6] Web Viewer at :8787
```

**All-NVIDIA stack:** DGX Spark, Cosmos Reason 2, vLLM, YOLOv11 (Ultralytics), TensorRT-ready.

## Quick Start

### Prerequisites

- Python 3.10+
- ffmpeg
- NVIDIA GPU with CUDA (for YOLO inference)
- Cosmos Reason 2 NIM running via vLLM (see [Cosmos Setup](#cosmos-setup))

### Install

```bash
git clone https://github.com/your-org/roadsense-agent.git
cd roadsense-agent
python -m venv .venv
source .venv/bin/activate
pip install .
```

### Configure

```bash
cp .env.example .env
# Edit .env with your Cosmos endpoint URL
```

### Analyze a Video

```bash
roadsense analyze samples/dashcam_clip.mp4 -o outputs/my_trip
```

This runs the full pipeline: ingest, perception, evidence assembly, Cosmos analysis, and report generation. Output includes `report.json`, `report.md`, `evidence.json`, and keyframe images.

### Browse Reports

```bash
roadsense serve --output-dir outputs
# Open http://localhost:8787
```

The web viewer supports multi-report browsing with:
- Risk trend chart across all trips
- Expandable incident cards with physics data and reasoning chains
- Evidence keyframes with timestamps
- Counterfactual "what-if" analysis
- JSON and Markdown export

### Generate Driver Profile

```bash
roadsense profile outputs/trip1 outputs/trip2 outputs/trip3
```

Aggregates multiple trip reports into a driver profile with recurring patterns, strengths, and improvement areas.

### Check Cosmos Health

```bash
roadsense health
```

## Docker

```bash
# Build
docker compose -f docker/docker-compose.yml build

# Analyze a video
docker compose -f docker/docker-compose.yml run roadsense \
  analyze samples/your_video.mp4 -o outputs/your_trip

# Launch web viewer
docker compose -f docker/docker-compose.yml up
# Open http://localhost:8787
```

The Docker image includes all dependencies and downloads the YOLO model at build time. Cosmos Reason 2 should be running separately (the container connects to it via `COSMOS_API_URL`).

## Cosmos Setup

RoadSense requires a Cosmos Reason 2 endpoint. Options:

### Option A: DGX Spark (recommended for demo)

```bash
# On DGX Spark, pull and run the Cosmos NIM
docker run --gpus all -p 8004:8000 \
  nvcr.io/nim/nvidia/cosmos-reason2-8b:latest
```

Then set in `.env`:
```
COSMOS_API_URL=http://192.168.1.109:8004/v1
```

### Option B: Cloud GPU (Nebius/Lambda/etc.)

Deploy vLLM on an H100 instance:
```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server \
  --model nvidia/cosmos-reason2-8b \
  --port 8000
```

### Option C: NVIDIA API Catalog

Use the hosted endpoint with an API key:
```
COSMOS_API_URL=https://integrate.api.nvidia.com/v1
COSMOS_API_KEY=your-nvidia-api-key
COSMOS_MODEL=nvidia/cosmos-reason2-8b
```

## CLI Reference

```
Usage: roadsense [OPTIONS] COMMAND [ARGS]...

Commands:
  analyze   Analyze a single dashcam video clip
  profile   Generate driver profile from multiple reports
  serve     Launch the web viewer
  health    Check Cosmos endpoint connectivity

Analyze options:
  -o, --output PATH          Output directory (default: ./outputs)
  --fps FLOAT                Frame sampling rate (default: 2.0)
  --no-cache                 Disable response caching
  --keyframes-only           Only extract keyframes, skip Cosmos
  --counterfactual/--no-counterfactual  Run what-if analysis (default: on)
```

## Project Structure

```
roadsense-agent/
  app/
    cli.py                    # CLI entrypoint (click)
    web/
      server.py               # FastAPI web viewer
      static/                 # HTML, JS, CSS
  pipeline/
    ingest.py                 # ffmpeg decode + frame sampling
    evidence_schema.py        # Pydantic data contracts
    cache.py                  # SQLite response cache
    tools/
      detect_objects.py       # YOLOv11 + tracking
      motion_events.py        # Optical flow analysis
      lane_metrics.py         # Lane departure detection
      proximity.py            # TTC estimation
      traffic_controls.py     # Stop sign / light detection
      keyframes.py            # Event-driven keyframe selection
    cosmos/
      cosmos_client.py        # vLLM API client with caching
      prompt.py               # System + user prompt templates
      report.py               # Report generation (JSON + MD)
      counterfactual.py       # What-if analysis
      driver_profile.py       # Multi-trip aggregation
      text_utils.py           # Response tag cleanup
  docker/
    Dockerfile
    docker-compose.yml
```

## How It Works

1. **Ingest**: ffmpeg decodes the video at 2fps, extracting frames and metadata.

2. **Perception Pipeline**: Five parallel analysis tools process the frames:
   - **Object Detection** (YOLOv11): Vehicles, pedestrians, cyclists, traffic signs with tracking
   - **Motion Analysis** (Farneback optical flow): Hard braking, acceleration, swerves, jerks
   - **Lane Analysis** (Hough transform): Lane position and departure detection
   - **Proximity** (bbox growth rate): Time-to-collision estimation without depth models
   - **Traffic Controls**: Stop sign and traffic light state detection

3. **Evidence Assembly**: Results are combined into a structured `evidence.json` bundle. The most relevant keyframes are selected based on risk score and timestamps are burned into the frame images.

4. **Cosmos Reasoning**: The evidence bundle and top-8 keyframes are sent to Cosmos Reason 2 with a system prompt optimized for physical-world safety reasoning. The model produces a chain-of-thought analysis followed by a structured JSON report.

5. **Counterfactual Analysis**: For each incident, an additional Cosmos call explores "what if the driver had done X?" scenarios, quantifying potential risk reduction.

6. **Report Output**: JSON report (machine-readable), Markdown report (human-readable), and a web viewer for interactive browsing.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Third-Party Notices

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution of open-source dependencies.
