# RoadSense Agent (Dashcam Driving Safety Reasoning) — Cosmos Cookoff Build Plan

> **Goal:** Ship a judge-optimized, IP-safe Cosmos Cookoff submission by **Thu, Mar 5, 2026 @ 5:00pm PT**.  
> **Submission requires:** Text description + **demo video (<3 min)** + **public repo URL + README deployment instructions**.  
> Source: https://luma.com/nvidia-cosmos-cookoff

---

## 0) What we’re building (judge-optimized)

### Project title (neutral / brand-free)
**RoadSense Agent: Dashcam Driving Safety Reasoning with Cosmos Reason 2**

### One-liner
An AI agent that watches real driving footage and produces a **timecoded safety report** (near-misses, risky patterns, rule-related hazards, actionable coaching) by combining **tool outputs** (detections + events) with **Cosmos Reason 2** for high-level reasoning.

### Why this wins
Judges want a **physical-world video analytics agent** that demonstrates **temporal reasoning**. We *do not* compete on proprietary signal-processing or enterprise SaaS scaffolding.

### How we protect IP
- **Do not include** your flash detector or broadcast compliance engine in this submission.
- The cookoff repo contains only: (1) basic tool extractors, (2) evidence schema, (3) Cosmos reasoning + reporting, (4) tiny web viewer.

---

## 1) Minimal scope that still feels “wow”

We will ship **6 capabilities**:

1. **Event extraction (tools):**
   - hard braking / hard acceleration / high jerk
   - lane drift / lane departure (heuristic or simple lane model)
   - close-follow / cut-in (rough proxy)
   - intersection hazard cues (stop sign / red light visible, low-confidence okay)

2. **Object + proximity timeline:**
   - vehicles + pedestrians + cyclists (coarse detection is fine)
   - simple distance / TTC proxy (bbox growth rate, non-calibrated)

3. **Cosmos Reason 2:**
   - explain incidents using physical-world reasoning
   - rank severity + category scores
   - generate concise coaching recommendations

4. **Timecoded report:**
   - `report.json` (strict schema)
   - `report.md` (human readable)

5. **Evidence artifacts:**
   - keyframes captured at important times
   - all tool outputs logged in `evidence.json`

6. **Tiny web viewer:**
   - drag & drop a `report.json` + browse incidents with frames and timecodes

---

## 2) Repo structure (public + safe)

Repo name (suggested): `roadsense-agent-cosmos-cookoff`

```
roadsense-agent/
  README.md
  LICENSE
  THIRD_PARTY_NOTICES.md
  pyproject.toml
  requirements.txt (or uv.lock)
  docker/
    Dockerfile
  app/
    cli.py                  # main entrypoint
    web/
      server.py             # tiny viewer server (FastAPI)
      static/
        index.html
        app.js
        styles.css
  pipeline/
    ingest.py               # decode + frame sampling
    evidence_schema.py      # canonical data contract
    tools/
      motion_events.py      # accel/brake/jerk proxies
      detect_objects.py     # lightweight detector wrapper
      lane_metrics.py       # lane drift / departure proxy
      proximity.py          # TTC-ish proxy
      traffic_controls.py   # stop sign / light heuristics
      keyframes.py          # frame selection
    cosmos/
      prompt.py             # system + user prompt templates
      cosmos_client.py      # Cosmos Reason 2 call
      report.py             # report.json + report.md renderer
  samples/
    sample_clip_01.mp4      # only if you have rights to publish
  outputs/
    .gitkeep
```

**Public-safe rule:** no internal SaaS code, no secret sauce, no customer-specific configs.

---

## 3) Evidence Bundle contract (crucial for judge clarity)

Tools generate **evidence.json** like:

```json
{
  "video_meta": {"duration_s": 63.2, "fps": 30, "resolution": "1920x1080"},
  "events": [
    {"t": 12.4, "type": "hard_brake", "severity": 0.8, "details": {"delta_v_proxy": -9.2}},
    {"t": 22.1, "type": "lane_departure", "severity": 0.6, "details": {"side": "right"}}
  ],
  "entities": [
    {"t": 21.9, "id": "veh_3", "type": "vehicle", "bbox": [0.55,0.42,0.72,0.81], "distance_est_m_proxy": 7.5}
  ],
  "traffic_controls": [
    {"t": 28.0, "type": "red_light_visible", "confidence": 0.7}
  ],
  "frames": [
    {"t": 22.1, "path": "outputs/frames/f_0221.jpg", "caption": "adjacent vehicle close while drifting"}
  ]
}
```

---

## 4) Cosmos Reason 2 prompt + strict output schema

### System prompt (template)
You are a safety analyst for on-road driving footage. You will be given a structured evidence bundle extracted from dashcam video (events, entities, traffic controls, and keyframes).  
Identify safety-relevant incidents, explain why they are risky using physical-world reasoning, estimate severity, and provide coaching recommendations.  
Return strict JSON matching the provided schema. Do not invent details not supported by evidence.

### Output schema (report.json)
```json
{
  "overall_score": 0,
  "risk_summary": [
    {"category":"following_distance","score":0,"notes":"..."}
  ],
  "incidents": [
    {
      "t_start": 21.8,
      "t_end": 23.5,
      "title": "Unsafe lane drift near adjacent vehicle",
      "severity": "medium",
      "why_risky": ["...", "..."],
      "evidence": {"events": ["lane_departure", "close_follow"], "frames": ["f_0221.jpg"]},
      "recommendations": [
        {"action":"Correct lane centering earlier", "how":"...", "expected_effect":"..."}
      ]
    }
  ],
  "top_3_coaching_points": ["...", "...", "..."]
}
```

---

## 5) CLI + Tiny Web Viewer (stunning, but still fast)

### CLI commands (one-liners)
**Run analysis**
```bash
python -m app.cli run --input ./samples/sample_clip_01.mp4 --out ./outputs/run_01
```

**Start viewer**
```bash
python -m app.web.server --dir ./outputs/run_01 --port 8787
```

### Viewer features (minimal but impressive)
- left: incident list (sorted by severity)
- center: keyframe
- right: “why risky” + coaching + evidence
- scrub: click timecode -> shows nearest frame
- “Export Markdown” button (downloads report.md)

---

## 6) Implementation plan for Claude Code (tickets)

### Phase A — End-to-end demo (Day 1–2)
A1. **Project scaffolding**
- repo + module layout + CLI skeleton
- Dockerfile that runs CLI + viewer

A2. **Ingest + keyframes**
- ffmpeg decode helper
- sample 1–2 fps + add “event frames” later

A3. **Motion events**
- compute coarse optical-flow magnitude proxy
- derive: hard_brake / hard_accel / jerk spikes

A4. **Objects (baseline)**
- plug-in detector wrapper (keep swappable)
- output bboxes + simple IOU tracking

A5. **Evidence bundle + storage**
- write `evidence.json`
- dump frames to `outputs/frames/`

A6. **Cosmos Reason 2 reasoning**
- implement Cosmos client + prompt templates
- output `report.json` + `report.md`

A7. **Tiny viewer v1**
- static HTML/JS
- loads report + frames from local dir served by FastAPI

### Phase B — “Wow layer” (Day 3–4)
B1. **Proximity / TTC proxy**
- bbox growth-rate heuristic
- emit `close_follow` events when risk threshold exceeded

B2. **Lane drift proxy**
- quick lane model or image-space lane centering heuristic
- emit `lane_drift` + `lane_departure`

B3. **Traffic controls cues**
- simple stop sign / red light heuristic (low confidence ok)
- it’s evidence for Cosmos, not the final truth

B4. **Scoring**
- convert incidents into category scores + overall score

### Phase C — Submission polish (Day 5)
C1. README with:
- one-command run
- architecture diagram (ASCII ok)
- output examples (screenshots)

C2. Demo video (<3 min):
- 0:00–0:15: what it is
- 0:15–0:45: run CLI
- 0:45–2:00: show viewer + timecoded incidents
- 2:00–2:45: explain Cosmos reasoning value
- 2:45–3:00: close with impact

C3. Third-party notices:
- list Parakeet, Whisper, detector, ffmpeg, Cosmos Reason 2
- “weights are not redistributed; pulled at runtime”

---

## 7) Dependencies list (what to disclose cleanly)

Create `THIRD_PARTY_NOTICES.md` and include:

- **NVIDIA Cosmos Reason 2** (reasoning / report generation) — contest reference: https://luma.com/nvidia-cosmos-cookoff
- **Parakeet ASR** (primary transcript + timestamps)
- **Whisper** (optional fallback / comparison)
- **FFmpeg** (decode)
- **Detector** (pluggable; choose permissive license model/provider)
- **FastAPI** (tiny viewer server)

---

## 8) Budget plan (Nebius + Brev credits)

### Known reference prices (as of Feb 2026)
- **Nebius published price page:** H100 listed at **$2.00/hr** (pricing page)  
  Source: https://nebius.com/prices
- **Brev console example:** H100 options vary; Nebius listing shown around **$3.54/hr** in one environment selector (provider-dependent)  
  Source: https://brev.nvidia.com/environment/new/public?gpu=H100

**Interpretation:** You likely have two practical cost bands:
- **Nebius direct** (lower): ~$2.00/hr for H100
- **Brev marketplace routing** (higher): ~$2.28–$3.54/hr depending on provider

> **Contest credits:** one public article mentions “third place: $500 in Brev credits.”  
> Source: https://roboticsandautomationnews.com/2026/02/08/nvidia-launches-robotics-hackathon-with-5000-top-prize-to-spur-physical-ai-development/98768/

(Your account may already have additional Brev/Nebius credits via partner programs—treat these numbers as “pricing sanity checks.”)

---

### Estimated compute needs (Cookoff Edition)

We are **not training**. We are:
- decoding + basic CV (light GPU optional)
- running ASR (GPU helpful)
- calling Cosmos Reason 2 (likely via endpoint / service)

**Workload estimate to ship:**
- Iteration runs: ~40–80 total pipeline runs across a few clips
- Average run time (target): 3–8 minutes of GPU time each (depending on detector + ASR config)

#### Budget scenarios (GPU hours total)
**Scenario 1 — Lean (ship fast): 20 GPU-hours**
- Enough for 40–60 runs if each ~20–30 minutes wall-clock with partial GPU utilization or optimized steps

**Scenario 2 — Comfortable: 40 GPU-hours**
- More runs + better tuning + nicer demo outputs

**Scenario 3 — Polished: 80 GPU-hours**
- Strong tuning, multiple clips, multiple prompt iterations, more stable demo

#### Estimated cost
Using **$2.00/hr** (Nebius direct H100):
- 20h → **$40**
- 40h → **$80**
- 80h → **$160**

Using **$3.54/hr** (example Brev Nebius listing):
- 20h → **$70.80**
- 40h → **$141.60**
- 80h → **$283.20**

**Recommendation:** plan for **40 GPU-hours** as the “comfort” budget.

---

### Practical compute plan (to minimize spend)

1) **Local CPU**: ffmpeg decode + frame extraction  
2) **GPU only for**:
   - detector inference
   - ASR batch passes (Parakeet/Whisper)
3) **Cosmos calls**: cache results and only re-run when evidence schema changes

---

## 9) What you should submit (tight checklist)

By **Mar 5 (5pm PT)**:
- ✅ public GitHub repo
- ✅ README: install + run + viewer + sample output
- ✅ `THIRD_PARTY_NOTICES.md`
- ✅ 2–3 minute demo video
- ✅ short write-up of impact + why Cosmos Reason 2 matters
- ✅ at least one clip you have rights to use (or provide instructions without bundling footage)

Source for deadline + deliverables: https://luma.com/nvidia-cosmos-cookoff

---

## 10) Claude Code “Replan & Implement” prompt (paste verbatim)

**Instruction to Claude Code:**

- Create a new repo `roadsense-agent-cosmos-cookoff` implementing:
  - CLI pipeline to generate `evidence.json`, `report.json`, `report.md`, and keyframes
  - Tiny FastAPI static viewer to browse incidents + frames
  - Pluggable detector interface, Parakeet + Whisper support, ffmpeg ingest
  - Cosmos Reason 2 client with strict JSON schema output and caching
- Prioritize shipping an impressive demo by March 5; do not include any proprietary flash detection or SaaS multi-tenant code.
- Implement Phase A then Phase B then Phase C as described above.
- Ensure code quality: ruff lint/format, typed functions where reasonable, and a minimal Dockerfile.
- Include THIRD_PARTY_NOTICES and README run instructions.

---

## Notes / optional upgrades (only if time remains)
- plate/face blurring for public demo clips
- “what-if” counterfactual: “If speed reduced by X mph, risk drops…”
- multi-clip batch mode: generate “driver profile” summary

