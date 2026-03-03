#!/usr/bin/env bash
# RoadSense Batch Processor — concat and analyze all T7 TeslaCam footage
# Processes SavedClips (79), SentryClips (28), and RecentClips sessions
# Uses first 5 front clips per event (≈5 min) to keep analysis manageable
# Writes live progress to outputs/.batch_progress for web dashboard
set -euo pipefail

T7_BASE="/Volumes/T7/BACKUPS/MODEL Y CAMERA FOOTAGE/TeslaCam"
T7_SAVED="$T7_BASE/SavedClips"
T7_SENTRY="$T7_BASE/SentryClips"
T7_RECENT="$T7_BASE/RecentClips"
SAMPLES="/Volumes/_Projects/ANTIGRAVITY/roadsense_agent_cookoff/samples"
OUTPUTS="/Volumes/_Projects/ANTIGRAVITY/roadsense_agent_cookoff/outputs"
VENV="/Volumes/_Projects/ANTIGRAVITY/roadsense_agent_cookoff/.venv/bin"
PROGRESS_FILE="$OUTPUTS/.batch_progress"
MAX_CLIPS=5  # Max 1-min clips to concat per event (≈5 min total)

cd /Volumes/_Projects/ANTIGRAVITY/roadsense_agent_cookoff
mkdir -p "$SAMPLES" "$OUTPUTS"

processed=0
skipped=0
failed=0
total=0
current=""
started=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

# --- Collect all jobs first to get total count ---
all_jobs=()

# SavedClips
for event_dir in "$T7_SAVED"/*/; do
    event_name=$(basename "$event_dir")
    clips_exist=$(find "$event_dir" -name "*-front.mp4" -maxdepth 1 2>/dev/null | head -1)
    [ -z "$clips_exist" ] && continue
    all_jobs+=("saved|${event_dir}|saved_${event_name}")
done

# SentryClips
for event_dir in "$T7_SENTRY"/*/; do
    event_name=$(basename "$event_dir")
    clips_exist=$(find "$event_dir" -name "*-front.mp4" -maxdepth 1 2>/dev/null | head -1)
    [ -z "$clips_exist" ] && continue
    all_jobs+=("sentry|${event_dir}|sentry_${event_name}")
done

# RecentClips sessions
for session_start in "13-09" "13-14" "13-19" "13-24" "15-13" "15-18" "15-23" "15-28" "15-32"; do
    clips_exist=$(find "$T7_RECENT" -name "2026-02-21_${session_start}*-front.mp4" -maxdepth 1 2>/dev/null | head -1)
    [ -z "$clips_exist" ] && continue
    all_jobs+=("recent||recent_feb21_${session_start}")
done

total=${#all_jobs[@]}

# --- Progress update function ---
update_progress() {
    local status="$1"
    local eta=""
    if [ "$processed" -gt 0 ] && [ "$status" = "running" ]; then
        local elapsed=$(( $(date +%s) - $(date -j -f "%Y-%m-%dT%H:%M:%SZ" "$started" +%s 2>/dev/null || echo 0) ))
        if [ "$elapsed" -gt 0 ]; then
            local remaining=$(( total - processed - skipped - failed ))
            local secs_per_job=$(( elapsed / (processed + skipped) ))
            local eta_secs=$(( remaining * secs_per_job ))
            local eta_min=$(( eta_secs / 60 ))
            eta="${eta_min}m"
        fi
    fi
    cat > "$PROGRESS_FILE" <<JSONEOF
{
  "status": "$status",
  "started": "$started",
  "total": $total,
  "processed": $processed,
  "skipped": $skipped,
  "failed": $failed,
  "current": "$current",
  "eta_minutes": "${eta:-}",
  "updated": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
JSONEOF
}

echo "=== RoadSense Batch Processor ==="
echo "Started: $(date)"
echo "Total jobs: $total"
echo ""

update_progress "running"

# --- Process each job ---
for job in "${all_jobs[@]}"; do
    IFS='|' read -r job_type event_dir output_name <<< "$job"

    # Skip if already processed
    if [ -f "$OUTPUTS/$output_name/report.json" ]; then
        skipped=$((skipped + 1))
        update_progress "running"
        continue
    fi

    current="$output_name"
    update_progress "running"

    if [ "$job_type" = "recent" ]; then
        # RecentClips session
        session_start="${output_name##recent_feb21_}"
        front_clips=()
        while IFS= read -r f; do
            front_clips+=("$f")
        done < <(find "$T7_RECENT" -name "2026-02-21_${session_start}*-front.mp4" -maxdepth 1 2>/dev/null | sort | head -n "$MAX_CLIPS")

        if [ ${#front_clips[@]} -lt 2 ]; then
            skipped=$((skipped + 1))
            update_progress "running"
            continue
        fi

        sample_file="$SAMPLES/tesla_${output_name}.mp4"
        concat_list=$(mktemp /tmp/roadsense_concat_XXXX.txt)
        for clip in "${front_clips[@]}"; do
            echo "file '$clip'" >> "$concat_list"
        done
        ffmpeg -f concat -safe 0 -i "$concat_list" -c copy "$sample_file" -y -loglevel error 2>/dev/null
        rm -f "$concat_list"

        echo "[$(date +%H:%M:%S)] Processing $output_name (${#front_clips[@]} clips)..."
    else
        # SavedClips or SentryClips
        front_clips=()
        while IFS= read -r f; do
            front_clips+=("$f")
        done < <(find "$event_dir" -name "*-front.mp4" -maxdepth 1 2>/dev/null | sort | head -n "$MAX_CLIPS")

        if [ ${#front_clips[@]} -eq 0 ]; then
            skipped=$((skipped + 1))
            update_progress "running"
            continue
        fi

        sample_file="$SAMPLES/tesla_${output_name}.mp4"

        if [ ${#front_clips[@]} -eq 1 ]; then
            cp "${front_clips[0]}" "$sample_file"
        else
            concat_list=$(mktemp /tmp/roadsense_concat_XXXX.txt)
            for clip in "${front_clips[@]}"; do
                echo "file '$clip'" >> "$concat_list"
            done
            ffmpeg -f concat -safe 0 -i "$concat_list" -c copy "$sample_file" -y -loglevel error 2>/dev/null
            rm -f "$concat_list"
        fi

        # Copy event.json alongside video for auto-discovery
        if [ -f "${event_dir}event.json" ]; then
            cp "${event_dir}event.json" "$SAMPLES/tesla_${output_name}_event.json"
        fi

        echo "[$(date +%H:%M:%S)] Processing $output_name (${#front_clips[@]} clips)..."
    fi

    if "$VENV/roadsense" analyze "$sample_file" -o "$OUTPUTS/$output_name" --no-cache 2>&1 | tail -5; then
        processed=$((processed + 1))
        echo "  -> Done ($processed processed so far)"
    else
        failed=$((failed + 1))
        echo "  -> FAILED"
    fi
    update_progress "running"
    echo ""
done

current=""
update_progress "complete"

echo "=== Batch Complete ==="
echo "Processed: $processed"
echo "Skipped (already done): $skipped"
echo "Failed: $failed"
echo "Finished: $(date)"
