// RoadSense Agent — Web Viewer
// Supports multi-report browsing with XSS-safe rendering

document.addEventListener('DOMContentLoaded', () => {
    loadReportList();

    // Wire up buttons (no inline onclick — CSP-safe)
    const backBtn = document.getElementById('back-btn');
    if (backBtn) backBtn.addEventListener('click', showReportList);
    const dlJson = document.getElementById('dl-json');
    if (dlJson) dlJson.addEventListener('click', downloadJSON);
    const dlMd = document.getElementById('dl-markdown');
    if (dlMd) dlMd.addEventListener('click', downloadMarkdown);

    // Lightbox controls
    const lbClose = document.getElementById('lightbox-close');
    const lbPrev = document.getElementById('lightbox-prev');
    const lbNext = document.getElementById('lightbox-next');
    const lbBackdrop = document.querySelector('.lightbox-backdrop');
    if (lbClose) lbClose.addEventListener('click', closeLightbox);
    if (lbPrev) lbPrev.addEventListener('click', () => navigateLightbox(-1));
    if (lbNext) lbNext.addEventListener('click', () => navigateLightbox(1));
    if (lbBackdrop) lbBackdrop.addEventListener('click', closeLightbox);
    document.addEventListener('keydown', (e) => {
        if (document.getElementById('lightbox').style.display === 'none') return;
        if (e.key === 'Escape') closeLightbox();
        if (e.key === 'ArrowLeft') navigateLightbox(-1);
        if (e.key === 'ArrowRight') navigateLightbox(1);
    });
});

let currentReport = null;
let currentReportName = null;
let currentKeyframes = [];
let lightboxIndex = 0;
let batchPollInterval = null;

// --- XSS Protection ---
function createTextEl(tag, text, className) {
    const el = document.createElement(tag);
    el.textContent = text;
    if (className) el.className = className;
    return el;
}

// --- Report List ---
async function loadReportList() {
    const loading = document.getElementById('loading');
    const noReport = document.getElementById('no-report');
    const selector = document.getElementById('report-selector');
    const batchDash = document.getElementById('batch-dashboard');

    try {
        // Check batch status first
        const batchResp = await fetch('/api/batch-status');
        const batchData = batchResp.ok ? await batchResp.json() : null;
        const batchActive = batchData && (batchData.active || batchData.status === 'complete');

        const resp = await fetch('/api/reports');
        if (!resp.ok) throw new Error('Failed to load reports');
        const reports = await resp.json();

        loading.style.display = 'none';

        // Show batch dashboard if batch is running or recently completed
        if (batchActive) {
            batchDash.style.display = 'block';
            renderBatchProgress(batchData);
            startBatchPolling();
        }

        if (!reports.length && !batchActive) {
            noReport.style.display = 'block';
            return;
        }

        if (reports.length > 0) {
            // If only one report and no batch running, go directly to it
            if (reports.length === 1 && !batchActive) {
                await loadReport(reports[0].name);
                return;
            }

            selector.style.display = 'block';
            selector.dataset.hasMultiple = 'true';
            renderRiskChart(reports);
            renderReportCards(reports);
            loadDriverProfile();
        }
    } catch (e) {
        loading.style.display = 'none';
        noReport.style.display = 'block';
    }
}

// --- Batch Progress ---
function startBatchPolling() {
    if (batchPollInterval) return;
    batchPollInterval = setInterval(pollBatchStatus, 8000);
}

function stopBatchPolling() {
    if (batchPollInterval) {
        clearInterval(batchPollInterval);
        batchPollInterval = null;
    }
}

async function pollBatchStatus() {
    try {
        const resp = await fetch('/api/batch-status');
        if (!resp.ok) return;
        const data = await resp.json();
        renderBatchProgress(data);

        // Refresh report list when new ones complete
        const selector = document.getElementById('report-selector');
        if (selector.style.display === 'block') {
            const reportsResp = await fetch('/api/reports');
            if (reportsResp.ok) {
                const reports = await reportsResp.json();
                if (reports.length > 0) {
                    renderRiskChart(reports);
                    renderReportCards(reports);
                }
            }
        }

        if (data.status === 'complete') {
            stopBatchPolling();
        }
    } catch (e) {
        // Polling failed — ignore
    }
}

function renderBatchProgress(data) {
    const dashboard = document.getElementById('batch-dashboard');
    if (!data || (!data.active && data.status !== 'complete')) {
        dashboard.style.display = 'none';
        return;
    }
    dashboard.style.display = 'block';

    // Status badge
    const badge = document.getElementById('batch-status-badge');
    badge.textContent = data.status === 'complete' ? 'Complete' : 'Processing';
    badge.className = `batch-status ${data.status === 'complete' ? 'batch-complete' : 'batch-running'}`;

    // ETA
    const eta = document.getElementById('batch-eta');
    if (data.eta_minutes && data.status !== 'complete') {
        eta.textContent = `~${data.eta_minutes} remaining`;
    } else if (data.status === 'complete') {
        eta.textContent = 'All done';
    } else {
        eta.textContent = 'Estimating...';
    }

    // Progress bar
    const done = data.processed + data.skipped;
    const total = data.total || 1;
    const pct = Math.round((done / total) * 100);
    document.getElementById('batch-bar').style.width = `${pct}%`;
    document.getElementById('batch-bar-label').textContent = `${done} / ${total} (${pct}%)`;

    // Stats
    const stats = document.getElementById('batch-stats');
    stats.replaceChildren();
    const statItems = [
        { label: 'Processed', value: data.processed, cls: 'stat-ok' },
        { label: 'Skipped', value: data.skipped, cls: 'stat-skip' },
        { label: 'Failed', value: data.failed, cls: 'stat-fail' },
    ];
    statItems.forEach(s => {
        if (s.value > 0 || s.label === 'Processed') {
            const el = createTextEl('span', `${s.value} ${s.label}`, `batch-stat ${s.cls}`);
            stats.appendChild(el);
        }
    });

    // Current clip
    const currentEl = document.getElementById('batch-current');
    if (data.current && data.status !== 'complete') {
        currentEl.replaceChildren();
        const spinner = document.createElement('div');
        spinner.className = 'batch-spinner';
        currentEl.appendChild(spinner);
        currentEl.appendChild(createTextEl('span', data.current, 'batch-current-name'));
        currentEl.style.display = 'flex';
    } else {
        currentEl.style.display = 'none';
    }

    // Completed feed
    const feedList = document.getElementById('batch-feed-list');
    feedList.replaceChildren();
    const reports = data.completed_reports || [];
    reports.forEach(r => {
        const row = document.createElement('div');
        row.className = 'batch-feed-item';
        row.addEventListener('click', () => loadReport(r.name));

        const left = document.createElement('div');
        left.className = 'feed-item-left';

        const riskPct = Math.round(r.risk_score * 100);
        const dot = document.createElement('div');
        dot.className = 'feed-risk-dot';
        dot.style.background = riskColor(riskPct);
        left.appendChild(dot);

        const info = document.createElement('div');
        info.className = 'feed-item-info';
        info.appendChild(createTextEl('div', r.name, 'feed-item-name'));
        const meta = [];
        if (r.city) meta.push(r.city);
        if (r.time_of_day) meta.push(r.time_of_day.replace(/_/g, ' '));
        if (r.incidents > 0) meta.push(`${r.incidents} incident${r.incidents !== 1 ? 's' : ''}`);
        if (meta.length) info.appendChild(createTextEl('div', meta.join(' \u2022 '), 'feed-item-meta'));
        left.appendChild(info);
        row.appendChild(left);

        const riskBadge = createTextEl('span', `${riskPct}%`, `risk-badge risk-${riskClass(riskPct)}`);
        row.appendChild(riskBadge);

        feedList.appendChild(row);
    });
}

function renderReportCards(reports) {
    const container = document.getElementById('report-cards');
    container.replaceChildren();

    reports.forEach(r => {
        const card = document.createElement('div');
        card.className = 'report-card';
        card.addEventListener('click', () => loadReport(r.name));

        const score = Math.round(r.overall_risk_score * 100);
        const scoreClass = riskClass(score);

        const header = document.createElement('div');
        header.className = 'report-card-header';

        const title = createTextEl('span', r.video_path || r.name, 'report-card-title');
        const badge = createTextEl('span', `${score}%`, `risk-badge risk-${scoreClass}`);
        header.appendChild(title);
        header.appendChild(badge);
        card.appendChild(header);

        const info = document.createElement('div');
        info.className = 'report-card-info';
        const infoParts = [`${Number(r.duration_seconds || 0).toFixed(1)}s`, `${r.incident_count} incident${r.incident_count !== 1 ? 's' : ''}`];
        info.textContent = infoParts.join(' | ');
        card.appendChild(info);

        // Tesla context line
        if (r.tesla_context_summary) {
            const ctx = r.tesla_context_summary;
            const ctxParts = [];
            if (ctx.city) ctxParts.push(ctx.city);
            if (ctx.time_of_day) ctxParts.push(ctx.time_of_day.replace(/_/g, ' '));
            if (ctx.trigger_reason) ctxParts.push(ctx.trigger_reason);
            if (ctxParts.length > 0) {
                card.appendChild(createTextEl('div', ctxParts.join(' \u2022 '), 'report-card-context'));
            }
        }

        container.appendChild(card);
    });
}

function renderRiskChart(reports) {
    const container = document.getElementById('risk-chart');
    container.replaceChildren();

    if (reports.length < 2) return;

    // Compute average risk
    const avgRisk = reports.reduce((s, r) => s + r.overall_risk_score, 0) / reports.length;
    const avgPct = Math.round(avgRisk * 100);

    // Average line label
    const avgLabel = createTextEl('div', `Average: ${avgPct}%`, 'chart-avg-label');
    container.appendChild(avgLabel);

    reports.forEach((r, idx) => {
        const row = document.createElement('div');
        row.className = 'chart-row';
        row.addEventListener('click', () => loadReport(r.name));

        const labelWrap = document.createElement('div');
        labelWrap.className = 'chart-label';
        const labelText = createTextEl('span', r.video_path || r.name);
        labelWrap.appendChild(labelText);

        // Show location/time from Tesla context if available
        if (r.tesla_context_summary) {
            const ctx = r.tesla_context_summary;
            if (ctx.city || ctx.time_of_day) {
                const meta = [];
                if (ctx.city) meta.push(ctx.city);
                if (ctx.time_of_day) meta.push(ctx.time_of_day.replace(/_/g, ' '));
                const sub = createTextEl('span', meta.join(' \u2022 '), 'chart-label-meta');
                labelWrap.appendChild(sub);
            }
        }

        row.appendChild(labelWrap);

        const barContainer = document.createElement('div');
        barContainer.className = 'chart-bar-container';

        // Average line overlay
        const avgLine = document.createElement('div');
        avgLine.className = 'chart-avg-line';
        avgLine.style.left = `${avgPct}%`;
        barContainer.appendChild(avgLine);

        const bar = document.createElement('div');
        bar.className = 'chart-bar';
        const pct = Math.min(Math.round(r.overall_risk_score * 100), 100);
        bar.style.width = `${pct}%`;
        bar.style.background = riskColor(pct);
        barContainer.appendChild(bar);
        row.appendChild(barContainer);

        // Value + trend arrow
        const valueWrap = document.createElement('div');
        valueWrap.className = 'chart-value-wrap';
        valueWrap.appendChild(createTextEl('span', `${pct}%`, 'chart-value'));

        // Trend arrow compared to previous
        if (idx > 0) {
            const prevPct = Math.round(reports[idx - 1].overall_risk_score * 100);
            const diff = pct - prevPct;
            if (Math.abs(diff) >= 3) {
                const arrow = createTextEl('span', diff > 0 ? '\u2191' : '\u2193',
                    `trend-arrow ${diff > 0 ? 'trend-up' : 'trend-down'}`);
                valueWrap.appendChild(arrow);
            }
        }

        // Incident count badge
        if (r.incident_count != null) {
            const incBadge = createTextEl('span', `${r.incident_count}`, 'chart-inc-badge');
            incBadge.title = `${r.incident_count} incident${r.incident_count !== 1 ? 's' : ''}`;
            valueWrap.appendChild(incBadge);
        }

        row.appendChild(valueWrap);
        container.appendChild(row);
    });
}

async function loadDriverProfile() {
    const section = document.getElementById('driver-profile-section');
    const container = document.getElementById('driver-profile');
    try {
        const resp = await fetch('/api/profile');
        if (!resp.ok) return;
        const profile = await resp.json();

        section.style.display = 'block';
        container.replaceChildren();

        // Header row: overall risk + stats
        const headerRow = document.createElement('div');
        headerRow.className = 'profile-header';

        const riskEl = document.createElement('div');
        riskEl.className = 'profile-risk';
        const riskPct = Math.round(profile.overall_risk_score * 100);
        riskEl.appendChild(createTextEl('span', `${riskPct}%`, `profile-risk-value risk-text-${riskClass(riskPct)}`));
        riskEl.appendChild(createTextEl('span', 'Overall Risk', 'profile-risk-label'));
        headerRow.appendChild(riskEl);

        const statsEl = document.createElement('div');
        statsEl.className = 'profile-stats';
        statsEl.appendChild(createTextEl('span', `${profile.total_clips} trips`, 'profile-stat'));
        const durMin = Math.round(profile.total_duration_seconds / 60);
        statsEl.appendChild(createTextEl('span', `${durMin} min analyzed`, 'profile-stat'));
        headerRow.appendChild(statsEl);

        container.appendChild(headerRow);

        // Risk trend sparkline
        if (profile.risk_score_trend && profile.risk_score_trend.length > 1) {
            const sparkline = document.createElement('div');
            sparkline.className = 'profile-sparkline';
            sparkline.appendChild(createTextEl('div', 'Risk Trend', 'profile-section-label'));

            const bars = document.createElement('div');
            bars.className = 'sparkline-bars';
            profile.risk_score_trend.forEach((val, idx) => {
                const bar = document.createElement('div');
                bar.className = 'sparkline-bar';
                const pct = Math.round(val * 100);
                bar.style.height = `${Math.max(pct, 5)}%`;
                bar.style.background = riskColor(pct);
                bar.title = `Trip ${idx + 1}: ${pct}%`;
                bars.appendChild(bar);
            });
            sparkline.appendChild(bars);
            container.appendChild(sparkline);
        }

        // Patterns / Strengths / Improvements
        const sections = [
            { key: 'recurring_patterns', label: 'Recurring Patterns', cls: 'pattern' },
            { key: 'strengths', label: 'Strengths', cls: 'strength' },
            { key: 'improvement_areas', label: 'Areas for Improvement', cls: 'improvement' },
        ];

        sections.forEach(sec => {
            const items = profile[sec.key];
            if (!items || !items.length) return;

            const block = document.createElement('div');
            block.className = `profile-section profile-${sec.cls}`;
            block.appendChild(createTextEl('div', sec.label, 'profile-section-label'));

            const list = document.createElement('ul');
            list.className = 'profile-list';
            items.forEach(item => {
                const li = document.createElement('li');
                li.textContent = item;
                list.appendChild(li);
            });
            block.appendChild(list);
            container.appendChild(block);
        });
    } catch (e) {
        // Profile not available — that's fine
    }
}

function showReportList() {
    document.getElementById('report-view').style.display = 'none';
    document.getElementById('report-selector').style.display = 'block';
}

// --- Single Report ---
async function loadReport(reportName) {
    const selector = document.getElementById('report-selector');
    const reportView = document.getElementById('report-view');

    try {
        const resp = await fetch(`/api/reports/${encodeURIComponent(reportName)}`);
        if (!resp.ok) throw new Error('Report not found');

        currentReport = await resp.json();
        currentReportName = reportName;

        selector.style.display = 'none';
        reportView.style.display = 'block';

        // Only show back button when there are multiple reports
        const backNav = document.querySelector('.back-nav');
        if (backNav) backNav.style.display = selector.dataset.hasMultiple ? 'block' : 'none';

        renderReport(currentReport);
    } catch (e) {
        console.error('Failed to load report:', e);
    }
}

function renderReport(report) {
    // --- Coaching Scorecard Hero ---
    const score = Math.round(report.overall_risk_score * 100);
    const color = riskColor(score);

    // Risk gauge with conic-gradient animation
    const circle = document.getElementById('score-circle');
    const scoreValue = document.getElementById('score-value');
    const scoreLabel = document.getElementById('score-label');
    scoreValue.textContent = score;
    scoreValue.style.color = color;
    circle.style.borderColor = color;

    // Animated conic-gradient fill
    const fillDeg = (score / 100) * 360;
    circle.style.background = `conic-gradient(${color} 0deg, ${color} ${fillDeg}deg, transparent ${fillDeg}deg, transparent 360deg)`;

    // Risk label text
    scoreLabel.textContent = score < 30 ? 'Low Risk' : score < 60 ? 'Moderate' : score < 80 ? 'High Risk' : 'Critical';
    scoreLabel.style.color = color;

    // Coaching headline
    const headline = document.getElementById('coaching-headline');
    headline.textContent = generateCoachingHeadline(report);

    // Trip context badges (Tesla vehicle data)
    renderTripContext(report.tesla_context);

    // Summary
    document.getElementById('summary').textContent = report.summary;

    // Evidence interpretation
    const interpEl = document.getElementById('evidence-interpretation');
    if (report.evidence_interpretation) {
        interpEl.textContent = report.evidence_interpretation;
        interpEl.style.display = 'block';
    } else {
        interpEl.style.display = 'none';
    }

    // Meta
    const meta = document.getElementById('meta');
    meta.textContent = '';
    const parts = [
        `Video: ${report.video_path}`,
        `Duration: ${Number(report.duration_seconds || 0).toFixed(1)}s`,
        `Model: ${report.model_used}`,
    ];
    if (report.processing_time_seconds) {
        parts.push(`Processed in: ${report.processing_time_seconds.toFixed(1)}s`);
    }
    meta.textContent = parts.join(' | ');

    // Mini stats (right column)
    renderMiniStats(report);

    // Positive observations
    renderPositives(report.positive_observations);

    // Timeline
    renderTimeline(report);

    // Incidents
    renderIncidents(report.incidents);

    // Keyframes
    loadKeyframes();

    // Counterfactuals
    if (report.counterfactuals && report.counterfactuals.length > 0) {
        renderCounterfactuals(report.counterfactuals);
    } else {
        document.getElementById('counterfactuals-section').style.display = 'none';
    }

    // Evidence summary
    renderEvidenceStats(report.evidence_summary);
}

function generateCoachingHeadline(report) {
    const incidents = report.incidents || [];
    if (!incidents.length) return 'Clean trip — no safety concerns detected.';

    // Find most common evidence type
    const refCounts = {};
    incidents.forEach(inc => {
        (inc.evidence_refs || []).forEach(ref => {
            refCounts[ref] = (refCounts[ref] || 0) + 1;
        });
    });

    let dominant = '';
    let maxCount = 0;
    for (const [ref, count] of Object.entries(refCounts)) {
        if (count > maxCount) {
            dominant = ref;
            maxCount = count;
        }
    }

    const topicMap = {
        'proximity_alerts': 'Following Distance',
        'proximity': 'Following Distance',
        'motion_events': 'Vehicle Control',
        'lane_departures': 'Lane Discipline',
        'lane_metrics': 'Lane Discipline',
        'traffic_controls': 'Traffic Compliance',
    };

    const topic = topicMap[dominant] || 'Driving Safety';
    const highSev = incidents.filter(i => i.severity === 'high' || i.severity === 'critical').length;

    if (highSev > 0) {
        return `Focus area: ${topic} — ${highSev} high-severity event${highSev > 1 ? 's' : ''} detected.`;
    }
    return `Primary focus: ${topic} — ${incidents.length} event${incidents.length > 1 ? 's' : ''} to review.`;
}

function renderTripContext(teslaContext) {
    const container = document.getElementById('trip-context');
    container.replaceChildren();

    if (!teslaContext) {
        container.style.display = 'none';
        return;
    }

    container.style.display = 'flex';

    // Location badge
    if (teslaContext.city) {
        const badge = document.createElement('div');
        badge.className = 'context-badge location';
        const icon = createTextEl('span', '\u{1F4CD}', 'badge-icon');
        const locParts = [];
        if (teslaContext.street) locParts.push(teslaContext.street);
        locParts.push(teslaContext.city);
        const text = createTextEl('span', locParts.join(', '));
        badge.appendChild(icon);
        badge.appendChild(text);
        if (teslaContext.latitude != null && teslaContext.longitude != null) {
            badge.title = `${teslaContext.latitude.toFixed(4)}\u00B0N, ${Math.abs(teslaContext.longitude).toFixed(4)}\u00B0W`;
        }
        container.appendChild(badge);
    }

    // Time badge
    if (teslaContext.time_of_day && teslaContext.day_of_week) {
        const badge = document.createElement('div');
        badge.className = 'context-badge time';
        const icon = createTextEl('span', '\u{1F552}', 'badge-icon');
        const timeLabel = teslaContext.time_of_day.replace(/_/g, ' ');
        const text = createTextEl('span', `${teslaContext.day_of_week} \u2022 ${timeLabel}`);
        badge.appendChild(icon);
        badge.appendChild(text);
        if (teslaContext.event_timestamp) {
            badge.title = teslaContext.event_timestamp;
        }
        container.appendChild(badge);
    }

    // Trigger badge
    if (teslaContext.trigger_reason) {
        const badge = document.createElement('div');
        const isSafety = teslaContext.is_sentry_event;
        badge.className = `context-badge trigger ${isSafety ? 'safety' : 'clean'}`;
        const icon = createTextEl('span', isSafety ? '\u26A0' : '\u2714', 'badge-icon');
        let label = teslaContext.trigger_reason;
        if (teslaContext.trigger_accel != null) {
            label += ` (${teslaContext.trigger_accel.toFixed(2)}g)`;
        }
        const text = createTextEl('span', label);
        badge.appendChild(icon);
        badge.appendChild(text);
        container.appendChild(badge);
    }

    // Cameras badge
    if (teslaContext.cameras_available && teslaContext.cameras_available.length > 0) {
        const badge = document.createElement('div');
        badge.className = 'context-badge cameras';
        const icon = createTextEl('span', '\u{1F3A5}', 'badge-icon');
        const text = createTextEl('span', `${teslaContext.cameras_available.length} cameras`);
        badge.appendChild(icon);
        badge.appendChild(text);
        badge.title = teslaContext.cameras_available.join(', ');
        container.appendChild(badge);
    }
}

function renderMiniStats(report) {
    const container = document.getElementById('mini-stats');
    container.replaceChildren();

    const incidents = report.incidents || [];
    const stats = [
        { label: 'Incidents', value: incidents.length },
        { label: 'Duration', value: `${Math.round(report.duration_seconds)}s` },
    ];

    // Find closest call (highest risk incident)
    if (incidents.length > 0) {
        const closest = incidents.reduce((a, b) => a.risk_score > b.risk_score ? a : b);
        stats.push({ label: 'Closest Call', value: `${Math.round(closest.risk_score * 100)}%` });
    }

    stats.forEach(s => {
        const card = document.createElement('div');
        card.className = 'mini-stat';
        card.appendChild(createTextEl('div', String(s.value), 'mini-stat-value'));
        card.appendChild(createTextEl('div', s.label, 'mini-stat-label'));
        container.appendChild(card);
    });
}

function renderPositives(positives) {
    const section = document.getElementById('positives-section');
    const container = document.getElementById('positives-list');

    if (!positives || !positives.length) {
        section.style.display = 'none';
        return;
    }

    section.style.display = 'block';
    container.replaceChildren();

    positives.forEach(pos => {
        const card = document.createElement('div');
        card.className = 'positive-card';

        const header = document.createElement('div');
        header.className = 'positive-header';
        header.appendChild(createTextEl('span', '\u2713', 'positive-check'));
        header.appendChild(createTextEl('span', pos.title, 'positive-title'));
        if (pos.timestamp_range) {
            header.appendChild(createTextEl('span', pos.timestamp_range, 'positive-time'));
        }
        card.appendChild(header);

        card.appendChild(createTextEl('p', pos.description, 'positive-desc'));

        if (pos.evidence_refs && pos.evidence_refs.length) {
            const evDiv = document.createElement('div');
            evDiv.className = 'incident-evidence';
            pos.evidence_refs.forEach(ref => {
                evDiv.appendChild(createTextEl('span', ref, 'evidence-tag'));
            });
            card.appendChild(evDiv);
        }

        container.appendChild(card);
    });
}

function renderTimeline(report) {
    const section = document.getElementById('timeline-section');
    const container = document.getElementById('timeline-container');
    const incidents = report.incidents || [];

    if (!incidents.length || !report.duration_seconds) {
        section.style.display = 'none';
        return;
    }

    section.style.display = 'block';
    container.replaceChildren();

    const duration = report.duration_seconds;

    // Time labels
    const labels = document.createElement('div');
    labels.className = 'timeline-labels';
    labels.appendChild(createTextEl('span', '0:00'));
    labels.appendChild(createTextEl('span', formatTime(duration / 2)));
    labels.appendChild(createTextEl('span', formatTime(duration)));
    container.appendChild(labels);

    // Bar
    const bar = document.createElement('div');
    bar.className = 'timeline-bar';

    // Incident segments
    incidents.forEach((inc, idx) => {
        const startPct = (inc.timestamp_start / duration) * 100;
        const endPct = (inc.timestamp_end / duration) * 100;
        const widthPct = Math.max(endPct - startPct, 1); // min 1% visible

        const seg = document.createElement('div');
        seg.className = `timeline-segment severity-bg-${inc.severity}`;
        seg.style.left = `${startPct}%`;
        seg.style.width = `${widthPct}%`;
        seg.title = `${inc.id}: ${inc.title} (${inc.severity})`;
        seg.addEventListener('click', (e) => {
            e.stopPropagation();
            // Scroll to and expand incident card
            const cards = document.querySelectorAll('.incident-card');
            if (cards[idx]) {
                cards[idx].classList.add('expanded');
                cards[idx].scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        });

        // Tooltip
        const tooltip = document.createElement('div');
        tooltip.className = 'timeline-tooltip';
        tooltip.appendChild(createTextEl('div', `${inc.id}: ${inc.title}`, 'tooltip-title'));
        tooltip.appendChild(createTextEl('div', `${formatTime(inc.timestamp_start)} — ${inc.severity}`, 'tooltip-detail'));
        seg.appendChild(tooltip);

        bar.appendChild(seg);
    });

    // Keyframe dots
    currentKeyframes.forEach(kf => {
        if (kf.timestamp != null) {
            const dot = document.createElement('div');
            dot.className = 'timeline-keyframe-dot';
            dot.style.left = `${(kf.timestamp / duration) * 100}%`;
            dot.title = `Keyframe: ${formatTime(kf.timestamp)}`;
            bar.appendChild(dot);
        }
    });

    container.appendChild(bar);
}

function renderIncidents(incidents) {
    const container = document.getElementById('incident-list');
    const countEl = document.getElementById('incident-count');
    countEl.textContent = incidents.length;
    container.replaceChildren();

    if (!incidents.length) {
        container.appendChild(createTextEl('p', 'No incidents detected.'));
        return;
    }

    incidents.forEach(inc => {
        const card = document.createElement('div');
        card.className = 'incident-card';
        card.addEventListener('click', () => card.classList.toggle('expanded'));

        // Header
        const header = document.createElement('div');
        header.className = 'incident-header';
        const titleWrap = document.createElement('div');
        titleWrap.className = 'incident-title-wrap';
        titleWrap.appendChild(createTextEl('span', '\u25B6', 'expand-chevron'));
        titleWrap.appendChild(createTextEl('span', `${inc.id}: ${inc.title}`, 'incident-title'));
        header.appendChild(titleWrap);
        header.appendChild(createTextEl('span', inc.severity, `severity-badge severity-${inc.severity}`));
        card.appendChild(header);

        // Time + risk
        const time = createTextEl('div', `${formatTime(inc.timestamp_start)} \u2014 ${formatTime(inc.timestamp_end)} | Risk: ${Math.round(inc.risk_score * 100)}%`, 'incident-time');
        card.appendChild(time);

        // Description
        card.appendChild(createTextEl('div', inc.description, 'incident-desc'));

        // Evidence refs
        if (inc.evidence_refs && inc.evidence_refs.length) {
            const evDiv = document.createElement('div');
            evDiv.className = 'incident-evidence';
            inc.evidence_refs.forEach(ref => {
                evDiv.appendChild(createTextEl('span', ref, 'evidence-tag'));
            });
            card.appendChild(evDiv);
        }

        // Linked keyframes (expandable)
        const kfContainer = document.createElement('div');
        kfContainer.className = 'incident-keyframes';
        card.appendChild(kfContainer);
        // Populated after keyframes load
        card.dataset.tsStart = inc.timestamp_start;
        card.dataset.tsEnd = inc.timestamp_end;

        // Reasoning (expandable)
        if (inc.reasoning) {
            const reasoning = document.createElement('div');
            reasoning.className = 'incident-reasoning';
            const label = createTextEl('strong', 'Reasoning:');
            reasoning.appendChild(label);
            reasoning.appendChild(document.createElement('br'));
            reasoning.appendChild(document.createTextNode(inc.reasoning));
            card.appendChild(reasoning);
        }

        // Physics (expandable)
        if (inc.physics) {
            const physicsDiv = document.createElement('div');
            physicsDiv.className = 'incident-physics';
            physicsDiv.appendChild(createTextEl('strong', 'Physics:'));
            const ul = document.createElement('ul');
            const physicsLabels = {
                estimated_speed_kph: 'Estimated Speed',
                stopping_distance_m: 'Stopping Distance',
                reaction_time_s: 'Reaction Time',
                following_distance_s: 'Following Distance',
            };
            Object.entries(inc.physics).forEach(([key, value]) => {
                if (value != null) {
                    const units = key.endsWith('_kph') ? ' km/h' : key.endsWith('_m') ? ' m' : key.endsWith('_s') ? ' s' : '';
                    const label = physicsLabels[key] || key;
                    const li = document.createElement('li');
                    li.textContent = `${label}: ${value}${units}`;
                    ul.appendChild(li);
                }
            });
            if (ul.children.length > 0) {
                physicsDiv.appendChild(ul);
                card.appendChild(physicsDiv);
            }
        }

        // Recommendations (expandable)
        if (inc.recommendations && inc.recommendations.length) {
            const recDiv = document.createElement('div');
            recDiv.className = 'incident-recommendations';
            const ul = document.createElement('ul');
            inc.recommendations.forEach(r => {
                const li = document.createElement('li');
                li.textContent = r;
                ul.appendChild(li);
            });
            recDiv.appendChild(ul);
            card.appendChild(recDiv);
        }

        container.appendChild(card);
    });
}

async function loadKeyframes() {
    const grid = document.getElementById('keyframe-grid');
    grid.replaceChildren();
    currentKeyframes = [];

    if (!currentReportName) return;

    try {
        const resp = await fetch(`/api/reports/${encodeURIComponent(currentReportName)}/keyframes`);
        if (!resp.ok) throw new Error('Failed to load keyframes');
        const keyframes = await resp.json();
        currentKeyframes = keyframes;

        if (!keyframes.length) {
            grid.appendChild(createTextEl('p', 'No keyframes available.'));
            return;
        }

        keyframes.forEach((kf, idx) => {
            const card = document.createElement('div');
            card.className = 'keyframe-card';
            card.dataset.timestamp = kf.timestamp != null ? kf.timestamp : '';
            card.dataset.index = idx;

            const filename = typeof kf === 'string' ? kf : kf.filename;
            const imgSrc = `/api/reports/${encodeURIComponent(currentReportName)}/keyframes/${encodeURIComponent(filename)}`;

            const img = document.createElement('img');
            img.src = imgSrc;
            img.alt = filename;
            img.loading = 'lazy';
            card.appendChild(img);

            // Click to open lightbox
            card.addEventListener('click', () => openLightbox(idx));

            const info = document.createElement('div');
            info.className = 'keyframe-info';

            if (kf.timestamp != null) {
                info.appendChild(createTextEl('div', formatTime(kf.timestamp), 'keyframe-time'));
            }
            if (kf.reason && kf.reason !== 'periodic sample') {
                info.appendChild(createTextEl('div', kf.reason, 'keyframe-reason'));
            }
            if (!kf.timestamp && !kf.reason) {
                info.appendChild(createTextEl('div', filename, 'keyframe-time'));
            }
            card.appendChild(info);

            grid.appendChild(card);
        });

        // Link keyframes to incident cards
        linkKeyframesToIncidents();

        // Update timeline with keyframe dots
        if (currentReport) renderTimeline(currentReport);

    } catch (e) {
        grid.appendChild(createTextEl('p', 'Could not load keyframes.'));
    }
}

function linkKeyframesToIncidents() {
    const incidentCards = document.querySelectorAll('.incident-card');
    incidentCards.forEach(card => {
        const tsStart = parseFloat(card.dataset.tsStart);
        const tsEnd = parseFloat(card.dataset.tsEnd);
        if (isNaN(tsStart) || isNaN(tsEnd)) return;

        const kfContainer = card.querySelector('.incident-keyframes');
        if (!kfContainer) return;
        kfContainer.replaceChildren();

        // Find keyframes within the incident time range (with 0.5s buffer)
        const matchingKfs = currentKeyframes.filter(kf =>
            kf.timestamp != null &&
            kf.timestamp >= tsStart - 0.5 &&
            kf.timestamp <= tsEnd + 0.5
        );

        if (!matchingKfs.length) return;

        kfContainer.appendChild(createTextEl('div', 'Evidence:', 'incident-kf-label'));

        const thumbRow = document.createElement('div');
        thumbRow.className = 'incident-kf-thumbs';

        matchingKfs.forEach(kf => {
            const filename = typeof kf === 'string' ? kf : kf.filename;
            const thumb = document.createElement('img');
            thumb.className = 'incident-keyframe-thumb';
            thumb.src = `/api/reports/${encodeURIComponent(currentReportName)}/keyframes/${encodeURIComponent(filename)}`;
            thumb.alt = `Keyframe at ${formatTime(kf.timestamp)}`;
            thumb.loading = 'lazy';

            // Click scrolls to keyframe in gallery and highlights it
            thumb.addEventListener('click', (e) => {
                e.stopPropagation();
                const kfCards = document.querySelectorAll('.keyframe-card');
                kfCards.forEach(c => c.classList.remove('highlighted'));
                const target = Array.from(kfCards).find(c =>
                    c.dataset.timestamp === String(kf.timestamp)
                );
                if (target) {
                    target.classList.add('highlighted');
                    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    setTimeout(() => target.classList.remove('highlighted'), 3000);
                }
            });

            thumbRow.appendChild(thumb);
        });

        kfContainer.appendChild(thumbRow);
    });
}

// --- Lightbox ---
function openLightbox(index) {
    lightboxIndex = index;
    const lb = document.getElementById('lightbox');
    lb.style.display = 'flex';
    updateLightbox();
}

function closeLightbox() {
    document.getElementById('lightbox').style.display = 'none';
}

function navigateLightbox(direction) {
    if (!currentKeyframes.length) return;
    lightboxIndex = (lightboxIndex + direction + currentKeyframes.length) % currentKeyframes.length;
    updateLightbox();
}

function updateLightbox() {
    const kf = currentKeyframes[lightboxIndex];
    if (!kf) return;

    const filename = typeof kf === 'string' ? kf : kf.filename;
    const img = document.getElementById('lightbox-img');
    img.src = `/api/reports/${encodeURIComponent(currentReportName)}/keyframes/${encodeURIComponent(filename)}`;
    img.alt = filename;

    const info = document.getElementById('lightbox-info');
    info.replaceChildren();

    const parts = [];
    if (kf.timestamp != null) parts.push(formatTime(kf.timestamp));
    if (kf.reason) parts.push(kf.reason);
    parts.push(`${lightboxIndex + 1} / ${currentKeyframes.length}`);
    info.textContent = parts.join(' \u2014 ');
}

function renderCounterfactuals(counterfactuals) {
    const section = document.getElementById('counterfactuals-section');
    const container = document.getElementById('counterfactual-list');
    section.style.display = 'block';
    container.replaceChildren();

    counterfactuals.forEach(cf => {
        const card = document.createElement('div');
        card.className = 'counterfactual-card';

        card.appendChild(createTextEl('div', `${cf.incident_id}: ${cf.scenario}`, 'cf-scenario'));

        const reductionPct = Math.round(cf.risk_reduction * 100);
        card.appendChild(createTextEl('div', `\u2193 ${reductionPct}% risk reduction`, 'cf-reduction'));

        const bar = document.createElement('div');
        bar.className = 'cf-reduction-bar';
        bar.style.width = `${reductionPct}%`;
        card.appendChild(bar);

        const outcome = createTextEl('p', cf.outcome);
        outcome.style.marginTop = '0.75rem';
        outcome.style.color = 'var(--text-muted)';
        outcome.style.fontSize = '0.9rem';
        card.appendChild(outcome);

        container.appendChild(card);
    });
}

function renderEvidenceStats(stats) {
    const container = document.getElementById('evidence-stats');
    container.replaceChildren();

    const labels = {
        total_objects: 'Objects Detected',
        motion_events: 'Motion Events',
        lane_departures: 'Lane Departures',
        proximity_alerts: 'Proximity Alerts',
        traffic_controls: 'Traffic Controls',
        audio_segments: 'Audio Segments',
        keyframes: 'Keyframes',
    };

    Object.entries(stats).forEach(([key, value]) => {
        const card = document.createElement('div');
        card.className = 'stat-card';
        card.appendChild(createTextEl('div', value, 'stat-value'));
        card.appendChild(createTextEl('div', labels[key] || key, 'stat-label'));
        container.appendChild(card);
    });
}

// --- Helpers ---
function riskClass(score) {
    return score < 30 ? 'low' : score < 60 ? 'medium' : score < 80 ? 'high' : 'critical';
}

function riskColor(score) {
    if (score < 30) return 'var(--risk-low)';
    if (score < 60) return 'var(--risk-medium)';
    if (score < 80) return 'var(--risk-high)';
    return 'var(--risk-critical)';
}

function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = (seconds % 60).toFixed(2);
    return `${String(m).padStart(2, '0')}:${s.padStart(5, '0')}`;
}

async function downloadJSON() {
    if (!currentReportName) return;
    try {
        const resp = await fetch(`/api/reports/${encodeURIComponent(currentReportName)}`);
        if (!resp.ok) throw new Error('Failed to fetch report');
        const data = await resp.json();
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        downloadBlob(blob, `roadsense_${currentReportName}.json`);
    } catch (e) {
        console.error('Download JSON failed:', e);
    }
}

async function downloadMarkdown() {
    if (!currentReportName) return;
    try {
        const resp = await fetch(`/api/reports/${encodeURIComponent(currentReportName)}/markdown`);
        if (!resp.ok) throw new Error('Failed to fetch markdown');
        const data = await resp.json();
        const blob = new Blob([data.markdown], { type: 'text/markdown' });
        downloadBlob(blob, `roadsense_${currentReportName}.md`);
    } catch (e) {
        console.error('Download Markdown failed:', e);
    }
}

function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 200);
}
