"""self-contained HTML view for GET /dashboard (inline CSS and JS, no external assets)."""

from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>hc serve dashboard</title>
<style>
:root {
  --bg: #f4f6f9;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --border: #dde3ec;
  --border-soft: #edf1f6;
  --ink: #141c27;
  --muted: #526173;
  --faint: #7b8a9e;
  --teal: #0d7a6f;
  --teal-bg: #e6f5f3;
  --indigo: #2b4c9b;
  --indigo-bg: #eaf0ff;
  --amber: #9a5b00;
  --amber-bg: #fef4e0;
  --crimson: #9f1c1c;
  --crimson-bg: #fdecec;
  --neutral-bg: #eef2f7;
  --radius: 8px;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 1380px; margin: 0 auto; padding: 1rem 1.25rem 2.5rem; }
header.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 20;
}
.topbar-inner {
  max-width: 1380px;
  margin: 0 auto;
  padding: 0.75rem 1.25rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.brand { display: flex; align-items: baseline; gap: 0.65rem; flex-wrap: wrap; }
.brand h1 { font-size: 1.15rem; margin: 0; letter-spacing: -0.01em; }
.brand .sub { color: var(--muted); font-size: 0.82rem; }
.controls { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; font-size: 0.82rem; }
.live-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  background: var(--teal-bg);
  color: var(--teal);
  font-weight: 600;
}
.live-badge.paused { background: var(--neutral-bg); color: var(--muted); }
.live-badge.err { background: var(--amber-bg); color: var(--amber); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; }
button.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  border-radius: 6px;
  padding: 0.3rem 0.65rem;
  font-size: 0.8rem;
  font-weight: 500;
  cursor: pointer;
}
button.btn:hover { background: var(--surface-alt); border-color: #c2ccd9; }
button.btn:focus-visible, select:focus-visible, summary:focus-visible {
  outline: 2px solid var(--indigo);
  outline-offset: 2px;
}
.banner {
  margin: 0.75rem 0 0;
  padding: 0.55rem 0.85rem;
  border-radius: var(--radius);
  border: 1px solid #f0c987;
  background: var(--amber-bg);
  color: var(--amber);
  font-size: 0.84rem;
  display: none;
}
.banner.show { display: block; }

.ops-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 0.65rem;
  margin: 0.9rem 0 1rem;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.65rem 0.85rem;
}
.kpi .label {
  font-size: 0.73rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.25rem;
}
.kpi .val {
  font-size: 1.25rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  margin-top: 0.2rem;
}
.kpi .hint { font-size: 0.75rem; color: var(--faint); margin-top: 0.15rem; }

section.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.95rem 1.05rem;
  margin-bottom: 1rem;
}
.panel-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.7rem;
}
.panel-head h2 { font-size: 1rem; margin: 0; letter-spacing: -0.01em; }
.panel-head .meta { font-size: 0.8rem; color: var(--muted); }
h3 { font-size: 0.88rem; margin: 1rem 0 0.45rem; color: var(--muted); font-weight: 600; }

.pill {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.12rem 0.48rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  background: var(--neutral-bg);
  color: var(--ink);
  white-space: nowrap;
}
.pill-teal { background: var(--teal-bg); color: var(--teal); }
.pill-indigo { background: var(--indigo-bg); color: var(--indigo); }
.pill-amber { background: var(--amber-bg); color: var(--amber); }
.pill-crimson { background: var(--crimson-bg); color: var(--crimson); }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); font-size: 0.83rem; }
.empty {
  padding: 0.85rem 1rem;
  border: 1px dashed var(--border);
  border-radius: 6px;
  background: var(--surface-alt);
  color: var(--muted);
  font-size: 0.84rem;
}

/* Resource gauges */
.gauge-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 0.65rem;
}
.gauge {
  border: 1px solid var(--border-soft);
  border-radius: 6px;
  padding: 0.65rem 0.75rem;
  background: var(--surface-alt);
}
.gauge-top {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.4rem;
  font-size: 0.82rem;
}
.gauge-name { font-weight: 600; color: var(--ink); }
.gauge-val { font-family: var(--mono); font-variant-numeric: tabular-nums; font-weight: 600; }
.bar-track {
  height: 7px;
  border-radius: 999px;
  background: #e4e9f0;
  overflow: hidden;
  margin: 0.45rem 0 0.3rem;
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--teal);
  transition: width 0.25s ease;
}
.bar-fill.amber { background: #d48a00; }
.bar-fill.crimson { background: #c53030; }
.bar-fill.na { background: #cbd5e1; }
.gauge-sub { font-size: 0.75rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.bottleneck-bar {
  margin-top: 0.7rem;
  padding: 0.5rem 0.75rem;
  border-radius: 6px;
  background: var(--surface-alt);
  border: 1px solid var(--border-soft);
  font-size: 0.82rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

/* Active runs */
.active-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 0.65rem;
  margin-bottom: 0.85rem;
}
.active-card {
  border: 1px solid #c9d8f8;
  background: #f6f9ff;
  border-radius: 6px;
  padding: 0.65rem 0.8rem;
}
.active-head { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; }
.active-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  font-size: 0.77rem;
  color: var(--muted);
  margin-top: 0.35rem;
}
.active-stage { font-size: 0.76rem; color: var(--indigo); margin-top: 0.35rem; }

/* Filters & tables */
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.55rem;
}
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.seg button {
  appearance: none;
  border: 0;
  border-right: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  padding: 0.28rem 0.65rem;
  font-size: 0.78rem;
  font-weight: 500;
  cursor: pointer;
}
.seg button:last-child { border-right: 0; }
.seg button.active { background: var(--indigo); color: #ffffff; }
select.ctl {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  border-radius: 6px;
  padding: 0.28rem 0.55rem;
  font-size: 0.8rem;
}
.table-wrap { width: 100%; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.82rem; }
th, td {
  text-align: left;
  padding: 0.42rem 0.55rem;
  border-bottom: 1px solid var(--border-soft);
  vertical-align: top;
}
th {
  background: var(--surface-alt);
  color: var(--muted);
  font-weight: 600;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  white-space: nowrap;
}
tbody tr:hover { background: #fafcff; }
.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.mini-bar {
  display: inline-block;
  width: 44px;
  height: 5px;
  border-radius: 999px;
  background: #e4e9f0;
  vertical-align: middle;
  margin-left: 0.35rem;
  overflow: hidden;
}
.mini-bar > span { display: block; height: 100%; background: var(--teal); }
.mini-bar > span.amber { background: #d48a00; }
.chip-list { display: flex; flex-wrap: wrap; gap: 0.3rem; }
.chip {
  display: inline-block;
  padding: 0.1rem 0.4rem;
  border-radius: 4px;
  background: var(--surface-alt);
  border: 1px solid var(--border-soft);
  font-size: 0.74rem;
  font-family: var(--mono);
}

/* Classifier cards */
.clf-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 0.75rem;
}
.clf-card {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.75rem 0.85rem;
  background: var(--surface-alt);
}
.clf-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.4rem;
  margin-bottom: 0.4rem;
}
.clf-name { font-weight: 700; font-size: 0.95rem; }
.clf-meta { font-size: 0.78rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.55rem; }
details.rationale { margin-top: 0.45rem; font-size: 0.78rem; color: var(--muted); }
details.rationale summary { cursor: pointer; font-weight: 500; color: var(--indigo); }
details.rationale ul { margin: 0.35rem 0 0; padding-left: 1.15rem; }

/* Contract-ready two-column grid */
.split-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 1rem;
  margin-bottom: 1rem;
}
.split-grid > section.panel { margin-bottom: 0; }
.contract-note {
  margin-top: 0.65rem;
  padding: 0.6rem 0.75rem;
  border-radius: 6px;
  background: var(--surface-alt);
  border: 1px dashed var(--border);
  font-size: 0.79rem;
  color: var(--muted);
}
.contract-note code {
  font-family: var(--mono);
  font-size: 0.75rem;
  background: var(--neutral-bg);
  padding: 0.05rem 0.3rem;
  border-radius: 3px;
}

footer.foot {
  margin-top: 0.5rem;
  font-size: 0.76rem;
  color: var(--faint);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem;
}

@media (max-width: 720px) {
  .wrap { padding: 0.75rem; }
  .topbar-inner { padding: 0.65rem 0.75rem; }
  .clf-grid, .split-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1>hc serve</h1>
      <span class="sub">Read-only training &amp; operations dashboard</span>
    </div>
    <div class="controls">
      <span class="live-badge" id="poll-badge" aria-live="polite"><span class="dot"></span><span id="poll-label">Connecting</span></span>
      <span class="muted" id="status">loading...</span>
      <button type="button" class="btn" id="btn-pause" aria-pressed="false">Pause</button>
      <button type="button" class="btn" id="btn-refresh">Refresh</button>
    </div>
  </div>
</header>

<main class="wrap">
  <div class="banner" id="poll-error" role="status" aria-live="polite"></div>

  <div class="ops-strip" id="ops-strip" aria-label="Service overview">
    <div class="kpi" title="Installed hybrid-classifier package version">
      <div class="label">Version</div>
      <div class="val mono" id="kpi-version">&mdash;</div>
      <div class="hint" id="kpi-uptime">Uptime &mdash;</div>
    </div>
    <div class="kpi" title="Warm classifiers currently loaded in memory out of configured classifiers">
      <div class="label">Classifiers</div>
      <div class="val mono" id="kpi-warm">&mdash;</div>
      <div class="hint" id="kpi-warm-sub">Warm / total</div>
    </div>
    <div class="kpi" title="Currently running train, loop, or search jobs">
      <div class="label">Active Runs</div>
      <div class="val mono" id="kpi-active">&mdash;</div>
      <div class="hint" id="kpi-active-sub">Recent recorded: &mdash;</div>
    </div>
    <div class="kpi" title="Predictions served by this daemon since startup">
      <div class="label">Predictions</div>
      <div class="val mono" id="kpi-preds">&mdash;</div>
      <div class="hint" id="kpi-preds-sub">Local resolved: &mdash;</div>
    </div>
    <div class="kpi" title="Current host resource bottleneck diagnosed by ResourceMonitor">
      <div class="label">Bottleneck</div>
      <div class="val" id="kpi-bottleneck">&mdash;</div>
      <div class="hint" id="kpi-bottleneck-sub">ResourceMonitor status</div>
    </div>
  </div>

  <section class="panel" id="sec-resources" aria-labelledby="h-resources">
    <div class="panel-head">
      <h2 id="h-resources">ResourceMonitor Gauges</h2>
      <span class="meta" id="res-meta">Stage: &mdash; &middot; Classifier: &mdash;</span>
    </div>
    <div class="gauge-grid" id="gauge-grid"></div>
    <div class="bottleneck-bar" id="bottleneck-bar"></div>
  </section>

  <section class="panel" id="sec-runs" aria-labelledby="h-runs">
    <div class="panel-head">
      <h2 id="h-runs">Training, Loop &amp; Search Runs</h2>
      <span class="meta" id="runs-meta">Sources: &mdash;</span>
    </div>
    <div id="active-runs"></div>
    <div class="filter-bar">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;">
        <div class="seg" role="group" aria-label="Filter runs by kind" id="kind-filters">
          <button type="button" data-kind="all" class="active">All</button>
          <button type="button" data-kind="train">train</button>
          <button type="button" data-kind="loop">loop</button>
          <button type="button" data-kind="search">search</button>
        </div>
        <label class="muted" for="clf-filter">Classifier:</label>
        <select id="clf-filter" class="ctl"><option value="all">All classifiers</option></select>
      </div>
      <span class="muted" id="runs-count">0 runs</span>
    </div>
    <div class="table-wrap">
      <table id="runs">
        <thead>
          <tr>
            <th>Status</th>
            <th>Kind</th>
            <th>Classifier</th>
            <th>Decision / Versions</th>
            <th>Metrics / Best Recipe</th>
            <th>Duration</th>
            <th>Bottleneck</th>
            <th>Finished</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="panel" id="sec-gray-judge" aria-labelledby="h-gray-judge">
    <div class="panel-head">
      <h2 id="h-gray-judge">Gray-Zone &amp; Judge Savings</h2>
      <span class="meta" id="pred-total">Served predictions: &mdash;</span>
    </div>
    <div class="ops-strip" id="savings-strip" style="margin-top:0;"></div>
    <h3>Per-Classifier &amp; Profile Routing</h3>
    <div class="table-wrap">
      <table id="predictions">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>Profile</th>
            <th>Preset</th>
            <th class="num" title="Total profile decisions evaluated">Decisions</th>
            <th class="num" title="Decisions falling between low and high thresholds">Gray Zone</th>
            <th class="num" title="Share of decisions in the gray zone">Gray Rate</th>
            <th class="num" title="Decisions escalated to the Judge">Escalated</th>
            <th class="num" title="Share of decisions escalated to the Judge">Escalation Rate</th>
            <th class="num" title="Decisions resolved locally without calling the Judge">Local Saved</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <h3>Judge Budget Ledger (<span class="mono">/metrics</span>)</h3>
    <div class="table-wrap">
      <table id="budgets">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>Window</th>
            <th class="num">Spent / Cap Calls</th>
            <th class="num">Dispatched</th>
            <th class="num">Active Reserved</th>
            <th class="num">Spent / Cap Tokens</th>
            <th>Cap Check</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <h3>Recent Predictions (last 20)</h3>
    <div class="table-wrap">
      <table id="recent">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>Item</th>
            <th>Profile Decisions</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="panel" id="sec-classifiers" aria-labelledby="h-classifiers">
    <div class="panel-head">
      <h2 id="h-classifiers">Classifiers &amp; Profiles</h2>
      <span class="meta" id="clf-meta">&mdash;</span>
    </div>
    <div class="clf-grid" id="classifiers-cards"></div>
  </section>

  <div class="split-grid" id="sec-contract-gaps">
    <section class="panel" id="sec-leaderboard" aria-labelledby="h-leaderboard">
      <div class="panel-head">
        <h2 id="h-leaderboard">Recipe Leaderboard &amp; pareto Frontier</h2>
        <span class="pill pill-indigo" id="lb-badge">Best-recipe view</span>
      </div>
      <div id="leaderboard-body"></div>
    </section>

    <section class="panel" id="sec-learning-curves" aria-labelledby="h-lc">
      <div class="panel-head">
        <h2 id="h-lc">Learning-Curve Bottleneck View</h2>
        <span class="pill pill-amber">Awaiting backend route</span>
      </div>
      <div id="lc-body">
        <div class="empty">
          <strong>Not yet reported by backend.</strong> No synthetic data is shown here.
          Once exposed, this panel plots 25% / 50% / 75% / 100% label-fraction train-vs-validation curves
          and classifies data-limited vs capacity-limited bottlenecks.
        </div>
        <div class="contract-note">
          Expected route: <code>GET /api/dashboard/learning-curves</code> (or per-run <code>learning_curve[]</code>
          with <code>fraction</code>, <code>train_f1</code>, <code>val_f1</code>, <code>n_samples</code>, and
          <code>diagnosis</code>).
        </div>
      </div>
    </section>
  </div>

  <footer class="foot">
    <span>Read-only GET polling (3 s) &middot; Zero mutation endpoints</span>
    <span id="foot-sources">Endpoints: /api/dashboard/summary, /api/dashboard/runs, /api/dashboard/resources, /metrics</span>
  </footer>
</main>

<script>
(function () {
  "use strict";

  var EM = "\u2014";
  var POLL_MS = 3000;

  var state = {
    paused: false,
    kindFilter: "all",
    clfFilter: "all",
    lastSummary: null,
    lastRuns: null,
    lastResources: null,
    lastMetrics: null,
    lastUpdatedAt: null,
    inFlight: false
  };

  var BOTTLENECK_COPY = {
    none: { label: "Healthy (none)", tone: "teal", detail: "No host resource bottleneck detected." },
    gpu_vram: { label: "GPU VRAM", tone: "amber", detail: "GPU memory pressure is limiting batch size or concurrency." },
    gpu_compute: { label: "GPU Compute", tone: "amber", detail: "GPU utilization is saturated." },
    ram: { label: "System RAM", tone: "amber", detail: "Host memory usage is elevated." },
    disk: { label: "Disk Space", tone: "amber", detail: "Free disk space is running low." },
    fds: { label: "Open FDs", tone: "amber", detail: "Process file descriptor usage is near soft limit." },
    cpu: { label: "CPU Load", tone: "amber", detail: "Host CPU load is elevated relative to core count." }
  };

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function fmtNum(v, digits) {
    if (!isNum(v)) return EM;
    if (digits === undefined) return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(2);
    return v.toFixed(digits);
  }

  function fmtPct(ratioOrPct, isRatio) {
    if (!isNum(ratioOrPct)) return EM;
    var pct = isRatio ? ratioOrPct * 100 : ratioOrPct;
    return pct.toFixed(1) + "%";
  }

  function fmtUptime(sec) {
    if (!isNum(sec) || sec < 0) return EM;
    if (sec < 60) return sec.toFixed(1) + "s";
    var s = Math.floor(sec);
    var d = Math.floor(s / 86400);
    var h = Math.floor((s % 86400) / 3600);
    var m = Math.floor((s % 3600) / 60);
    var rem = s % 60;
    if (d > 0) return d + "d " + h + "h " + m + "m";
    if (h > 0) return h + "h " + m + "m " + rem + "s";
    return m + "m " + rem + "s";
  }

  function parseIsoMs(ts) {
    if (!ts || typeof ts !== "string") return null;
    var ms = Date.parse(ts);
    return Number.isFinite(ms) ? ms : null;
  }

  function fmtDuration(startIso, endIso, nowMs) {
    var s = parseIsoMs(startIso);
    if (s === null) return EM;
    var e = endIso ? parseIsoMs(endIso) : (isNum(nowMs) ? nowMs : Date.now());
    if (e === null || e < s) return EM;
    return fmtUptime((e - s) / 1000);
  }

  function fmtTime(ts) {
    if (!ts) return EM;
    var ms = parseIsoMs(ts);
    if (ms === null) return String(ts);
    var d = new Date(ms);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function bottleneckInfo(code) {
    if (!code) return { label: "not reported", tone: "neutral", detail: "ResourceMonitor has not reported a bottleneck." };
    var key = String(code).toLowerCase();
    return BOTTLENECK_COPY[key] || { label: String(code), tone: "amber", detail: "Reported bottleneck: " + String(code) };
  }

  function pillHtml(text, tone, title) {
    var cls = tone && tone !== "neutral" ? "pill pill-" + tone : "pill";
    var tAttr = title ? ' title="' + esc(title) + '"' : "";
    return '<span class="' + cls + '"' + tAttr + ">" + esc(text) + "</span>";
  }

  function statusTone(st) {
    var s = String(st || "").toLowerCase();
    if (s === "completed" || s === "promoted" || s === "ok") return "teal";
    if (s === "running") return "indigo";
    if (s === "interrupted" || s === "rejected" || s === "kept_incumbent") return "amber";
    if (s === "failed" || s === "error") return "crimson";
    return "neutral";
  }

  function meterTone(pct) {
    if (!isNum(pct)) return "na";
    if (pct >= 90) return "crimson";
    if (pct >= 70) return "amber";
    return "";
  }

  function filterRuns(recent, kindFilter, clfFilter) {
    if (!Array.isArray(recent)) return [];
    return recent.filter(function (r) {
      if (kindFilter && kindFilter !== "all" && r.kind !== kindFilter) return false;
      if (clfFilter && clfFilter !== "all" && r.classifier !== clfFilter) return false;
      return true;
    });
  }

  function renderOps(summary, runs, resources) {
    var resObj = (resources && resources.resources) || (summary && summary.resources) || null;
    var bnCode = (resources && resources.bottleneck) || (summary && summary.bottleneck) || (resObj && resObj.bottleneck) || null;
    var bn = bottleneckInfo(bnCode);

    document.getElementById("kpi-version").textContent = (summary && summary.version) ? String(summary.version) : EM;
    document.getElementById("kpi-uptime").textContent = "Uptime " + fmtUptime(summary ? summary.uptime_s : null);

    var clfs = (summary && Array.isArray(summary.classifiers)) ? summary.classifiers : [];
    var warm = clfs.filter(function (c) { return !!c.warm; }).length;
    document.getElementById("kpi-warm").textContent = summary ? (warm + " / " + clfs.length) : EM;
    document.getElementById("kpi-warm-sub").textContent = clfs.length ? (warm === clfs.length ? "All classifiers warm" : (clfs.length - warm) + " cold") : "No classifiers configured";

    var active = (runs && Array.isArray(runs.active)) ? runs.active : ((summary && summary.runs && summary.runs.active) || []);
    var recent = (runs && Array.isArray(runs.recent)) ? runs.recent : ((summary && summary.runs && summary.runs.recent) || []);
    document.getElementById("kpi-active").textContent = (runs || summary) ? String(active.length) : EM;
    document.getElementById("kpi-active-sub").textContent = "Recent recorded: " + recent.length;

    var preds = summary && summary.predictions ? summary.predictions : null;
    var totalPreds = preds && isNum(preds.total_predictions) ? preds.total_predictions : null;
    var agg = aggregatePredictions(preds);
    document.getElementById("kpi-preds").textContent = fmtNum(totalPreds, 0);
    document.getElementById("kpi-preds-sub").textContent = agg.decisions > 0
      ? ("Local resolved: " + fmtPct(agg.saved / agg.decisions, true))
      : "No profile decisions yet";

    document.getElementById("kpi-bottleneck").innerHTML = pillHtml(bn.label, bn.tone, bn.detail);
    document.getElementById("kpi-bottleneck-sub").textContent = bn.detail;
  }

  function gaugeCard(name, valText, pct, subText, tip) {
    var width = isNum(pct) ? Math.max(0, Math.min(100, pct)) : 0;
    var cls = meterTone(pct);
    return (
      '<div class="gauge" title="' + esc(tip || "") + '">' +
        '<div class="gauge-top">' +
          '<span class="gauge-name">' + esc(name) + "</span>" +
          '<span class="gauge-val">' + esc(valText) + "</span>" +
        "</div>" +
        '<div class="bar-track"><div class="bar-fill ' + cls + '" style="width:' + width.toFixed(1) + '%"></div></div>' +
        '<div class="gauge-sub">' + esc(subText) + "</div>" +
      "</div>"
    );
  }

  function renderResources(resources, summary) {
    var s = (resources && resources.resources) || (summary && summary.resources) || null;
    var bnCode = (resources && resources.bottleneck) || (summary && summary.bottleneck) || (s && s.bottleneck) || null;
    var bn = bottleneckInfo(bnCode);

    var stage = s && s.stage ? s.stage : EM;
    var clf = s && s.classifier ? s.classifier : "all";
    document.getElementById("res-meta").textContent = "Stage: " + stage + " \u00b7 Classifier: " + clf;

    var grid = document.getElementById("gauge-grid");
    if (!s) {
      grid.innerHTML = '<div class="empty">Resource snapshot not reported yet.</div>';
      document.getElementById("bottleneck-bar").innerHTML = "";
      return;
    }

    var ramPct = (isNum(s.ram_used_mb) && isNum(s.ram_total_mb) && s.ram_total_mb > 0)
      ? (s.ram_used_mb / s.ram_total_mb) * 100 : null;
    var fdPct = (isNum(s.open_fds) && isNum(s.fd_limit) && s.fd_limit > 0)
      ? (s.open_fds / s.fd_limit) * 100 : null;
    var hasGpuUtil = isNum(s.gpu_util_percent);
    var hasGpuVram = isNum(s.gpu_vram_used_mb) && isNum(s.gpu_vram_total_mb) && s.gpu_vram_total_mb > 0;
    var vramPct = hasGpuVram ? (s.gpu_vram_used_mb / s.gpu_vram_total_mb) * 100 : null;

    var diskSub = isNum(s.disk_free_gb)
      ? (s.disk_free_gb < 5 ? "Low free disk space (< 5 GB)" : "Available on state volume")
      : "not reported";
    var diskPct = isNum(s.disk_free_gb) ? (s.disk_free_gb < 2 ? 95 : (s.disk_free_gb < 5 ? 75 : 20)) : null;

    var cards = [
      gaugeCard(
        "CPU Load",
        fmtPct(s.cpu_percent, false),
        s.cpu_percent,
        "Normalized 1m load vs CPU cores",
        "Host CPU load percentage"
      ),
      gaugeCard(
        "Memory (RAM)",
        isNum(ramPct) ? fmtPct(ramPct, false) : EM,
        ramPct,
        (isNum(s.ram_used_mb) && isNum(s.ram_total_mb))
          ? (fmtNum(s.ram_used_mb, 0) + " / " + fmtNum(s.ram_total_mb, 0) + " MB")
          : "not reported",
        "Host RAM used vs total"
      ),
      gaugeCard(
        "GPU Compute",
        hasGpuUtil ? fmtPct(s.gpu_util_percent, false) : "Unavailable",
        hasGpuUtil ? s.gpu_util_percent : null,
        hasGpuUtil ? "Active GPU compute utilization" : "No GPU / nvidia-smi unavailable",
        "GPU compute utilization reported by nvidia-smi"
      ),
      gaugeCard(
        "GPU VRAM",
        hasGpuVram ? fmtPct(vramPct, false) : "Unavailable",
        vramPct,
        hasGpuVram
          ? (fmtNum(s.gpu_vram_used_mb, 0) + " / " + fmtNum(s.gpu_vram_total_mb, 0) + " MB")
          : "No GPU / nvidia-smi unavailable",
        "GPU memory used vs total"
      ),
      gaugeCard(
        "Disk Free",
        isNum(s.disk_free_gb) ? (fmtNum(s.disk_free_gb, 1) + " GB") : EM,
        diskPct,
        diskSub,
        "Free disk space on the daemon filesystem"
      ),
      gaugeCard(
        "Open File Descriptors",
        isNum(fdPct) ? fmtPct(fdPct, false) : EM,
        fdPct,
        (isNum(s.open_fds) && isNum(s.fd_limit))
          ? (fmtNum(s.open_fds, 0) + " / " + fmtNum(s.fd_limit, 0) + " FDs")
          : "not reported",
        "Process open file descriptors against soft RLIMIT_NOFILE"
      )
    ];

    grid.innerHTML = cards.join("");
    document.getElementById("bottleneck-bar").innerHTML =
      "<strong>Bottleneck diagnosis:</strong> " +
      pillHtml(bn.label, bn.tone) +
      '<span class="muted">' + esc(bn.detail) + "</span>";
  }

  function formatRunDecision(r) {
    var parts = [];
    if (r.decision) parts.push(pillHtml(r.decision, statusTone(r.decision)));
    if (r.candidate_version && r.incumbent_version) {
      parts.push('<span class="mono">v' + esc(r.candidate_version) + " vs v" + esc(r.incumbent_version) + "</span>");
    } else if (r.candidate_version) {
      parts.push('<span class="mono">v' + esc(r.candidate_version) + "</span>");
    }
    if (isNum(r.train_items)) parts.push('<span class="muted">' + esc(r.train_items) + " items</span>");
    if (r.kind === "search" && isNum(r.total_trials)) {
      var t = (isNum(r.completed_trials) ? r.completed_trials : 0) + "/" + r.total_trials + " trials";
      if (isNum(r.failed_trials) && r.failed_trials > 0) t += " (" + r.failed_trials + " failed)";
      parts.push('<span class="mono">' + esc(t) + "</span>");
    }
    if (r.promotion && typeof r.promotion === "object" && r.promotion.decision) {
      parts.push(pillHtml("promo: " + r.promotion.decision, statusTone(r.promotion.decision)));
    }
    return parts.length ? parts.join(" ") : '<span class="muted">' + EM + "</span>";
  }

  function formatRunMetrics(r) {
    if (r.kind === "search") {
      var bits = [];
      if (r.best_trial_id) bits.push('<span class="chip">best: ' + esc(r.best_trial_id) + "</span>");
      if (r.best_recipe && typeof r.best_recipe === "object") {
        var rec = r.best_recipe;
        var summary = [rec.encoder, rec.head, rec.profile].filter(Boolean).join(" / ");
        if (summary) bits.push('<span class="chip">' + esc(summary) + "</span>");
        else if (rec.config_key) bits.push('<span class="chip">' + esc(rec.config_key) + "</span>");
      }
      if (r.metrics && typeof r.metrics === "object") {
        Object.keys(r.metrics).slice(0, 4).forEach(function (k) {
          var v = r.metrics[k];
          if (isNum(v)) bits.push('<span class="chip">' + esc(k) + "=" + esc(v.toFixed(3)) + "</span>");
        });
      }
      return bits.length ? '<div class="chip-list">' + bits.join("") + "</div>" : '<span class="muted">' + EM + "</span>";
    }
    if (r.metrics && typeof r.metrics === "object") {
      var chips = [];
      Object.keys(r.metrics).forEach(function (prof) {
        var m = r.metrics[prof];
        if (m && typeof m === "object") {
          var f1 = isNum(m.micro_f1) ? "F1 " + m.micro_f1.toFixed(3) : null;
          var p = isNum(m.precision) ? "P " + m.precision.toFixed(2) : null;
          var rec = isNum(m.recall) ? "R " + m.recall.toFixed(2) : null;
          var gz = isNum(m.gray_zone_rate) ? "gray " + fmtPct(m.gray_zone_rate, true) : null;
          var txt = [f1, p, rec, gz].filter(Boolean).join(" \u00b7 ");
          if (txt) chips.push('<span class="chip">' + esc(prof) + ": " + esc(txt) + "</span>");
        } else if (isNum(m)) {
          chips.push('<span class="chip">' + esc(prof) + "=" + esc(m.toFixed(3)) + "</span>");
        }
      });
      if (chips.length) return '<div class="chip-list">' + chips.join("") + "</div>";
    }
    if (r.exit_code !== undefined && r.exit_code !== null) {
      return '<span class="mono muted">exit ' + esc(r.exit_code) + "</span>";
    }
    return '<span class="muted">' + EM + "</span>";
  }

  function syncClassifierFilter(summary, runs) {
    var sel = document.getElementById("clf-filter");
    var names = {};
    if (summary && Array.isArray(summary.classifiers)) {
      summary.classifiers.forEach(function (c) { if (c.classifier) names[c.classifier] = true; });
    }
    if (runs) {
      (runs.active || []).concat(runs.recent || []).forEach(function (r) {
        if (r.classifier) names[r.classifier] = true;
      });
    }
    var sorted = Object.keys(names).sort();
    var current = state.clfFilter;
    var html = '<option value="all">All classifiers</option>' + sorted.map(function (n) {
      return '<option value="' + esc(n) + '"' + (n === current ? " selected" : "") + ">" + esc(n) + "</option>";
    }).join("");
    if (sel.innerHTML !== html) sel.innerHTML = html;
    if (current !== "all" && !names[current]) {
      state.clfFilter = "all";
      sel.value = "all";
    }
  }

  function renderRuns(runs, summary) {
    syncClassifierFilter(summary, runs);
    var active = (runs && Array.isArray(runs.active)) ? runs.active : [];
    var recent = (runs && Array.isArray(runs.recent)) ? runs.recent : [];
    var nowMs = Date.now();

    var srcText = runs && runs.sources
      ? ("Journal + loop audit")
      : EM;
    document.getElementById("runs-meta").textContent = "Sources: " + srcText + " \u00b7 " + active.length + " active, " + recent.length + " recent";

    var activeEl = document.getElementById("active-runs");
    if (!active.length) {
      activeEl.innerHTML = '<div class="empty" style="margin-bottom:0.8rem;">No active train, loop, or search runs right now.</div>';
    } else {
      activeEl.innerHTML = '<div class="active-grid">' + active.map(function (r) {
        var elapsed = fmtDuration(r.started_at, null, nowMs);
        var stageLine = r.stage
          ? ("Stage: " + esc(r.stage) + (isNum(r.progress_pct) ? " (" + fmtPct(r.progress_pct, false) + ")" : ""))
          : "Stage progress awaiting backend field";
        return (
          '<div class="active-card">' +
            '<div class="active-head">' +
              "<strong>" + esc(r.classifier || EM) + "</strong>" +
              "<div>" + pillHtml(r.kind || "run", "indigo") + " " + pillHtml(r.status || "running", "indigo") + "</div>" +
            "</div>" +
            '<div class="active-meta">' +
              '<span class="mono">PID ' + esc(r.pid !== undefined && r.pid !== null ? r.pid : EM) + "</span>" +
              '<span class="mono">Elapsed ' + esc(elapsed) + "</span>" +
              "<span>Started " + esc(fmtTime(r.started_at)) + "</span>" +
            "</div>" +
            '<div class="active-stage">' + stageLine + "</div>" +
          "</div>"
        );
      }).join("") + "</div>";
    }

    var filtered = filterRuns(recent, state.kindFilter, state.clfFilter);
    document.getElementById("runs-count").textContent = "Showing " + filtered.length + " of " + recent.length + " recent runs";

    var tbody = document.querySelector("#runs tbody");
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted">No matching runs recorded yet.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered.map(function (r) {
      var bn = r.bottleneck ? bottleneckInfo(r.bottleneck) : null;
      return (
        "<tr>" +
          "<td>" + pillHtml(r.status || EM, statusTone(r.status)) + "</td>" +
          "<td>" + pillHtml(r.kind || EM, "neutral") + "</td>" +
          "<td><strong>" + esc(r.classifier || EM) + "</strong></td>" +
          "<td>" + formatRunDecision(r) + "</td>" +
          "<td>" + formatRunMetrics(r) + "</td>" +
          '<td class="mono">' + esc(fmtDuration(r.started_at, r.finished_at, nowMs)) + "</td>" +
          "<td>" + (bn ? pillHtml(bn.label, bn.tone) : '<span class="muted">' + EM + "</span>") + "</td>" +
          '<td class="mono muted">' + esc(fmtTime(r.finished_at || r.started_at)) + "</td>" +
        "</tr>"
      );
    }).join("");
  }

  function aggregatePredictions(preds) {
    var out = { decisions: 0, gray: 0, escalated: 0, saved: 0 };
    if (!preds || !preds.classifiers) return out;
    Object.keys(preds.classifiers).forEach(function (cname) {
      var c = preds.classifiers[cname];
      if (!c || !c.profiles) return;
      Object.keys(c.profiles).forEach(function (pname) {
        var p = c.profiles[pname];
        if (!p) return;
        var d = isNum(p.decisions) ? p.decisions : 0;
        var g = isNum(p.gray_zone) ? p.gray_zone : 0;
        var e = isNum(p.escalated) ? p.escalated : 0;
        out.decisions += d;
        out.gray += g;
        out.escalated += e;
        out.saved += Math.max(0, d - e);
      });
    });
    return out;
  }

  function miniBar(ratio, tone) {
    var pct = isNum(ratio) ? Math.max(0, Math.min(100, ratio * 100)) : 0;
    return '<span class="mini-bar"><span class="' + (tone || "") + '" style="width:' + pct.toFixed(1) + '%"></span></span>';
  }

  function renderGrayAndJudge(summary, metrics) {
    var preds = summary && summary.predictions ? summary.predictions : null;
    var totalPreds = preds && isNum(preds.total_predictions) ? preds.total_predictions : null;
    document.getElementById("pred-total").textContent = "Served predictions since daemon start: " + fmtNum(totalPreds, 0);

    var agg = aggregatePredictions(preds);
    var grayRate = agg.decisions > 0 ? agg.gray / agg.decisions : null;
    var escRate = agg.decisions > 0 ? agg.escalated / agg.decisions : null;
    var saveRate = agg.decisions > 0 ? agg.saved / agg.decisions : null;

    var budgets = (metrics && metrics.budgets && typeof metrics.budgets === "object") ? metrics.budgets : {};
    var bNames = Object.keys(budgets);
    var spentCalls = 0, capCalls = 0, dispatched = 0, allCapOk = true;
    bNames.forEach(function (k) {
      var b = budgets[k] || {};
      if (isNum(b.spent_calls)) spentCalls += b.spent_calls;
      if (isNum(b.cap_calls)) capCalls += b.cap_calls;
      if (isNum(b.dispatched_count)) dispatched += b.dispatched_count;
      if (b.cap_check_ok === false) allCapOk = false;
    });

    document.getElementById("savings-strip").innerHTML = [
      '<div class="kpi" title="Share of profile decisions resolved locally without Judge escalation">' +
        '<div class="label">Local Resolution</div>' +
        '<div class="val mono">' + esc(fmtPct(saveRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.saved, 0)) + " of " + esc(fmtNum(agg.decisions, 0)) + " decisions avoided Judge</div>" +
      "</div>",
      '<div class="kpi" title="Share of decisions landing between low and high confidence bands">' +
        '<div class="label">Gray-Zone Rate</div>' +
        '<div class="val mono">' + esc(fmtPct(grayRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.gray, 0)) + " gray-zone decisions</div>" +
      "</div>",
      '<div class="kpi" title="Share of decisions escalated to the Judge">' +
        '<div class="label">Escalation Rate</div>' +
        '<div class="val mono">' + esc(fmtPct(escRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.escalated, 0)) + " escalated to Judge</div>" +
      "</div>",
      '<div class="kpi" title="Aggregate Judge calls spent against configured window cap from /metrics">' +
        '<div class="label">Judge Budget</div>' +
        '<div class="val mono">' + (bNames.length ? esc(spentCalls + " / " + capCalls) : EM) + "</div>" +
        '<div class="hint">' + (bNames.length ? ("Dispatched: " + esc(dispatched) + " \u00b7 " + (allCapOk ? "Cap OK" : "Cap alert")) : "No budget ledgers reported") + "</div>" +
      "</div>"
    ].join("");

    // Per-classifier & profile routing table
    var pBody = document.querySelector("#predictions tbody");
    var pRows = [];
    if (preds && preds.classifiers) {
      Object.keys(preds.classifiers).sort().forEach(function (cname) {
        var c = preds.classifiers[cname];
        if (!c || !c.profiles) return;
        Object.keys(c.profiles).forEach(function (pname) {
          var p = c.profiles[pname] || {};
          var d = isNum(p.decisions) ? p.decisions : null;
          var e = isNum(p.escalated) ? p.escalated : null;
          var saved = (d !== null && e !== null) ? Math.max(0, d - e) : null;
          var sRatio = (d !== null && d > 0 && saved !== null) ? saved / d : null;
          var gTone = isNum(p.gray_zone_rate) && p.gray_zone_rate >= 0.25 ? "amber" : "";
          var eTone = isNum(p.escalation_rate) && p.escalation_rate >= 0.25 ? "amber" : "";
          pRows.push(
            "<tr>" +
              "<td><strong>" + esc(cname) + "</strong></td>" +
              "<td>" + esc(pname) + "</td>" +
              "<td>" + pillHtml(p.preset || EM, "neutral") + "</td>" +
              '<td class="num">' + esc(fmtNum(d, 0)) + "</td>" +
              '<td class="num">' + esc(fmtNum(p.gray_zone, 0)) + "</td>" +
              '<td class="num">' + esc(fmtPct(p.gray_zone_rate, true)) + miniBar(p.gray_zone_rate, gTone) + "</td>" +
              '<td class="num">' + esc(fmtNum(e, 0)) + "</td>" +
              '<td class="num">' + esc(fmtPct(p.escalation_rate, true)) + miniBar(p.escalation_rate, eTone) + "</td>" +
              '<td class="num">' + esc(fmtNum(saved, 0)) + (sRatio !== null ? ' <span class="muted">(' + esc(fmtPct(sRatio, true)) + ")</span>" : "") + "</td>" +
            "</tr>"
          );
        });
      });
    }
    pBody.innerHTML = pRows.length ? pRows.join("") : '<tr><td colspan="9" class="muted">No served predictions recorded yet.</td></tr>';

    // Judge Budget Ledger table
    var bBody = document.querySelector("#budgets tbody");
    if (!bNames.length) {
      bBody.innerHTML = '<tr><td colspan="7" class="muted">No Judge budget ledgers reported by /metrics.</td></tr>';
    } else {
      bBody.innerHTML = bNames.sort().map(function (cname) {
        var b = budgets[cname] || {};
        var callsRatio = (isNum(b.spent_calls) && isNum(b.cap_calls) && b.cap_calls > 0)
          ? b.spent_calls / b.cap_calls : null;
        var tokText = (isNum(b.spent_known) || b.cap_tokens !== null)
          ? (fmtNum(b.spent_known, 0) + " / " + (isNum(b.cap_tokens) ? fmtNum(b.cap_tokens, 0) : "unbounded"))
          : EM;
        var capPill = b.cap_check_ok === false ? pillHtml("Cap Alert", "crimson") : pillHtml("OK", "teal");
        return (
          "<tr>" +
            "<td><strong>" + esc(cname) + "</strong></td>" +
            '<td class="mono muted">' + esc(b.window_id || EM) + "</td>" +
            '<td class="num">' + esc(fmtNum(b.spent_calls, 0)) + " / " + esc(fmtNum(b.cap_calls, 0)) + miniBar(callsRatio, callsRatio !== null && callsRatio >= 0.8 ? "amber" : "") + "</td>" +
            '<td class="num">' + esc(fmtNum(b.dispatched_count, 0)) + "</td>" +
            '<td class="num">' + esc(fmtNum(b.active_reserved_calls, 0)) + "</td>" +
            '<td class="num">' + esc(tokText) + "</td>" +
            "<td>" + capPill + "</td>" +
          "</tr>"
        );
      }).join("");
    }

    // Recent predictions feed
    var rBody = document.querySelector("#recent tbody");
    var recList = preds && Array.isArray(preds.recent) ? preds.recent : [];
    if (!recList.length) {
      rBody.innerHTML = '<tr><td colspan="3" class="muted">No recent predictions yet.</td></tr>';
    } else {
      rBody.innerHTML = recList.map(function (item) {
        var pMap = item.profiles && typeof item.profiles === "object" ? item.profiles : {};
        var chips = Object.keys(pMap).map(function (pname) {
          var pd = pMap[pname] || {};
          var labels = Array.isArray(pd.accepted_labels) && pd.accepted_labels.length
            ? pd.accepted_labels.join(", ") : "(none)";
          var flags = "";
          if (pd.gray) flags += " " + pillHtml("gray", "amber");
          if (pd.escalated) flags += " " + pillHtml("escalated", "indigo");
          return '<span class="chip"><strong>' + esc(pname) + ":</strong> " + esc(labels) + flags + "</span>";
        });
        return (
          "<tr>" +
            "<td><strong>" + esc(item.classifier || EM) + "</strong></td>" +
            '<td class="mono">' + esc(item.item_id || EM) + "</td>" +
            '<td><div class="chip-list">' + (chips.length ? chips.join("") : '<span class="muted">' + EM + "</span>") + "</div></td>" +
          "</tr>"
        );
      }).join("");
    }
  }

  function renderClassifiers(summary) {
    var clfs = (summary && Array.isArray(summary.classifiers)) ? summary.classifiers : [];
    document.getElementById("clf-meta").textContent = clfs.length + " configured";
    var wrap = document.getElementById("classifiers-cards");
    if (!clfs.length) {
      wrap.innerHTML = '<div class="empty">No classifiers configured on this daemon.</div>';
      return;
    }

    wrap.innerHTML = clfs.map(function (c) {
      var profs = Array.isArray(c.profiles) ? c.profiles : [];
      var rows = profs.map(function (p) {
        return (
          "<tr>" +
            "<td><strong>" + esc(p.profile || EM) + "</strong>" + (p.profile === c.default_profile ? " " + pillHtml("default", "indigo") : "") + "</td>" +
            "<td>" + esc(p.preset || EM) + "</td>" +
            '<td class="num">' + esc(fmtNum(p.low, 2)) + "</td>" +
            '<td class="num">' + esc(fmtNum(p.high, 2)) + "</td>" +
            "<td>" + esc(p.gray_fallback || EM) + "</td>" +
            "<td>" + esc(p.preferred_error || EM) + "</td>" +
          "</tr>"
        );
      }).join("");

      var rationales = profs.filter(function (p) { return p.rationale; }).map(function (p) {
        return "<li><strong>" + esc(p.profile) + ":</strong> " + esc(p.rationale) + "</li>";
      }).join("");

      return (
        '<div class="clf-card">' +
          '<div class="clf-head">' +
            '<span class="clf-name">' + esc(c.classifier || EM) + "</span>" +
            "<div>" +
              pillHtml(c.task || "classifier", "neutral") + " " +
              (c.warm ? pillHtml("Warm", "teal") : pillHtml("Cold", "amber")) +
            "</div>" +
          "</div>" +
          '<div class="clf-meta">' +
            '<span>Artifact: <strong class="mono">' + esc(c.artifact_version || "untrained") + "</strong></span>" +
            '<span>Default profile: <strong>' + esc(c.default_profile || EM) + "</strong></span>" +
            '<span>Judge: <strong>' + esc(c.judge_mode || "none") + "</strong></span>" +
          "</div>" +
          '<div class="table-wrap"><table><thead><tr>' +
            '<th>Profile</th><th>Preset</th><th class="num">Low</th><th class="num">High</th><th>Gray Fallback</th><th>Pref Error</th>' +
          "</tr></thead><tbody>" + (rows || '<tr><td colspan="6" class="muted">No active profiles</td></tr>') + "</tbody></table></div>" +
          (rationales ? '<details class="rationale"><summary>Profile rationales</summary><ul>' + rationales + "</ul></details>" : "") +
        "</div>"
      );
    }).join("");
  }

  function renderLeaderboard(runs) {
    var recent = (runs && Array.isArray(runs.recent)) ? runs.recent : [];
    var searches = recent.filter(function (r) { return r.kind === "search"; });
    var el = document.getElementById("leaderboard-body");
    var badge = document.getElementById("lb-badge");

    if (!searches.length) {
      badge.textContent = "Awaiting search runs";
      badge.className = "pill pill-amber";
      el.innerHTML =
        '<div class="empty">No recipe-search runs recorded yet. Run <code>hc search</code> to populate best-recipe summaries.</div>' +
        '<div class="contract-note">Full multi-trial leaderboard and pareto frontier rows (<code>leaderboard[]</code>, <code>pareto_frontier[]</code>) will render automatically once exposed on <code>/api/dashboard/runs</code> or <code>/api/dashboard/search</code>.</div>';
      return;
    }

    var hasFullRows = searches.some(function (s) {
      return (Array.isArray(s.leaderboard) && s.leaderboard.length) || (Array.isArray(s.pareto_frontier) && s.pareto_frontier.length);
    });
    badge.textContent = hasFullRows ? "pareto + Leaderboard" : "Best-recipe view";
    badge.className = "pill " + (hasFullRows ? "pill-teal" : "pill-indigo");

    var rows = searches.slice(0, 8).map(function (s) {
      var rec = s.best_recipe && typeof s.best_recipe === "object" ? s.best_recipe : {};
      var recipeTxt = [rec.encoder, rec.head, rec.profile].filter(Boolean).join(" / ") || rec.config_key || EM;
      var trialsTxt = isNum(s.total_trials)
        ? ((isNum(s.completed_trials) ? s.completed_trials : 0) + "/" + s.total_trials) : EM;
      var promo = s.promotion && typeof s.promotion === "object" && s.promotion.decision
        ? pillHtml(s.promotion.decision, statusTone(s.promotion.decision)) : '<span class="muted">' + EM + "</span>";
      return (
        "<tr>" +
          "<td><strong>" + esc(s.classifier || EM) + "</strong></td>" +
          "<td>" + esc(s.strategy || EM) + "</td>" +
          '<td class="mono">' + esc(s.best_trial_id || EM) + "</td>" +
          '<td class="mono">' + esc(recipeTxt) + "</td>" +
          '<td class="num">' + esc(trialsTxt) + "</td>" +
          "<td>" + promo + "</td>" +
        "</tr>"
      );
    }).join("");

    el.innerHTML =
      '<div class="table-wrap"><table><thead><tr>' +
        '<th>Classifier</th><th>Strategy</th><th>Best Trial</th><th>Best Recipe</th><th class="num">Trials</th><th>Promotion</th>' +
      "</tr></thead><tbody>" + rows + "</tbody></table></div>" +
      (hasFullRows ? "" : '<div class="contract-note">Showing <code>best_recipe</code> from recent search runs. Full multi-trial <code>leaderboard[]</code> and <code>pareto_frontier[]</code> rows will populate once exposed by the backend.</div>');
  }

  function setPollState(mode, text) {
    var badge = document.getElementById("poll-badge");
    var label = document.getElementById("poll-label");
    badge.className = "live-badge" + (mode === "paused" ? " paused" : (mode === "err" ? " err" : ""));
    label.textContent = text;
  }

  function showError(msg) {
    var el = document.getElementById("poll-error");
    if (!msg) {
      el.textContent = "";
      el.classList.remove("show");
      return;
    }
    el.textContent = msg;
    el.classList.add("show");
  }

  async function getJson(path) {
    var res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(path + " HTTP " + res.status);
    return res.json();
  }

  function renderAll() {
    renderOps(state.lastSummary, state.lastRuns, state.lastResources);
    renderResources(state.lastResources, state.lastSummary);
    renderRuns(state.lastRuns, state.lastSummary);
    renderGrayAndJudge(state.lastSummary, state.lastMetrics);
    renderClassifiers(state.lastSummary);
    renderLeaderboard(state.lastRuns);
  }

  async function refresh(force) {
    if (state.paused && !force) return;
    if (state.inFlight) return;
    state.inFlight = true;
    try {
      var results = await Promise.allSettled([
        getJson("/api/dashboard/summary"),
        getJson("/api/dashboard/runs"),
        getJson("/api/dashboard/resources"),
        getJson("/metrics")
      ]);
      var errs = [];
      if (results[0].status === "fulfilled") state.lastSummary = results[0].value;
      else errs.push("summary: " + results[0].reason.message);

      if (results[1].status === "fulfilled") state.lastRuns = results[1].value;
      else errs.push("runs: " + results[1].reason.message);

      if (results[2].status === "fulfilled") state.lastResources = results[2].value;
      else errs.push("resources: " + results[2].reason.message);

      if (results[3].status === "fulfilled") state.lastMetrics = results[3].value;
      else errs.push("metrics: " + results[3].reason.message);

      if (errs.length < 4) {
        state.lastUpdatedAt = new Date();
        renderAll();
      }
      if (errs.length === 0) {
        showError("");
        setPollState(state.paused ? "paused" : "live", state.paused ? "Paused" : "Live (3s)");
        document.getElementById("status").textContent = "Updated " + state.lastUpdatedAt.toLocaleTimeString();
      } else {
        showError("Partial or failed poll (showing last good data): " + errs.join("; "));
        setPollState("err", errs.length === 4 ? "Poll failed" : "Partial data");
        document.getElementById("status").textContent = state.lastUpdatedAt
          ? ("Last ok " + state.lastUpdatedAt.toLocaleTimeString())
          : "Waiting for daemon";
      }
    } finally {
      state.inFlight = false;
    }
  }

  function wireControls() {
    var pauseBtn = document.getElementById("btn-pause");
    if (pauseBtn) {
      pauseBtn.addEventListener("click", function () {
        state.paused = !state.paused;
        pauseBtn.textContent = state.paused ? "Resume" : "Pause";
        pauseBtn.setAttribute("aria-pressed", state.paused ? "true" : "false");
        setPollState(state.paused ? "paused" : "live", state.paused ? "Paused" : "Live (3s)");
        if (!state.paused) refresh(true);
      });
    }
    var refBtn = document.getElementById("btn-refresh");
    if (refBtn) {
      refBtn.addEventListener("click", function () { refresh(true); });
    }
    var kindWrap = document.getElementById("kind-filters");
    if (kindWrap) {
      kindWrap.addEventListener("click", function (ev) {
        var btn = ev.target.closest("button[data-kind]");
        if (!btn) return;
        state.kindFilter = btn.getAttribute("data-kind") || "all";
        kindWrap.querySelectorAll("button").forEach(function (b) {
          b.classList.toggle("active", b === btn);
        });
        renderRuns(state.lastRuns, state.lastSummary);
      });
    }
    var clfSel = document.getElementById("clf-filter");
    if (clfSel) {
      clfSel.addEventListener("change", function () {
        state.clfFilter = clfSel.value || "all";
        renderRuns(state.lastRuns, state.lastSummary);
      });
    }
  }

  if (typeof window !== "undefined") {
    window.__HC_DASH__ = {
      esc: esc,
      fmtNum: fmtNum,
      fmtPct: fmtPct,
      fmtUptime: fmtUptime,
      fmtDuration: fmtDuration,
      bottleneckInfo: bottleneckInfo,
      filterRuns: filterRuns,
      aggregatePredictions: aggregatePredictions,
      formatRunMetrics: formatRunMetrics,
      formatRunDecision: formatRunDecision,
      state: state,
      renderAll: renderAll,
      refresh: refresh
    };
  }

  if (typeof document !== "undefined" && document.getElementById("btn-pause")) {
    wireControls();
    refresh(true);
    setInterval(refresh, POLL_MS);
  }
})();
</script>
</body>
</html>
"""
