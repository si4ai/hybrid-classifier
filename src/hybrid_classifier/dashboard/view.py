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
  --mono: ui-monospace, monospace;
}
* { box-sizing: border-box; }
body {
  font-family: system-ui, sans-serif;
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

.bar-fill.indigo { background: var(--indigo); }
.active-stage-row { display: flex; justify-content: space-between; align-items: baseline; gap: 0.4rem; font-size: 0.77rem; color: var(--indigo); font-weight: 600; margin-top: 0.35rem; }
.active-detail { font-size: 0.75rem; color: var(--muted); margin-top: 0.2rem; }
.chart-box { border: 1px solid var(--border-soft); border-radius: 6px; background: var(--surface-alt); padding: 0.55rem 0.65rem; margin-bottom: 0.7rem; }
.chart-box svg { display: block; width: 100%; height: auto; max-height: 235px; }
.chart-box svg text { font-size: 10px; fill: #526173; }
.chart-box svg .sub { font-size: 9px; fill: #7b8a9e; }
.chart-box svg .gy { stroke: #e2e8f0; stroke-width: 1; }
.chart-box svg .gx { stroke: #edf1f6; stroke-width: 1; }
.chart-legend { display: flex; flex-wrap: wrap; gap: 0.75rem; font-size: 0.75rem; color: var(--muted); margin-bottom: 0.35rem; }
.lg-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 0.3rem; vertical-align: middle; }
.diag-banner { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem 0.75rem; padding: 0.55rem 0.8rem; border-radius: 6px; border: 1px solid var(--border-soft); background: var(--surface-alt); margin-bottom: 0.7rem; font-size: 0.82rem; }
.diag-banner.amber { background: var(--amber-bg); border-color: #f0c987; }
.diag-banner.teal { background: var(--teal-bg); border-color: #a9ddd6; }
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { color: var(--ink); }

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
      <span class="live-badge" id="poll-badge" aria-live="polite"><span class="dot"></span><span id="poll-label">connecting</span></span>
      <span class="muted" id="status">loading...</span>
      <button type="button" class="btn" id="btn-pause" aria-pressed="false">pause</button>
      <button type="button" class="btn" id="btn-refresh">refresh</button>
    </div>
  </div>
</header>

<main class="wrap">
  <div class="banner" id="poll-error" role="status" aria-live="polite"></div>

  <div class="ops-strip" id="ops-strip" aria-label="Service overview">
    <div class="kpi" title="Installed hybrid-classifier package version">
      <div class="label">Version</div>
      <div class="val mono" id="kpi-version">&mdash;</div>
      <div class="hint" id="kpi-uptime">uptime &mdash;</div>
    </div>
    <div class="kpi" title="Warm classifiers currently loaded in memory out of configured classifiers">
      <div class="label">classifiers</div>
      <div class="val mono" id="kpi-warm">&mdash;</div>
      <div class="hint" id="kpi-warm-sub">Warm / total</div>
    </div>
    <div class="kpi" title="currently running train, loop, or search jobs">
      <div class="label">Active Runs</div>
      <div class="val mono" id="kpi-active">&mdash;</div>
      <div class="hint" id="kpi-active-sub">recent recorded: &mdash;</div>
    </div>
    <div class="kpi" title="predictions served by this daemon since startup">
      <div class="label">predictions</div>
      <div class="val mono" id="kpi-preds">&mdash;</div>
      <div class="hint" id="kpi-preds-sub">Local resolved: &mdash;</div>
    </div>
    <div class="kpi" title="Current host resource bottleneck diagnosed by ResourceMonitor">
      <div class="label">bottleneck</div>
      <div class="val" id="kpi-bottleneck">&mdash;</div>
      <div class="hint" id="kpi-bottleneck-sub">ResourceMonitor status</div>
    </div>
  </div>

  <section class="panel" id="sec-resources" aria-labelledby="h-resources">
    <div class="panel-head">
      <h2 id="h-resources">ResourceMonitor gauges</h2>
      <span class="meta" id="res-meta">Stage: &mdash; &middot; Classifier: &mdash;</span>
    </div>
    <div class="gauge-grid" id="gauge-grid"></div>
    <div class="bottleneck-bar" id="bottleneck-bar"></div>
  </section>

  <section class="panel" id="sec-runs" aria-labelledby="h-runs">
    <div class="panel-head">
      <h2 id="h-runs">training, Loop &amp; search Runs</h2>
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
            <th>decision / versions</th>
            <th>Metrics / best Recipe</th>
            <th>Duration</th>
            <th>bottleneck</th>
            <th>Finished</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="panel" id="sec-gray-judge" aria-labelledby="h-gray-judge">
    <div class="panel-head">
      <h2 id="h-gray-judge">Gray-zone &amp; Judge savings</h2>
      <span class="meta" id="pred-total">served predictions: &mdash;</span>
    </div>
    <div class="ops-strip" id="savings-strip" style="margin-top:0;"></div>
    <h3>Per-Classifier &amp; Profile Routing</h3>
    <div class="table-wrap">
      <table id="predictions">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>Profile</th>
            <th>preset</th>
            <th class="num" title="Total profile decisions evaluated">decisions</th>
            <th class="num" title="decisions falling between low and high thresholds">Gray zone</th>
            <th class="num" title="Share of decisions in the gray zone">Gray Rate</th>
            <th class="num" title="decisions escalated to the Judge">escalated</th>
            <th class="num" title="Share of decisions escalated to the Judge">escalation Rate</th>
            <th class="num" title="decisions resolved locally without calling the Judge">Local saved</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <h3>Judge budget ledger (<span class="mono">/metrics</span>)</h3>
    <div class="table-wrap">
      <table id="budgets">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>window</th>
            <th class="num">spent / Cap Calls</th>
            <th class="num">dispatched</th>
            <th class="num">Active reserved</th>
            <th class="num">spent / Cap Tokens</th>
            <th>Cap Check</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <h3>recent predictions (last 20)</h3>
    <div class="table-wrap">
      <table id="recent">
        <thead>
          <tr>
            <th>Classifier</th>
            <th>Item</th>
            <th>Profile decisions</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="panel" id="sec-classifiers" aria-labelledby="h-classifiers">
    <div class="panel-head">
      <h2 id="h-classifiers">classifiers &amp; profiles</h2>
      <span class="meta" id="clf-meta">&mdash;</span>
    </div>
    <div class="clf-grid" id="classifiers-cards"></div>
  </section>

  <section class="panel" id="sec-leaderboard" aria-labelledby="h-leaderboard">
    <div class="panel-head">
      <h2 id="h-leaderboard">Recipe leaderboard &amp; pareto frontier</h2>
      <span class="pill pill-neutral" id="lb-badge">loading</span>
    </div>
    <div class="filter-bar">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;">
        <label class="muted" for="lb-run-select">search run:</label>
        <select id="lb-run-select" class="ctl"><option value="">latest search</option></select>
        <div class="seg" role="group" aria-label="filter trials" id="lb-filter-seg">
          <button type="button" data-lb-filter="all" class="active">all trials</button>
          <button type="button" data-lb-filter="pareto">pareto frontier only</button>
        </div>
        <div class="seg" role="group" aria-label="pareto X axis" id="lb-x-seg">
          <button type="button" data-lb-x="latency_ms" class="active">latency_ms</button>
          <button type="button" data-lb-x="gray_zone_rate">gray_zone_rate</button>
        </div>
      </div>
      <span class="muted" id="lb-meta">0 trials</span>
    </div>
    <div id="lb-chart"></div>
    <div id="leaderboard-body"></div>
  </section>

  <section class="panel" id="sec-learning-curves" aria-labelledby="h-lc">
    <div class="panel-head">
      <h2 id="h-lc">learning-curve bottleneck view</h2>
      <span class="pill" id="lc-badge">loading</span>
    </div>
    <div class="filter-bar">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;">
        <label class="muted" for="lc-clf-select">Classifier:</label>
        <select id="lc-clf-select" class="ctl"><option value="">latest recorded</option></select>
      </div>
      <span class="muted" id="lc-meta">&mdash;</span>
    </div>
    <div id="lc-diagnosis"></div>
    <div id="lc-chart"></div>
    <div id="lc-body"></div>
  </section>

  <footer class="foot">
    <span>Read-only GET polling (3 s) &middot; Zero mutation endpoints</span>
    <span id="foot-sources">Endpoints: /api/dashboard/summary, /api/dashboard/runs, /api/dashboard/resources, /metrics, /api/dashboard/search, /api/dashboard/learning-curves</span>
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
    searchRunKey: "",
    lbFilter: "all",
    lbXAxis: "latency_ms",
    lbSortKey: "rank",
    lbSortDir: "asc",
    lcClassifier: "",
    lastSummary: null,
    lastRuns: null,
    lastResources: null,
    lastMetrics: null,
    lastSearch: null,
    lastLearning: null,
    lastUpdatedAt: null,
    inFlight: false
  };

  var DIAG_COPY = {
    data_limited: { label: "data-limited", tone: "amber", help: "more labeled training data is likely to improve validation F1." },
    capacity_limited: { label: "capacity-limited", tone: "amber", help: "training F1 is low with a small gap; try a richer encoder or head." },
    balanced: { label: "balanced", tone: "teal", help: "validation F1 is steady with a small train-validation gap." },
    insufficient_data: { label: "insufficient data", tone: "neutral", help: "record at least two label fractions with train and validation F1." }
  };

  var BOTTLENECK_COPY = {
    none: { label: "healthy (none)", tone: "teal", detail: "No host resource bottleneck detected." },
    gpu_vram: { label: "GPU VRAM", tone: "amber", detail: "GPU memory pressure is limiting batch size or concurrency." },
    gpu_compute: { label: "GPU compute", tone: "amber", detail: "GPU utilization is saturated." },
    ram: { label: "System RAM", tone: "amber", detail: "Host memory usage is elevated." },
    disk: { label: "disk Space", tone: "amber", detail: "free disk space is running low." },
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
    return BOTTLENECK_COPY[key] || { label: String(code), tone: "amber", detail: "reported bottleneck: " + String(code) };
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
    document.getElementById("kpi-uptime").textContent = "uptime " + fmtUptime(summary ? summary.uptime_s : null);

    var clfs = (summary && Array.isArray(summary.classifiers)) ? summary.classifiers : [];
    var warm = clfs.filter(function (c) { return !!c.warm; }).length;
    document.getElementById("kpi-warm").textContent = summary ? (warm + " / " + clfs.length) : EM;
    document.getElementById("kpi-warm-sub").textContent = clfs.length ? (warm === clfs.length ? "All classifiers warm" : (clfs.length - warm) + " cold") : "No classifiers configured";

    var active = (runs && Array.isArray(runs.active)) ? runs.active : ((summary && summary.runs && summary.runs.active) || []);
    var recent = (runs && Array.isArray(runs.recent)) ? runs.recent : ((summary && summary.runs && summary.runs.recent) || []);
    document.getElementById("kpi-active").textContent = (runs || summary) ? String(active.length) : EM;
    document.getElementById("kpi-active-sub").textContent = "recent recorded: " + recent.length;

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
      ? (s.disk_free_gb < 5 ? "Low free disk space (< 5 GB)" : "available on state volume")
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
        "memory (RAM)",
        isNum(ramPct) ? fmtPct(ramPct, false) : EM,
        ramPct,
        (isNum(s.ram_used_mb) && isNum(s.ram_total_mb))
          ? (fmtNum(s.ram_used_mb, 0) + " / " + fmtNum(s.ram_total_mb, 0) + " MB")
          : "not reported",
        "Host RAM used vs total"
      ),
      gaugeCard(
        "GPU compute",
        hasGpuUtil ? fmtPct(s.gpu_util_percent, false) : "unavailable",
        hasGpuUtil ? s.gpu_util_percent : null,
        hasGpuUtil ? "Active GPU compute utilization" : "No GPU / nvidia-smi unavailable",
        "GPU compute utilization reported by nvidia-smi"
      ),
      gaugeCard(
        "GPU VRAM",
        hasGpuVram ? fmtPct(vramPct, false) : "unavailable",
        vramPct,
        hasGpuVram
          ? (fmtNum(s.gpu_vram_used_mb, 0) + " / " + fmtNum(s.gpu_vram_total_mb, 0) + " MB")
          : "No GPU / nvidia-smi unavailable",
        "GPU memory used vs total"
      ),
      gaugeCard(
        "disk free",
        isNum(s.disk_free_gb) ? (fmtNum(s.disk_free_gb, 1) + " GB") : EM,
        diskPct,
        diskSub,
        "free disk space on the daemon filesystem"
      ),
      gaugeCard(
        "Open File descriptors",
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
      "<strong>bottleneck diagnosis:</strong> " +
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
      ? ("journal + loop audit")
      : EM;
    document.getElementById("runs-meta").textContent = "Sources: " + srcText + " \u00b7 " + active.length + " active, " + recent.length + " recent";

    var activeEl = document.getElementById("active-runs");
    if (!active.length) {
      activeEl.innerHTML = '<div class="empty" style="margin-bottom:0.8rem;">No active train, loop, or search runs right now.</div>';
    } else {
      activeEl.innerHTML = '<div class="active-grid">' + active.map(function (r) {
        var elapsed = fmtDuration(r.started_at, null, nowMs);
        var hasPct = isNum(r.progress_pct);
        var pct = hasPct ? Math.max(0, Math.min(100, r.progress_pct)) : null;
        var hasStage = Boolean(r.stage) || hasPct || Boolean(r.stage_detail);
        var stageBlock = "";
        if (hasStage) {
          stageBlock =
            '<div class="active-stage-row">' +
              "<span>" + esc(r.stage || "running") + "</span>" +
              (hasPct ? '<span class="mono">' + esc(fmtPct(pct, false)) + "</span>" : "") +
            "</div>" +
            (hasPct ? '<div class="bar-track" aria-label="stage progress"><div class="bar-fill indigo" style="width:' + pct.toFixed(1) + '%"></div></div>' : "") +
            (r.stage_detail ? '<div class="active-detail">' + esc(r.stage_detail) + "</div>" : "");
        } else {
          stageBlock = '<div class="active-detail">running -- stage not reported</div>';
        }
        return (
          '<div class="active-card">' +
            '<div class="active-head">' +
              "<strong>" + esc(r.classifier || EM) + "</strong>" +
              "<div>" + pillHtml(r.kind || "run", "indigo") + " " + pillHtml(r.status || "running", "indigo") + "</div>" +
            "</div>" +
            '<div class="active-meta">' +
              '<span class="mono">PID ' + esc(r.pid !== undefined && r.pid !== null ? r.pid : EM) + "</span>" +
              '<span class="mono">elapsed ' + esc(elapsed) + "</span>" +
              "<span>started " + esc(fmtTime(r.started_at)) + "</span>" +
            "</div>" +
            stageBlock +
          "</div>"
        );
      }).join("") + "</div>";
    }

    var filtered = filterRuns(recent, state.kindFilter, state.clfFilter);
    document.getElementById("runs-count").textContent = "showing " + filtered.length + " of " + recent.length + " recent runs";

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
    document.getElementById("pred-total").textContent = "served predictions since daemon start: " + fmtNum(totalPreds, 0);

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
        '<div class="label">Local resolution</div>' +
        '<div class="val mono">' + esc(fmtPct(saveRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.saved, 0)) + " of " + esc(fmtNum(agg.decisions, 0)) + " decisions avoided Judge</div>" +
      "</div>",
      '<div class="kpi" title="Share of decisions landing between low and high confidence bands">' +
        '<div class="label">Gray-zone Rate</div>' +
        '<div class="val mono">' + esc(fmtPct(grayRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.gray, 0)) + " gray-zone decisions</div>" +
      "</div>",
      '<div class="kpi" title="Share of decisions escalated to the Judge">' +
        '<div class="label">escalation Rate</div>' +
        '<div class="val mono">' + esc(fmtPct(escRate, true)) + "</div>" +
        '<div class="hint">' + esc(fmtNum(agg.escalated, 0)) + " escalated to Judge</div>" +
      "</div>",
      '<div class="kpi" title="aggregate Judge calls spent against configured window cap from /metrics">' +
        '<div class="label">Judge budget</div>' +
        '<div class="val mono">' + (bNames.length ? esc(spentCalls + " / " + capCalls) : EM) + "</div>" +
        '<div class="hint">' + (bNames.length ? ("dispatched: " + esc(dispatched) + " \u00b7 " + (allCapOk ? "Cap OK" : "Cap alert")) : "No budget ledgers reported") + "</div>" +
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

    // Judge budget ledger table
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
        var capPill = b.cap_check_ok === false ? pillHtml("Cap alert", "crimson") : pillHtml("OK", "teal");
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

    // recent predictions feed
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
            '<span>artifact: <strong class="mono">' + esc(c.artifact_version || "untrained") + "</strong></span>" +
            '<span>Default profile: <strong>' + esc(c.default_profile || EM) + "</strong></span>" +
            '<span>Judge: <strong>' + esc(c.judge_mode || "none") + "</strong></span>" +
          "</div>" +
          '<div class="table-wrap"><table><thead><tr>' +
            '<th>Profile</th><th>preset</th><th class="num">Low</th><th class="num">High</th><th>Gray fallback</th><th>pref Error</th>' +
          "</tr></thead><tbody>" + (rows || '<tr><td colspan="6" class="muted">No active profiles</td></tr>') + "</tbody></table></div>" +
          (rationales ? '<details class="rationale"><summary>Profile rationales</summary><ul>' + rationales + "</ul></details>" : "") +
        "</div>"
      );
    }).join("");
  }

  function syncSearchSelect(runs, search) {
    var sel = document.getElementById("lb-run-select");
    if (!sel) return;
    var items = [], seen = {};
    function add(r) {
      if (!r || r.kind !== "search" || !r.run_key || seen[r.run_key]) return;
      seen[r.run_key] = true;
      items.push({ k: r.run_key, l: (r.classifier || "search") + " (" + (r.strategy || r.status || r.run_key) + ")" });
    }
    if (runs && Array.isArray(runs.recent)) runs.recent.forEach(add);
    if (runs && Array.isArray(runs.active)) runs.active.forEach(add);
    if (search && search.run_key && !seen[search.run_key]) items.push({ k: search.run_key, l: (search.classifier || "search") + " (" + search.run_key + ")" });
    var opts = '<option value="">latest search</option>' + items.map(function (it) { return '<option value="' + esc(it.k) + '">' + esc(it.l) + "</option>"; }).join("");
    if (sel.innerHTML !== opts) sel.innerHTML = opts;
    if (state.searchRunKey && seen[state.searchRunKey]) sel.value = state.searchRunKey;
    else if (!state.searchRunKey) sel.value = "";
  }

  function fmtHyperparams(hp) {
    if (!hp || typeof hp !== "object") return EM;
    var ks = Object.keys(hp);
    if (!ks.length) return EM;
    return ks.slice(0, 4).map(function (k) {
      var v = hp[k];
      return k + "=" + (typeof v === "number" ? fmtNum(v, 3) : String(v));
    }).join(", ") + (ks.length > 4 ? " ..." : "");
  }

  function buildParetoSvg(rows, bestId, xKey) {
    var pts = rows.filter(function (r) { var o = r.objectives || {}; return isNum(o.micro_f1) && isNum(o[xKey]); });
    if (!pts.length) return '<div class="muted" style="margin-bottom:0.6rem;">No trials with both micro_f1 and ' + esc(xKey) + " to plot.</div>";
    var W = 560, H = 220, L = 48, R = 18, T = 16, B = 34, pw = W - L - R, ph = H - T - B;
    var xs = pts.map(function (p) { return p.objectives[xKey]; });
    var ys = pts.map(function (p) { return p.objectives.micro_f1; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    if (x1 === x0) { x0 = Math.max(0, x0 - 1); x1 += 1; } else { var xp = (x1 - x0) * 0.08; x0 = Math.max(0, x0 - xp); x1 += xp; }
    y0 = Math.max(0, Math.min(y0 - 0.04, y1 - 0.1));
    y1 = Math.min(1, Math.max(y1 + 0.04, y0 + 0.1));
    function sx(v) { return L + ((v - x0) / (x1 - x0)) * pw; }
    function sy(v) { return T + (1 - (v - y0) / (y1 - y0)) * ph; }

    var grid = "";
    for (var i = 0; i <= 4; i++) {
      var gy = T + (ph * i) / 4, yv = y1 - ((y1 - y0) * i) / 4;
      var gx = L + (pw * i) / 4, xv = x0 + ((x1 - x0) * i) / 4;
      grid += '<line class="gy" x1="' + L + '" y1="' + gy.toFixed(1) + '" x2="' + (W - R) + '" y2="' + gy.toFixed(1) + '"/>' +
        '<text x="' + (L - 6) + '" y="' + (gy + 3).toFixed(1) + '" text-anchor="end">' + yv.toFixed(2) + "</text>" +
        '<line class="gx" x1="' + gx.toFixed(1) + '" y1="' + T + '" x2="' + gx.toFixed(1) + '" y2="' + (H - B) + '"/>' +
        '<text x="' + gx.toFixed(1) + '" y="' + (H - B + 14) + '" text-anchor="middle">' + (xKey === "gray_zone_rate" ? (xv * 100).toFixed(0) + "%" : fmtNum(xv, 1)) + "</text>";
    }
    var fr = pts.filter(function (p) { return p.is_pareto; }).sort(function (a, b) { return a.objectives[xKey] - b.objectives[xKey]; });
    var poly = fr.length >= 2
      ? '<polyline fill="none" stroke="#0d7a6f" stroke-width="2" stroke-dasharray="4 2" points="' + fr.map(function (p) { return sx(p.objectives[xKey]).toFixed(1) + "," + sy(p.objectives.micro_f1).toFixed(1); }).join(" ") + '"/>'
      : "";
    var dots = pts.map(function (p) {
      var o = p.objectives, cx = sx(o[xKey]).toFixed(1), cy = sy(o.micro_f1).toFixed(1);
      var tip = ["trial " + (p.trial_id || EM), [p.encoder, p.head, p.profile].filter(Boolean).join(" / "), "micro_f1=" + fmtNum(o.micro_f1, 4), isNum(o.latency_ms) ? "latency_ms=" + fmtNum(o.latency_ms, 2) : "", isNum(o.gray_zone_rate) ? "gray_zone_rate=" + fmtPct(o.gray_zone_rate, true) : ""].filter(Boolean).join(" | ");
      var ring = bestId && p.trial_id === bestId ? '<circle cx="' + cx + '" cy="' + cy + '" r="8" fill="none" stroke="#2b4c9b" stroke-width="2"/>' : "";
      return ring + '<circle cx="' + cx + '" cy="' + cy + '" r="' + (p.is_pareto ? 5 : 4) + '" fill="' + (p.is_pareto ? "#0d7a6f" : "#94a3b8") + '" stroke="#fff" stroke-width="1.2"><title>' + esc(tip) + "</title></circle>";
    }).join("");
    var xLbl = xKey === "gray_zone_rate" ? "gray_zone_rate (lower is better)" : "latency_ms (lower is better)";
    return '<div class="chart-box"><div class="chart-legend">' +
      '<span><span class="lg-dot" style="background:#0d7a6f"></span>pareto frontier</span>' +
      '<span><span class="lg-dot" style="background:#94a3b8"></span>dominated trial</span>' +
      '<span><span class="lg-dot" style="background:#fff;border:2px solid #2b4c9b"></span>best trial</span></div>' +
      '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="pareto frontier scatter plot">' + grid + poly + dots +
      '<text x="' + (L + pw / 2) + '" y="' + (H - 4) + '" text-anchor="middle">' + esc(xLbl) + "</text>" +
      '<text x="12" y="' + (T + ph / 2) + '" text-anchor="middle" transform="rotate(-90 12 ' + (T + ph / 2) + ')">micro_f1</text></svg></div>';
  }

  function sortLeaderboardRows(rows, key, dir) {
    var m = dir === "desc" ? -1 : 1;
    return rows.slice().sort(function (a, b) {
      var av = (key === "micro_f1" || key === "latency_ms" || key === "gray_zone_rate") ? (a.objectives ? a.objectives[key] : null) : a[key];
      var bv = (key === "micro_f1" || key === "latency_ms" || key === "gray_zone_rate") ? (b.objectives ? b.objectives[key] : null) : b[key];
      if ((av === null || av === undefined) && (bv === null || bv === undefined)) return 0;
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      return (typeof av === "number" && typeof bv === "number") ? (av - bv) * m : String(av).localeCompare(String(bv)) * m;
    });
  }

  function renderLeaderboard(search, runs) {
    syncSearchSelect(runs, search);
    var chartEl = document.getElementById("lb-chart"), bodyEl = document.getElementById("leaderboard-body");
    var badge = document.getElementById("lb-badge"), metaEl = document.getElementById("lb-meta");
    var allRows = (search && Array.isArray(search.leaderboard)) ? search.leaderboard : [];
    var fCnt = (search && Array.isArray(search.pareto_frontier)) ? search.pareto_frontier.length : allRows.filter(function (r) { return r.is_pareto; }).length;
    if (!allRows.length) {
      badge.textContent = "no search runs"; badge.className = "pill"; metaEl.textContent = "0 trials"; chartEl.innerHTML = "";
      bodyEl.innerHTML = '<div class="empty">No recipe-search runs recorded yet. Run <code>hc search</code> to populate the leaderboard and pareto frontier.</div>';
      return;
    }
    var xKey = state.lbXAxis, altKey = xKey === "latency_ms" ? "gray_zone_rate" : "latency_ms";
    if (!allRows.some(function (r) { return r.objectives && isNum(r.objectives[xKey]); }) && allRows.some(function (r) { return r.objectives && isNum(r.objectives[altKey]); })) xKey = altKey;
    badge.textContent = fCnt + " pareto / " + allRows.length + " trials";
    badge.className = "pill pill-teal";
    var tag = [search.classifier, search.strategy, search.status].filter(Boolean).join(" \u00b7 ");
    metaEl.textContent = (tag ? tag + " \u00b7 " : "") + allRows.length + " trials";
    var shown = state.lbFilter === "pareto" ? allRows.filter(function (r) { return r.is_pareto; }) : allRows;
    chartEl.innerHTML = buildParetoSvg(allRows, search.best_trial_id, xKey);
    var sorted = sortLeaderboardRows(shown, state.lbSortKey, state.lbSortDir);
    function th(k, lbl, n) {
      var mk = state.lbSortKey === k ? (state.lbSortDir === "asc" ? " ^" : " v") : "";
      return '<th class="sortable' + (n ? " num" : "") + '" data-sort="' + k + '">' + lbl + mk + "</th>";
    }
    var trs = sorted.map(function (r) {
      var o = r.objectives || {}, b = "";
      if (search.best_trial_id && r.trial_id === search.best_trial_id) b += " " + pillHtml("best", "indigo");
      if (r.is_pareto) b += " " + pillHtml("pareto", "teal");
      return "<tr><td class=\"num\">" + esc(isNum(r.rank) ? r.rank : EM) + "</td><td class=\"mono\">" + esc(r.trial_id || EM) + b + "</td>" +
        '<td class="mono">' + esc(r.encoder || EM) + '</td><td class="mono">' + esc(r.head || EM) + '</td><td class="mono">' + esc(r.profile || EM) + "</td>" +
        '<td class="mono muted">' + esc(fmtHyperparams(r.hyperparams)) + "</td>" +
        '<td class="num">' + esc(isNum(o.micro_f1) ? fmtNum(o.micro_f1, 4) : EM) + '</td><td class="num">' + esc(isNum(o.latency_ms) ? fmtNum(o.latency_ms, 2) : EM) + "</td>" +
        '<td class="num">' + esc(isNum(o.gray_zone_rate) ? fmtPct(o.gray_zone_rate, true) : EM) + "</td><td>" + pillHtml(r.status || EM, statusTone(r.status)) + "</td></tr>";
    }).join("");
    bodyEl.innerHTML = '<div class="table-wrap"><table id="lb-table"><thead><tr>' +
      th("rank", "rank", true) + th("trial_id", "trial", false) + "<th>encoder</th><th>head</th><th>profile</th><th>hyperparams</th>" +
      th("micro_f1", "micro_f1", true) + th("latency_ms", "latency_ms", true) + th("gray_zone_rate", "gray_zone_rate", true) + th("status", "status", false) +
      "</tr></thead><tbody>" + (trs || '<tr><td colspan="10" class="muted">No trials match this filter.</td></tr>') + "</tbody></table></div>";
  }

  function syncLcSelect(lc, summary) {
    var sel = document.getElementById("lc-clf-select");
    if (!sel) return;
    var names = {};
    if (lc && lc.classifiers && typeof lc.classifiers === "object") Object.keys(lc.classifiers).forEach(function (n) { names[n] = true; });
    if (summary && Array.isArray(summary.classifiers)) summary.classifiers.forEach(function (c) { if (c && c.classifier) names[c.classifier] = true; });
    var opts = '<option value="">latest recorded</option>' + Object.keys(names).sort().map(function (n) { return '<option value="' + esc(n) + '">' + esc(n) + "</option>"; }).join("");
    if (sel.innerHTML !== opts) sel.innerHTML = opts;
    if (state.lcClassifier && names[state.lcClassifier]) sel.value = state.lcClassifier;
    else if (!state.lcClassifier) sel.value = "";
  }

  function buildLearningSvg(points) {
    var W = 560, H = 220, L = 48, R = 18, T = 16, B = 38, pw = W - L - R, ph = H - T - B;
    var fracs = points.map(function (p) { return p.fraction; });
    var x0 = Math.min.apply(null, fracs), x1 = Math.max.apply(null, fracs);
    if (x1 === x0) { x0 = Math.max(0, x0 - 0.1); x1 = Math.min(1, x1 + 0.1); }
    function sx(f) { return L + ((f - x0) / (x1 - x0)) * pw; }
    function sy(v) { return T + (1 - Math.max(0, Math.min(1, v))) * ph; }
    var grid = "";
    for (var i = 0; i <= 4; i++) {
      var yv = 1 - i * 0.25, gy = sy(yv);
      grid += '<line class="gy" x1="' + L + '" y1="' + gy.toFixed(1) + '" x2="' + (W - R) + '" y2="' + gy.toFixed(1) + '"/>' +
        '<text x="' + (L - 6) + '" y="' + (gy + 3).toFixed(1) + '" text-anchor="end">' + yv.toFixed(2) + "</text>";
    }
    var ticks = points.map(function (p) {
      var gx = sx(p.fraction).toFixed(1);
      return '<line class="gx" x1="' + gx + '" y1="' + T + '" x2="' + gx + '" y2="' + (H - B) + '"/>' +
        '<text x="' + gx + '" y="' + (H - B + 14) + '" text-anchor="middle">' + Math.round(p.fraction * 100) + "%</text>" +
        (isNum(p.n_samples) ? '<text class="sub" x="' + gx + '" y="' + (H - 4) + '" text-anchor="middle">n=' + p.n_samples + "</text>" : "");
    }).join("");
    var both = points.filter(function (p) { return isNum(p.train_f1) && isNum(p.val_f1); });
    var gapPoly = both.length >= 2
      ? '<polygon fill="rgba(43,76,155,0.10)" points="' + both.map(function (p) { return sx(p.fraction).toFixed(1) + "," + sy(p.train_f1).toFixed(1); }).concat(both.slice().reverse().map(function (p) { return sx(p.fraction).toFixed(1) + "," + sy(p.val_f1).toFixed(1); })).join(" ") + '"/>'
      : "";
    function series(key, col, dash) {
      var v = points.filter(function (p) { return isNum(p[key]); });
      if (!v.length) return "";
      var ln = v.length >= 2 ? '<polyline fill="none" stroke="' + col + '" stroke-width="2"' + (dash ? ' stroke-dasharray="' + dash + '"' : "") + ' points="' + v.map(function (p) { return sx(p.fraction).toFixed(1) + "," + sy(p[key]).toFixed(1); }).join(" ") + '"/>' : "";
      return ln + v.map(function (p) {
        var g = (isNum(p.train_f1) && isNum(p.val_f1)) ? fmtNum(p.train_f1 - p.val_f1, 3) : EM;
        var tip = Math.round(p.fraction * 100) + "%" + (isNum(p.n_samples) ? " (n=" + p.n_samples + ")" : "") + " | " + key + "=" + fmtNum(p[key], 3) + " | gap=" + g;
        return '<circle cx="' + sx(p.fraction).toFixed(1) + '" cy="' + sy(p[key]).toFixed(1) + '" r="4" fill="' + col + '" stroke="#fff" stroke-width="1.2"><title>' + esc(tip) + "</title></circle>";
      }).join("");
    }
    var hasG = points.some(function (p) { return isNum(p.gray_zone_rate); });
    return '<div class="chart-box"><div class="chart-legend">' +
      '<span><span class="lg-dot" style="background:#2b4c9b"></span>train_f1</span>' +
      '<span><span class="lg-dot" style="background:#0d7a6f"></span>val_f1</span>' +
      (hasG ? '<span><span class="lg-dot" style="background:#9a5b00"></span>gray_zone_rate</span>' : "") + "</div>" +
      '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="learning curve chart">' + grid + ticks + gapPoly +
      series("train_f1", "#2b4c9b", "") + series("val_f1", "#0d7a6f", "") + (hasG ? series("gray_zone_rate", "#9a5b00", "4 3") : "") +
      '<text x="12" y="' + (T + ph / 2) + '" text-anchor="middle" transform="rotate(-90 12 ' + (T + ph / 2) + ')">F1 / rate</text></svg></div>';
  }

  function renderLearningCurves(lc, summary) {
    syncLcSelect(lc, summary);
    var badge = document.getElementById("lc-badge"), metaEl = document.getElementById("lc-meta");
    var diagEl = document.getElementById("lc-diagnosis"), chartEl = document.getElementById("lc-chart"), bodyEl = document.getElementById("lc-body");
    var dk = (lc && lc.diagnosis) ? String(lc.diagnosis) : "insufficient_data";
    var info = DIAG_COPY[dk] || { label: dk, tone: "neutral", help: "" };
    var pts = (lc && Array.isArray(lc.points)) ? lc.points : [];
    badge.textContent = info.label;
    badge.className = "pill" + (info.tone !== "neutral" ? " pill-" + info.tone : "");
    metaEl.textContent = "Classifier: " + ((lc && lc.classifier) ? lc.classifier : EM) + " \u00b7 generated: " + ((lc && lc.generated_at) ? fmtTime(lc.generated_at) : EM);
    var rat = (lc && lc.rationale) ? lc.rationale : info.help;
    diagEl.innerHTML = '<div class="diag-banner' + (info.tone !== "neutral" ? " " + info.tone : "") + '">' + pillHtml(info.label, info.tone) +
      "<span><strong>" + esc(info.help) + "</strong> " + (rat && rat !== info.help ? esc(rat) : "") + "</span></div>";
    if (!pts.length) {
      chartEl.innerHTML = "";
      bodyEl.innerHTML = '<div class="empty">No learning-curve points recorded yet. zero synthetic data is shown here.</div>';
      return;
    }
    chartEl.innerHTML = buildLearningSvg(pts);
    var trs = pts.map(function (p) {
      var gap = (isNum(p.train_f1) && isNum(p.val_f1)) ? fmtNum(p.train_f1 - p.val_f1, 4) : EM;
      return '<tr><td class="num">' + esc(isNum(p.fraction) ? Math.round(p.fraction * 100) + "%" : EM) + '</td><td class="num">' + esc(isNum(p.n_samples) ? p.n_samples : EM) +
        '</td><td class="num">' + esc(isNum(p.train_f1) ? fmtNum(p.train_f1, 4) : EM) + '</td><td class="num">' + esc(isNum(p.val_f1) ? fmtNum(p.val_f1, 4) : EM) +
        '</td><td class="num">' + esc(gap) + '</td><td class="num">' + esc(isNum(p.gray_zone_rate) ? fmtPct(p.gray_zone_rate, true) : EM) + "</td></tr>";
    }).join("");
    bodyEl.innerHTML = '<div class="table-wrap"><table id="lc-table"><thead><tr><th class="num">fraction</th><th class="num">samples</th><th class="num">train_f1</th><th class="num">val_f1</th><th class="num">gap</th><th class="num">gray_zone_rate</th></tr></thead><tbody>' + trs + "</tbody></table></div>";
  }

  function setPollState(mode, text) {
    var badge = document.getElementById("poll-badge");
    badge.className = "live-badge" + (mode === "paused" ? " paused" : (mode === "err" ? " err" : ""));
    document.getElementById("poll-label").textContent = text;
  }

  function showError(msg) {
    var el = document.getElementById("poll-error");
    el.textContent = msg || "";
    el.classList.toggle("show", Boolean(msg));
  }

  async function getJson(path) {
    var res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(path + " HTTP " + res.status);
    return res.json();
  }

  function searchUrl() { return "/api/dashboard/search" + (state.searchRunKey ? ("?run_key=" + encodeURIComponent(state.searchRunKey)) : ""); }
  function learningUrl() { return "/api/dashboard/learning-curves" + (state.lcClassifier ? ("?classifier=" + encodeURIComponent(state.lcClassifier)) : ""); }

  function renderAll() {
    renderOps(state.lastSummary, state.lastRuns, state.lastResources);
    renderResources(state.lastResources, state.lastSummary);
    renderRuns(state.lastRuns, state.lastSummary);
    renderGrayAndJudge(state.lastSummary, state.lastMetrics);
    renderClassifiers(state.lastSummary);
    renderLeaderboard(state.lastSearch, state.lastRuns);
    renderLearningCurves(state.lastLearning, state.lastSummary);
  }

  async function fetchSearchOnly() {
    try { state.lastSearch = await getJson(searchUrl()); renderLeaderboard(state.lastSearch, state.lastRuns); }
    catch (e) { showError("search: " + e.message); }
  }

  async function fetchLearningOnly() {
    try { state.lastLearning = await getJson(learningUrl()); renderLearningCurves(state.lastLearning, state.lastSummary); }
    catch (e) { showError("learning-curves: " + e.message); }
  }

  async function refresh(force) {
    if ((state.paused && !force) || state.inFlight) return;
    state.inFlight = true;
    try {
      var res = await Promise.allSettled([
        getJson("/api/dashboard/summary"),
        getJson("/api/dashboard/runs"),
        getJson("/api/dashboard/resources"),
        getJson("/metrics"),
        getJson(searchUrl()),
        getJson(learningUrl())
      ]);
      var errs = [], keys = [["lastSummary", "summary"], ["lastRuns", "runs"], ["lastResources", "resources"], ["lastMetrics", "metrics"], ["lastSearch", "search"], ["lastLearning", "learning-curves"]];
      for (var i = 0; i < keys.length; i++) {
        if (res[i].status === "fulfilled") state[keys[i][0]] = res[i].value;
        else errs.push(keys[i][1] + ": " + res[i].reason.message);
      }
      if (errs.length < 6) { state.lastUpdatedAt = new Date(); renderAll(); }
      if (!errs.length) {
        showError("");
        setPollState(state.paused ? "paused" : "live", state.paused ? "paused" : "live (3s)");
        document.getElementById("status").textContent = "updated " + state.lastUpdatedAt.toLocaleTimeString();
      } else {
        showError("partial or failed poll (showing last good data): " + errs.join("; "));
        setPollState("err", errs.length === 6 ? "poll failed" : "partial data");
        document.getElementById("status").textContent = state.lastUpdatedAt ? ("last ok " + state.lastUpdatedAt.toLocaleTimeString()) : "waiting for daemon";
      }
    } finally {
      state.inFlight = false;
    }
  }

  function wireControls() {
    var pauseBtn = document.getElementById("btn-pause");
    if (pauseBtn) pauseBtn.addEventListener("click", function () {
      state.paused = !state.paused;
      pauseBtn.textContent = state.paused ? "resume" : "pause";
      pauseBtn.setAttribute("aria-pressed", state.paused ? "true" : "false");
      setPollState(state.paused ? "paused" : "live", state.paused ? "paused" : "live (3s)");
      if (!state.paused) refresh(true);
    });
    var refBtn = document.getElementById("btn-refresh");
    if (refBtn) refBtn.addEventListener("click", function () { refresh(true); });
    var kindWrap = document.getElementById("kind-filters");
    if (kindWrap) kindWrap.addEventListener("click", function (ev) {
      var btn = ev.target.closest("button[data-kind]");
      if (!btn) return;
      state.kindFilter = btn.getAttribute("data-kind") || "all";
      kindWrap.querySelectorAll("button").forEach(function (b) { b.classList.toggle("active", b === btn); });
      renderRuns(state.lastRuns, state.lastSummary);
    });
    var clfSel = document.getElementById("clf-filter");
    if (clfSel) clfSel.addEventListener("change", function () { state.clfFilter = clfSel.value || "all"; renderRuns(state.lastRuns, state.lastSummary); });
    var lbRunSel = document.getElementById("lb-run-select");
    if (lbRunSel) lbRunSel.addEventListener("change", function () { state.searchRunKey = lbRunSel.value || ""; fetchSearchOnly(); });
    var lbFilterWrap = document.getElementById("lb-filter-seg");
    if (lbFilterWrap) lbFilterWrap.addEventListener("click", function (ev) {
      var btn = ev.target.closest("button[data-lb-filter]");
      if (!btn) return;
      state.lbFilter = btn.getAttribute("data-lb-filter") || "all";
      lbFilterWrap.querySelectorAll("button").forEach(function (b) { b.classList.toggle("active", b === btn); });
      renderLeaderboard(state.lastSearch, state.lastRuns);
    });
    var lbXWrap = document.getElementById("lb-x-seg");
    if (lbXWrap) lbXWrap.addEventListener("click", function (ev) {
      var btn = ev.target.closest("button[data-lb-x]");
      if (!btn) return;
      state.lbXAxis = btn.getAttribute("data-lb-x") || "latency_ms";
      lbXWrap.querySelectorAll("button").forEach(function (b) { b.classList.toggle("active", b === btn); });
      renderLeaderboard(state.lastSearch, state.lastRuns);
    });
    var lbBody = document.getElementById("leaderboard-body");
    if (lbBody) lbBody.addEventListener("click", function (ev) {
      var th = ev.target.closest("th[data-sort]");
      if (!th) return;
      var key = th.getAttribute("data-sort");
      if (state.lbSortKey === key) state.lbSortDir = state.lbSortDir === "asc" ? "desc" : "asc";
      else { state.lbSortKey = key; state.lbSortDir = key === "micro_f1" ? "desc" : "asc"; }
      renderLeaderboard(state.lastSearch, state.lastRuns);
    });
    var lcSel = document.getElementById("lc-clf-select");
    if (lcSel) lcSel.addEventListener("change", function () { state.lcClassifier = lcSel.value || ""; fetchLearningOnly(); });
  }

  if (typeof window !== "undefined") {
    window.__HC_DASH__ = {
      esc: esc, fmtNum: fmtNum, fmtPct: fmtPct, fmtUptime: fmtUptime, fmtDuration: fmtDuration,
      bottleneckInfo: bottleneckInfo, filterRuns: filterRuns, aggregatePredictions: aggregatePredictions,
      formatRunMetrics: formatRunMetrics, formatRunDecision: formatRunDecision,
      buildParetoSvg: buildParetoSvg, buildLearningSvg: buildLearningSvg, sortLeaderboardRows: sortLeaderboardRows,
      renderLeaderboard: renderLeaderboard, renderLearningCurves: renderLearningCurves,
      state: state, renderAll: renderAll, refresh: refresh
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
