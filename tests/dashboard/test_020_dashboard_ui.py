"""UI structure, read-only, escaping, and JS behavior tests for GET /dashboard."""

from __future__ import annotations

from html.parser import HTMLParser
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hybrid_classifier.dashboard.view import DASHBOARD_HTML


class _ScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_script = False
        self.blocks: list[str] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "script":
            self._in_script = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self.blocks.append("".join(self._buf))
            self._in_script = False
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)


def _extract_script(html: str) -> str:
    parser = _ScriptExtractor()
    parser.feed(html)
    assert parser.blocks, "DASHBOARD_HTML must contain an inline <script> block"
    return parser.blocks[0]


def test_dashboard_html_structure_and_read_only_guarantees() -> None:
    raw = DASHBOARD_HTML.encode("ascii")
    # 0.2.3 baseline was 73,290 bytes; #1679 adds three inline views (no /dashboard.js route exists).
    assert len(raw) < 112_640, f"dashboard payload unexpectedly large: {len(raw)} bytes"
    assert "<title>hc serve dashboard</title>" in DASHBOARD_HTML
    assert "cdn" not in DASHBOARD_HTML.lower()
    assert not re.search(r'(src|href)="(https?:)?//', DASHBOARD_HTML)

    # All required sections and controls exist
    for elem_id in (
        "ops-strip",
        "btn-pause",
        "btn-refresh",
        "poll-error",
        "sec-resources",
        "gauge-grid",
        "bottleneck-bar",
        "sec-runs",
        "active-runs",
        "kind-filters",
        "clf-filter",
        "runs",
        "sec-gray-judge",
        "savings-strip",
        "predictions",
        "budgets",
        "recent",
        "sec-classifiers",
        "classifiers-cards",
        "sec-leaderboard",
        "lb-run-select",
        "lb-filter-seg",
        "lb-x-seg",
        "lb-meta",
        "lb-chart",
        "leaderboard-body",
        "sec-learning-curves",
        "lc-badge",
        "lc-clf-select",
        "lc-meta",
        "lc-diagnosis",
        "lc-chart",
        "lc-body",
        "sec-ops-cards",
        "ops-cards-meta",
        "stage-strip",
        "ops-cards",
        "sec-tradeoff",
        "tradeoff-totals",
        "tradeoff-body",
        "sec-shadow",
        "shadow-body",
    ):
        assert f'id="{elem_id}"' in DASHBOARD_HTML, f"missing id={elem_id}"

    script = _extract_script(DASHBOARD_HTML)
    # polls all six read-only endpoints
    for endpoint in (
        "/api/dashboard/summary",
        "/api/dashboard/runs",
        "/api/dashboard/resources",
        "/metrics",
        "/api/dashboard/search",
        "/api/dashboard/learning-curves",
        "/api/dashboard/loops",
        "/api/dashboard/token-efficiency",
    ):
        assert endpoint in script, f"missing endpoint {endpoint}"
    assert "setInterval(refresh" in script

    # Strictly read-only: no mutation HTTP methods in JS
    assert not re.search(r'method\s*:\s*["\x27](POST|PUT|DELETE|PATCH)["\x27]', script, re.I)


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime not installed")
def test_dashboard_js_syntax_and_behavior(tmp_path: Path) -> None:
    script = _extract_script(DASHBOARD_HTML)
    js_path = tmp_path / "dashboard.js"
    js_path.write_text(script, encoding="ascii")

    # 1. Syntax check
    chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"

    # 2. behavioral harness exercising DOM rendering, SVG charts, XSS escaping, selectors, and poll resilience
    harness = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const code = fs.readFileSync(process.argv[2], "utf8");

function makeEl(id) {
  return {
    id,
    innerHTML: "",
    textContent: "",
    className: "",
    value: "",
    attrs: {},
    classList: {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); },
      contains(c) { return this._set.has(c); }
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] || null; },
    addEventListener() {},
    querySelectorAll() { return []; }
  };
}

const ids = [
  "poll-badge", "poll-label", "status", "poll-error",
  "kpi-version", "kpi-uptime", "kpi-warm", "kpi-warm-sub",
  "kpi-active", "kpi-active-sub", "kpi-preds", "kpi-preds-sub",
  "kpi-bottleneck", "kpi-bottleneck-sub",
  "res-meta", "gauge-grid", "bottleneck-bar",
  "runs-meta", "active-runs", "clf-filter", "runs-count",
  "pred-total", "savings-strip", "clf-meta", "classifiers-cards",
  "lb-badge", "lb-run-select", "lb-filter-seg", "lb-x-seg", "lb-meta", "lb-chart", "leaderboard-body",
  "lc-badge", "lc-clf-select", "lc-meta", "lc-diagnosis", "lc-chart", "lc-body",
  "kind-filters"
];
const elements = {};
for (const id of ids) elements[id] = makeEl(id);
elements["clf-filter"].value = "all";
const tbodies = {
  "#runs tbody": makeEl("runs-tbody"),
  "#predictions tbody": makeEl("predictions-tbody"),
  "#budgets tbody": makeEl("budgets-tbody"),
  "#recent tbody": makeEl("recent-tbody")
};

let fetchMode = "populated";
let fetchCalls = 0;
let fetchedUrls = [];

const populatedPayloads = {
  "/api/dashboard/summary": {
    version: "0.2.0",
    uptime_s: 125.4,
    bottleneck: "none",
    classifiers: [{
      classifier: 'demo<img src=x onerror=alert(1)>',
      task: "multilabel",
      default_profile: "recall",
      artifact_version: "20261225_0001",
      warm: true,
      judge_mode: "openai_compatible",
      profiles: [{
        profile: "recall",
        preset: "recall",
        low: 0.3,
        high: 0.55,
        gray_fallback: "escalate",
        preferred_error: "fn",
        rationale: "prefer recall <script>bad()</script>"
      }]
    }],
    predictions: {
      total_predictions: 20,
      classifiers: {
        'demo<img src=x onerror=alert(1)>': {
          predictions: 20,
          profiles: {
            recall: { decisions: 20, gray_zone: 4, escalated: 2, preset: "recall", gray_zone_rate: 0.2, escalation_rate: 0.1 }
          }
        }
      },
      recent: [{
        classifier: 'demo<img src=x onerror=alert(1)>',
        item_id: 'item-<script>x</script>',
        profiles: { recall: { accepted_labels: ["layer.api"], gray: true, escalated: true } }
      }]
    },
    runs: { active: [], recent: [] },
    resources: {
      stage: "dashboard",
      classifier: null,
      cpu_percent: 18.5,
      ram_used_mb: 2048,
      ram_total_mb: 8192,
      disk_free_gb: 42.3,
      open_fds: 32,
      fd_limit: 1024,
      gpu_util_percent: null,
      gpu_vram_used_mb: null,
      gpu_vram_total_mb: null,
      bottleneck: "none"
    }
  },
  "/api/dashboard/runs": {
    active: [
      {
        run_key: "r-act",
        kind: "train",
        classifier: "demo",
        status: "running",
        started_at: new Date(Date.now() - 12000).toISOString(),
        pid: 4242,
        stage: 'embed<script>s()</script>',
        progress_pct: 62.5,
        stage_detail: 'batch 5/8 <img src=x onerror=1>'
      },
      {
        run_key: "r-nostage",
        kind: "loop",
        classifier: "other",
        status: "running",
        started_at: new Date(Date.now() - 5000).toISOString(),
        pid: 4243,
        stage: null,
        progress_pct: null,
        stage_detail: null
      }
    ],
    recent: [
      {
        run_key: "r-search",
        kind: "search",
        classifier: "demo",
        status: "completed",
        strategy: "halving",
        total_trials: 8,
        completed_trials: 8,
        failed_trials: 0,
        best_trial_id: "t-<b>1</b>",
        best_recipe: { encoder: "hash_projection", head: "linear", profile: "recall" },
        metrics: { micro_f1: 0.891 },
        promotion: { decision: "promoted" },
        bottleneck: "cpu",
        started_at: "2026-12-25T10:00:00Z",
        finished_at: "2026-12-25T10:01:30Z"
      },
      {
        run_key: "r-loop",
        kind: "loop",
        classifier: "other",
        status: "completed",
        decision: "promoted",
        candidate_version: "v2",
        incumbent_version: "v1",
        metrics: { recall: { precision: 0.8, recall: 0.9, micro_f1: 0.85, gray_zone_rate: 0.12 } },
        started_at: "2026-12-25T09:00:00Z",
        finished_at: "2026-12-25T09:00:45Z"
      }
    ],
    sources: { journal: "/tmp/j", loop_audit: "/tmp/a" }
  },
  "/api/dashboard/resources": {
    bottleneck: "none",
    resources: {
      stage: "dashboard",
      classifier: null,
      cpu_percent: 18.5,
      ram_used_mb: 2048,
      ram_total_mb: 8192,
      disk_free_gb: 42.3,
      open_fds: 32,
      fd_limit: 1024,
      gpu_util_percent: null,
      gpu_vram_used_mb: null,
      gpu_vram_total_mb: null,
      bottleneck: "none"
    }
  },
  "/metrics": {
    budgets: {
      demo: {
        window_id: "2026-12-25",
        spent_calls: 2,
        cap_calls: 100,
        dispatched_count: 2,
        active_reserved_calls: 0,
        spent_known: 450,
        cap_tokens: 50000,
        cap_check_ok: true
      }
    }
  },
  "/api/dashboard/search": {
    run_key: "r-search",
    classifier: "demo",
    status: "completed",
    strategy: "halving",
    finished_at: "2026-12-25T10:01:30Z",
    best_trial_id: "t-<b>1</b>",
    leaderboard: [
      {
        trial_id: "t-<b>1</b>",
        rank: 1,
        is_pareto: true,
        encoder: "hash_<script>e</script>",
        head: "linear_<b>h</b>",
        profile: "recall",
        hyperparams: { c: 1.5, dim: 256 },
        objectives: { micro_f1: 0.912, latency_ms: 8.4, gray_zone_rate: 0.08 },
        status: "ok"
      },
      {
        trial_id: "t-2",
        rank: 2,
        is_pareto: true,
        encoder: "tfidf",
        head: "mlp",
        profile: "recall",
        hyperparams: { hidden: 128 },
        objectives: { micro_f1: 0.885, latency_ms: 4.2, gray_zone_rate: 0.11 },
        status: "ok"
      },
      {
        trial_id: "t-dom",
        rank: 3,
        is_pareto: false,
        encoder: "slow_enc",
        head: "linear",
        profile: "recall",
        hyperparams: {},
        objectives: { micro_f1: 0.81, latency_ms: 25.0, gray_zone_rate: 0.22 },
        status: "ok"
      }
    ],
    pareto_frontier: [
      {
        trial_id: "t-<b>1</b>",
        rank: 1,
        is_pareto: true,
        encoder: "hash_<script>e</script>",
        head: "linear_<b>h</b>",
        profile: "recall",
        hyperparams: { c: 1.5, dim: 256 },
        objectives: { micro_f1: 0.912, latency_ms: 8.4, gray_zone_rate: 0.08 },
        status: "ok"
      },
      {
        trial_id: "t-2",
        rank: 2,
        is_pareto: true,
        encoder: "tfidf",
        head: "mlp",
        profile: "recall",
        hyperparams: { hidden: 128 },
        objectives: { micro_f1: 0.885, latency_ms: 4.2, gray_zone_rate: 0.11 },
        status: "ok"
      }
    ]
  },
  "/api/dashboard/learning-curves": {
    classifier: "demo",
    generated_at: "2026-12-25T10:05:00Z",
    diagnosis: "data_limited",
    rationale: "validation rose +0.06 <script>lc()</script>",
    points: [
      { fraction: 0.25, n_samples: 100, train_f1: 0.94, val_f1: 0.72, gray_zone_rate: 0.21 },
      { fraction: 0.50, n_samples: 200, train_f1: 0.92, val_f1: 0.78, gray_zone_rate: 0.16 },
      { fraction: 0.75, n_samples: 300, train_f1: 0.90, val_f1: 0.82, gray_zone_rate: 0.13 },
      { fraction: 1.00, n_samples: 400, train_f1: 0.89, val_f1: 0.85, gray_zone_rate: 0.10 }
    ],
    classifiers: {
      demo: { classifier: "demo", diagnosis: "data_limited", points: [] },
      other: { classifier: "other", diagnosis: "balanced", points: [] }
    }
  }
};

const emptyPayloads = {
  "/api/dashboard/summary": {
    version: "0.2.0",
    uptime_s: 0.5,
    bottleneck: null,
    classifiers: [],
    predictions: { total_predictions: 0, classifiers: {}, recent: [] },
    runs: { active: [], recent: [] },
    resources: null
  },
  "/api/dashboard/runs": { active: [], recent: [], sources: {} },
  "/api/dashboard/resources": { bottleneck: null, resources: null },
  "/metrics": { budgets: {} },
  "/api/dashboard/search": { run_key: null, leaderboard: [], pareto_frontier: [] },
  "/api/dashboard/learning-curves": {
    classifier: null,
    generated_at: null,
    diagnosis: "insufficient_data",
    rationale: "no learning-curve record has been recorded yet",
    points: [],
    classifiers: {}
  }
};

const ctx = {
  window: {},
  document: {
    getElementById(id) { return elements[id] || null; },
    querySelector(sel) { return tbodies[sel] || null; }
  },
  fetch: async (url, opts) => {
    fetchCalls += 1;
    fetchedUrls.push(url);
    assert(!opts || !opts.method || opts.method.toUpperCase() === "GET", "non-GET fetch attempted");
    if (fetchMode === "fail") throw new Error("network down");
    const base = url.split("?")[0];
    const map = fetchMode === "empty" ? emptyPayloads : populatedPayloads;
    return { ok: true, status: 200, json: async () => map[base] };
  },
  setInterval() { return 1; },
  encodeURIComponent,
  Date,
  Math,
  Number,
  Object,
  Array,
  String,
  Promise,
  console
};

vm.runInNewContext(code, ctx);
const api = ctx.window.__HC_DASH__;
assert(api, "window.__HC_DASH__ must be exposed");

(async () => {
  // 1. populated render polls all 6 GET endpoints
  await api.refresh(true);
  for (const ep of [
    "/api/dashboard/summary",
    "/api/dashboard/runs",
    "/api/dashboard/resources",
    "/metrics",
    "/api/dashboard/search",
    "/api/dashboard/learning-curves"
  ]) {
    assert(fetchedUrls.includes(ep), "missing polled endpoint: " + ep);
  }
  assert.strictEqual(elements["kpi-version"].textContent, "0.2.0");
  assert.strictEqual(elements["kpi-warm"].textContent, "1 / 1");
  assert.strictEqual(elements["kpi-active"].textContent, "2");
  assert.strictEqual(elements["kpi-preds"].textContent, "20");

  // XSS escaping checks across all panels including new fields
  for (const html of [
    elements["classifiers-cards"].innerHTML,
    tbodies["#predictions tbody"].innerHTML,
    tbodies["#recent tbody"].innerHTML,
    tbodies["#runs tbody"].innerHTML,
    elements["active-runs"].innerHTML,
    elements["lb-chart"].innerHTML,
    elements["leaderboard-body"].innerHTML,
    elements["lc-diagnosis"].innerHTML,
    elements["lc-chart"].innerHTML
  ]) {
    assert(!html.includes("<img src=x"), "unescaped <img> XSS found");
    assert(!html.includes("<script>"), "unescaped <script> XSS found");
    assert(!html.includes("<b>1</b>"), "unescaped <b> tag found");
    assert(!html.includes("<b>h</b>"), "unescaped head <b> tag found");
  }
  assert(elements["classifiers-cards"].innerHTML.includes("&lt;img src=x"));

  // active runs: live stage + progress bar + escaped stage_detail + fallback when absent
  const actHtml = elements["active-runs"].innerHTML;
  assert(actHtml.includes("PID 4242"));
  assert(actHtml.includes("62.5%"));
  assert(actHtml.includes("width:62.5%"));
  assert(actHtml.includes("embed&lt;script&gt;s()&lt;/script&gt;"));
  assert(actHtml.includes("batch 5/8 &lt;img src=x"));
  assert(actHtml.includes("running -- stage not reported"));

  // leaderboard & pareto SVG + frontier-only filter + X-axis toggle + run selector
  assert(elements["lb-run-select"].innerHTML.includes('value="r-search"'));
  assert(elements["lb-chart"].innerHTML.includes("<svg"));
  assert(elements["lb-chart"].innerHTML.includes("<polyline"));
  assert(elements["lb-chart"].innerHTML.includes("<title>"));
  assert(elements["leaderboard-body"].innerHTML.includes("t-dom"));
  assert(elements["leaderboard-body"].innerHTML.includes("best"));
  assert(elements["leaderboard-body"].innerHTML.includes("pareto"));

  // pareto-only filter excludes dominated trial
  api.state.lbFilter = "pareto";
  api.renderLeaderboard(api.state.lastSearch, api.state.lastRuns);
  assert(!elements["leaderboard-body"].innerHTML.includes("t-dom"));
  assert(elements["leaderboard-body"].innerHTML.includes("t-2"));

  // X-axis toggle to gray_zone_rate updates SVG axis label
  api.state.lbFilter = "all";
  api.state.lbXAxis = "gray_zone_rate";
  api.renderLeaderboard(api.state.lastSearch, api.state.lastRuns);
  assert(elements["lb-chart"].innerHTML.includes("gray_zone_rate (lower is better)"));

  // sorting leaderboard by micro_f1 desc puts rank 1 first
  const sortedDesc = api.sortLeaderboardRows(populatedPayloads["/api/dashboard/search"].leaderboard, "micro_f1", "desc");
  assert.strictEqual(sortedDesc[0].trial_id, "t-<b>1</b>");
  assert.strictEqual(sortedDesc[2].trial_id, "t-dom");

  // learning-curve SVG + diagnosis banner + classifier selector + data table
  assert(elements["lc-clf-select"].innerHTML.includes('value="demo"'));
  assert(elements["lc-clf-select"].innerHTML.includes('value="other"'));
  assert(elements["lc-diagnosis"].innerHTML.includes("data-limited"));
  assert(elements["lc-diagnosis"].innerHTML.includes("diag-banner amber"));
  assert(!elements["lc-diagnosis"].innerHTML.includes("crimson"));
  assert(elements["lc-chart"].innerHTML.includes("<svg"));
  assert(elements["lc-chart"].innerHTML.includes("<polygon"));
  assert(elements["lc-chart"].innerHTML.includes("n=400"));
  assert(elements["lc-body"].innerHTML.includes("100%"));
  assert(elements["lc-body"].innerHTML.includes("0.8500"));

  // query param forwarding when searchRunKey and lcClassifier are selected
  fetchedUrls = [];
  api.state.searchRunKey = "r-search";
  api.state.lcClassifier = "demo";
  await api.refresh(true);
  assert(fetchedUrls.includes("/api/dashboard/search?run_key=r-search"));
  assert(fetchedUrls.includes("/api/dashboard/learning-curves?classifier=demo"));
  api.state.searchRunKey = "";
  api.state.lcClassifier = "";

  // Null GPU handling: must say unavailable, never 0%
  assert(elements["gauge-grid"].innerHTML.includes("No GPU / nvidia-smi unavailable"));
  assert(elements["gauge-grid"].innerHTML.includes("unavailable"));

  // budget ledger & savings
  assert(tbodies["#budgets tbody"].innerHTML.includes("2 / 100"));
  assert(elements["savings-strip"].innerHTML.includes("90.0%"));

  // GPU present handling
  api.state.lastResources = {
    bottleneck: "gpu_vram",
    resources: {
      stage: "train", classifier: "demo",
      cpu_percent: 50, ram_used_mb: 1000, ram_total_mb: 4000,
      disk_free_gb: 20, open_fds: 20, fd_limit: 1024,
      gpu_util_percent: 76.5, gpu_vram_used_mb: 12000, gpu_vram_total_mb: 16000,
      bottleneck: "gpu_vram"
    }
  };
  api.renderAll();
  assert(elements["gauge-grid"].innerHTML.includes("76.5%"));
  assert(elements["gauge-grid"].innerHTML.includes("75.0%"));
  assert(elements["bottleneck-bar"].innerHTML.includes("GPU VRAM"));

  // filtering
  const allRecent = populatedPayloads["/api/dashboard/runs"].recent;
  assert.strictEqual(api.filterRuns(allRecent, "all", "all").length, 2);
  assert.strictEqual(api.filterRuns(allRecent, "search", "all").length, 1);
  assert.strictEqual(api.filterRuns(allRecent, "loop", "other").length, 1);
  assert.strictEqual(api.filterRuns(allRecent, "train", "all").length, 0);

  // resilient poll failure: must keep last known good state and show error banner
  fetchMode = "fail";
  await api.refresh(true);
  assert.strictEqual(elements["kpi-version"].textContent, "0.2.0");
  assert(elements["poll-error"].classList.contains("show"));
  assert(elements["poll-error"].textContent.includes("network down"));

  // pause stops scheduled refresh
  const before = fetchCalls;
  api.state.paused = true;
  await api.refresh(false);
  assert.strictEqual(fetchCalls, before);

  // empty state: no fake zeros or synthetic charts
  api.state.paused = false;
  fetchMode = "empty";
  await api.refresh(true);
  assert(!elements["poll-error"].classList.contains("show"));
  assert(elements["gauge-grid"].innerHTML.includes("Resource snapshot not reported yet"));
  assert(elements["active-runs"].innerHTML.includes("No active train, loop, or search runs"));
  assert(elements["classifiers-cards"].innerHTML.includes("No classifiers configured"));
  assert(elements["leaderboard-body"].innerHTML.includes("No recipe-search runs recorded yet"));
  assert.strictEqual(elements["lb-chart"].innerHTML, "");
  assert(elements["lc-diagnosis"].innerHTML.includes("insufficient data"));
  assert(elements["lc-body"].innerHTML.includes("No learning-curve points recorded yet"));
  assert.strictEqual(elements["lc-chart"].innerHTML, "");
  assert(elements["savings-strip"].innerHTML.includes("\u2014"));

  console.log("NODE_HARNESS_PASS");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    harness_path = tmp_path / "harness.js"
    harness_path.write_text(harness, encoding="utf-8")

    run = subprocess.run(
        ["node", str(harness_path), str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"node harness failed:\nSTDOUT:{run.stdout}\nSTDERR:{run.stderr}"
    assert "NODE_HARNESS_PASS" in run.stdout


LOOPS_FIXTURE = {
    "schema": "hc-loops-ledger/1",
    "ledger_found": True,
    "updated_at": "2026-12-26T23:59:02-08:00",
    "summary": {
        "total_classifiers": 2,
        "by_state": {"training": 0, "shadow_pending": 1, "shadow": 1, "remeasure": 0, "active": 0, "default": 0},
    },
    "classifiers": [
        {
            "classifier": "demo<script>x</script>",
            "loop": "demo-loop",
            "operational_stat_block": {
                "state": "shadow",
                "training_status": {"mode": "paused", "reason": "paused: awaiting live shadow labels <img src=x onerror=1>", "raw": "paused"},
                "outcome": "avoid unnecessary llm calls on clear routing <b>decisions</b>",
                "error_stance": {"target": "precision_biased", "minimize": "false_positives", "rationale": "a false alarm wakes the on-call <script>s()</script>"},
                "operational_errors": {
                    "miss_rate": 0.14, "false_alarm_rate": 0.10,
                    "status_quo_miss_rate": 0.22, "status_quo_false_alarm_rate": 0.18,
                    "miss_rate_delta": -0.08, "false_alarm_rate_delta": -0.08,
                    "f1": 0.88, "baseline_f1": 0.81, "f1_delta": 0.07, "precision": 0.90, "recall": 0.86,
                },
                "worst_slice": {
                    "slice_key": "source_b<i>x</i>", "pooled_f1": 0.88, "worst_slice_f1": 0.74,
                    "worst_slice_delta": -0.05, "regressed": True, "slices": [],
                },
                "token_and_runtime": {
                    "llm_calls_avoided": 180, "avoidance_rate": 0.9, "tokens_saved": 270000,
                    "avg_tokens_per_llm_call": 1500, "judge_tokens_used": 3000, "net_tokens_saved": 267000,
                    "gray_band_escalation_rate": 0.1, "gray_band_fallback": "escalate<script>g()</script>",
                    "runtime_footprint": {"encoder_type": "hash_projection", "artifact_bytes": 49152, "latency_ms_avg": 1.25},
                },
                "trust_health": {
                    "live_volume": 120, "shadow_volume": 80, "shadow_agreement_rate": 0.91,
                    "disagreement_count": 7, "disagreement_win_rate": 0.71, "disagreement_loss_rate": 0.29,
                    "false_negative_escape_rate": 0.02, "drift_badge": "degraded",
                    "rollback_condition": "Rollback if worst-slice delta < 0 <script>r()</script>",
                },
            },
            "ml_details": {
                "current_cycle": "cycle_2", "cycle_count": 2, "active_wave": None,
                "best": {"cycle": "cycle_2", "test_micro_f1": 0.88, "champion": "linear_logistic_v2<img src=x>", "calibration": "platt", "delta_vs_status_quo": 0.07},
                "cycles": [
                    {"cycle": "cycle_1", "cycle_no": 1, "at_pt": "2026-12-25 10:00 PT", "profile": "precision",
                     "test_micro_f1": 0.81, "baseline_micro_f1": 0.72, "delta": 0.09, "precision": 0.85, "recall": 0.78,
                     "gray_zone_rate": 0.12, "status": "promoted", "promoted": True, "diagnosis": None},
                    {"cycle": "cycle_2<script>c</script>", "cycle_no": 2, "at_pt": "2026-12-26 14:00 PT", "profile": "precision",
                     "test_micro_f1": 0.88, "baseline_micro_f1": 0.81, "delta": 0.07, "precision": 0.90, "recall": 0.86,
                     "gray_zone_rate": 0.08, "status": "shadow_ready", "promoted": True, "diagnosis": "balanced"},
                ],
                "artifact_hashes": {"cycle_2": "d" * 64},
                "split_hashes": {"cycle_2.train_sha256": "b" * 64},
                "learning_curve": {"classifier": "demo", "diagnosis": "data_limited", "rationale": "more labels help", "points": [
                    {"fraction": 0.5, "n_samples": 200, "train_f1": 0.92, "val_f1": 0.78},
                    {"fraction": 1.0, "n_samples": 400, "train_f1": 0.89, "val_f1": 0.85}]},
            },
        },
        {
            "classifier": "sparse",
            "loop": None,
            "operational_stat_block": {
                "state": "shadow_pending",
                "training_status": {"mode": "paused", "reason": "paused_for_debug", "raw": "paused_for_debug"},
                "outcome": "",
                "error_stance": {"target": "recall_biased", "minimize": "false_negatives", "rationale": ""},
                "operational_errors": {k: None for k in (
                    "miss_rate", "false_alarm_rate", "status_quo_miss_rate", "status_quo_false_alarm_rate",
                    "miss_rate_delta", "false_alarm_rate_delta", "f1", "baseline_f1", "f1_delta", "precision", "recall")},
                "worst_slice": {"slice_key": None, "pooled_f1": None, "worst_slice_f1": None, "worst_slice_delta": None, "regressed": False, "slices": []},
                "token_and_runtime": {
                    "llm_calls_avoided": 0, "avoidance_rate": 0.0, "tokens_saved": 0, "avg_tokens_per_llm_call": 1500,
                    "judge_tokens_used": 0, "net_tokens_saved": 0, "gray_band_escalation_rate": 0.0, "gray_band_fallback": None,
                    "runtime_footprint": {"encoder_type": None, "artifact_bytes": None, "latency_ms_avg": None},
                },
                "trust_health": {
                    "live_volume": 0, "shadow_volume": 0, "shadow_agreement_rate": None, "disagreement_count": 0,
                    "disagreement_win_rate": None, "disagreement_loss_rate": None, "false_negative_escape_rate": None,
                    "drift_badge": "no_data", "rollback_condition": "Rollback if worst-slice delta < 0.",
                },
            },
            "ml_details": {"current_cycle": None, "cycle_count": 0, "active_wave": None, "best": {}, "cycles": [],
                           "artifact_hashes": {}, "split_hashes": {}, "learning_curve": None},
        },
    ],
}

TOKENS_FIXTURE = {
    "persisted": True,
    "avg_tokens_per_llm_call": 1500,
    "totals": {"llm_calls_avoided": 180, "tokens_saved": 270000, "judge_tokens_used": 3000, "net_tokens_saved": 267000},
    "classifiers": [
        {
            "classifier": "demo<script>x</script>",
            "state": "shadow",
            "shadow_telemetry": {
                "comparisons": 80, "agreements": 73, "disagreement_count": 7, "agreement_rate": 0.91,
                "resolved_disagreements": 7, "disagreement_wins": 5, "disagreement_losses": 2,
                "disagreement_win_rate": 0.71, "disagreement_loss_rate": 0.29,
                "false_negative_escapes": 2, "false_negative_escape_rate": 0.025,
            },
        },
        {"classifier": "sparse", "state": "shadow_pending", "shadow_telemetry": {}},
    ],
}


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime not installed")
def test_dashboard_operational_stat_blocks_tradeoff_and_shadow_views(tmp_path: Path) -> None:
    import json

    script = _extract_script(DASHBOARD_HTML)
    js_path = tmp_path / "dashboard.js"
    js_path.write_text(script, encoding="ascii")
    chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"
    (tmp_path / "loops.json").write_text(json.dumps(LOOPS_FIXTURE), encoding="utf-8")
    (tmp_path / "tokens.json").write_text(json.dumps(TOKENS_FIXTURE), encoding="utf-8")

    harness = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
const loops = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const tokens = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));

function makeEl(id) {
  return {
    id, innerHTML: "", textContent: "", className: "", value: "", attrs: {}, listeners: {},
    classList: { _set: new Set(), add(c) { this._set.add(c); }, remove(c) { this._set.delete(c); },
      toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); }, contains(c) { return this._set.has(c); } },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] || null; },
    addEventListener(type, fn, capture) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
    querySelectorAll() { return []; }
  };
}
const ids = [
  "poll-badge", "poll-label", "status", "poll-error",
  "kpi-version", "kpi-uptime", "kpi-warm", "kpi-warm-sub", "kpi-active", "kpi-active-sub",
  "kpi-preds", "kpi-preds-sub", "kpi-bottleneck", "kpi-bottleneck-sub",
  "res-meta", "gauge-grid", "bottleneck-bar", "runs-meta", "active-runs", "clf-filter", "runs-count",
  "pred-total", "savings-strip", "clf-meta", "classifiers-cards",
  "lb-badge", "lb-run-select", "lb-filter-seg", "lb-x-seg", "lb-meta", "lb-chart", "leaderboard-body",
  "lc-badge", "lc-clf-select", "lc-meta", "lc-diagnosis", "lc-chart", "lc-body", "kind-filters",
  "btn-pause", "btn-refresh",
  "ops-cards", "ops-cards-meta", "stage-strip", "tradeoff-body", "tradeoff-meta", "tradeoff-totals",
  "shadow-body", "shadow-meta"
];
const elements = {};
for (const id of ids) elements[id] = makeEl(id);
const tbodies = { "#runs tbody": makeEl("a"), "#predictions tbody": makeEl("b"), "#budgets tbody": makeEl("c"), "#recent tbody": makeEl("d") };

let mode = "populated";
const fetched = [];
const ctx = {
  window: {},
  document: { getElementById(id) { return elements[id] || null; }, querySelector(sel) { return tbodies[sel] || null; } },
  fetch: async (url, opts) => {
    fetched.push(url);
    assert(!opts || !opts.method || opts.method.toUpperCase() === "GET", "non-GET fetch attempted");
    const base = url.split("?")[0];
    if (mode === "loops-fail" && (base === "/api/dashboard/loops" || base === "/api/dashboard/token-efficiency")) throw new Error("loops down");
    let body = {};
    if (base === "/api/dashboard/loops") body = mode === "empty" ? { ledger_found: false, summary: { by_state: {} }, classifiers: [] } : loops;
    else if (base === "/api/dashboard/token-efficiency") body = mode === "empty" ? { persisted: false, totals: {}, classifiers: [] } : tokens;
    else if (base === "/api/dashboard/summary") body = { version: "0.2.3", uptime_s: 5, classifiers: [], predictions: { total_predictions: 0, classifiers: {}, recent: [] }, runs: { active: [], recent: [] }, resources: null };
    else if (base === "/api/dashboard/runs") body = { active: [], recent: [], sources: {} };
    else if (base === "/api/dashboard/resources") body = { bottleneck: null, resources: null };
    else if (base === "/api/dashboard/search") body = { run_key: null, leaderboard: [], pareto_frontier: [] };
    else if (base === "/api/dashboard/learning-curves") body = { classifier: null, diagnosis: "insufficient_data", points: [], classifiers: {} };
    return { ok: true, status: 200, json: async () => body };
  },
  setInterval() { return 1; },
  encodeURIComponent, Date, Math, Number, Object, Array, String, Promise, console, Set
};
vm.runInNewContext(code, ctx);
const api = ctx.window.__HC_DASH__;
assert(api && api.renderOpsCards && api.renderTradeoff && api.renderShadowGuard, "loop view renderers must be exposed");

function noXss(html, where) {
  for (const bad of ["<script>", "<img src=x", "<b>decisions", "<i>x</i>"]) {
    assert(!html.includes(bad), "unescaped " + bad + " in " + where);
  }
}

(async () => {
  await new Promise((r) => setTimeout(r, 50)); // let the startup refresh settle
  fetched.length = 0;
  await api.refresh(true);
  assert(fetched.includes("/api/dashboard/loops"), "loops endpoint not polled");
  assert(fetched.includes("/api/dashboard/token-efficiency"), "token-efficiency endpoint not polled");
  for (const ep of ["/api/dashboard/summary", "/api/dashboard/runs", "/api/dashboard/resources", "/metrics", "/api/dashboard/search", "/api/dashboard/learning-curves"]) {
    assert(fetched.includes(ep), "existing endpoint no longer polled: " + ep);
  }
  assert.strictEqual(elements["kpi-version"].textContent, "0.2.3");

  // six-field operational stat block
  const cards = elements["ops-cards"].innerHTML;
  assert.strictEqual((cards.match(/<article class="op-card/g) || []).length, 2);
  for (const label of [
    "1. state &amp; training status", "2. outcome", "3. error stance &amp; why",
    "4. operational error rate vs. status quo", "5. token &amp; runtime efficiency + gray-band fallback",
    "6. trust health &amp; rollback trigger"
  ]) assert(cards.includes(label), "missing stat block field: " + label);
  assert(cards.includes("offline training paused"));
  assert(cards.includes("why: paused: awaiting live shadow labels"));
  assert(cards.includes("precision-biased (minimize FPs)"));
  assert(cards.includes("recall-biased (minimize FNs)"));
  assert(cards.includes("a false alarm wakes the on-call"));
  assert(cards.includes("miss rate 14.0%") && cards.includes("vs status quo 22.0%"));
  assert(cards.includes("false alarms 10.0%"));
  assert(cards.includes("90.0%</span> resolved with zero LLM tokens"));
  assert(cards.includes("gray band escalated to LLM: 10.0%"));
  assert(cards.includes("gray-band items go to: escalate"));
  assert(cards.includes("hash_projection, artifact 48.0 KB, latency 1.3 ms") || cards.includes("artifact 48.0 KB"));
  assert(cards.includes("live volume 120, shadow volume 80; shadow agreement 91.0%"));
  assert(cards.includes("drift warning"));
  assert(cards.includes("rollback: Rollback if worst-slice delta"));
  assert(elements["stage-strip"].innerHTML.includes("shadow pending: 1"));
  assert(elements["ops-cards-meta"].textContent.includes("2 classifiers"));

  // sparse classifier: null metrics are reported as missing, never fake zeros
  const sparse = cards.slice(cards.indexOf('data-clf="sparse"'));
  assert(sparse.includes('miss rate</span> <span class="muted">not reported'));
  assert(sparse.includes("no served decisions recorded yet"));
  assert(sparse.includes("no rationale recorded"));
  assert(sparse.includes("No improvement-loop cycles recorded for this classifier."));

  // drill-down content
  assert(cards.includes('<details class="ml" data-clf="demo&lt;script&gt;x&lt;/script&gt;">'));
  assert(cards.includes("ML training &amp; improvement loop (2 cycles)"));
  assert(cards.includes("cycle-over-cycle progression"));
  assert(cards.includes("encoder / champion: <strong>linear_logistic_v2"));
  assert(cards.includes("calibration: <strong>platt"));
  assert(cards.includes("change vs prior cycle"));
  assert(cards.includes("delta vs status quo"));
  assert(cards.includes("+0.070"));
  assert(cards.includes("split cycle_2.train_sha256: bbbbbbbbbbbb"));
  assert(cards.includes("artifact cycle_2: dddddddddddd"));
  assert(cards.includes("data-limited"));
  assert(cards.includes("<svg"), "learning curve svg missing in drill-down");
  assert(cards.includes("pareto frontier"));

  // drill-down toggle survives the 3 s re-render
  const toggleHandlers = elements["ops-cards"].listeners["toggle"] || [];
  assert.strictEqual(toggleHandlers.length, 1, "toggle listener not wired");
  const fakeDetails = { open: true, getAttribute: () => "sparse", classList: { contains: (c) => c === "ml" } };
  toggleHandlers[0]({ target: fakeDetails });
  assert.strictEqual(api.state.openLoops["sparse"], true);
  api.renderLoopViews();
  assert(elements["ops-cards"].innerHTML.includes('<details class="ml" data-clf="sparse" open>'), "open drill-down lost on re-render");
  fakeDetails.open = false;
  toggleHandlers[0]({ target: fakeDetails });
  api.renderLoopViews();
  assert(!elements["ops-cards"].innerHTML.includes('<details class="ml" data-clf="sparse" open>'), "closed drill-down reopened");

  // token efficiency vs performance tradeoff
  const trade = elements["tradeoff-body"].innerHTML;
  assert(trade.includes('id="tradeoff-table"'));
  for (const h of ["LLM calls avoided", "zero-LLM share", "tokens saved", "F1 delta vs status quo", "precision", "recall", "miss rate change", "false-alarm change"]) {
    assert(trade.includes(h), "tradeoff missing column " + h);
  }
  assert(trade.includes(">180<") && trade.includes("90.0%") && trade.includes("270,000"));
  assert(trade.includes('0.880 <span class="muted">vs 0.810'));
  assert(trade.includes("+0.070"));
  assert(trade.includes("0.900") && trade.includes("0.860"));
  assert(trade.includes("saves tokens, no F1 loss"));
  assert(trade.includes("none yet"));
  const totals = elements["tradeoff-totals"].innerHTML;
  assert(totals.includes("LLM calls avoided: 180") && totals.includes("net tokens saved: 267,000"));
  assert(totals.includes("counters persist across restarts"));

  // shadow agreement and worst-slice guardrail
  const shadow = elements["shadow-body"].innerHTML;
  assert(shadow.includes('id="shadow-table"'));
  for (const h of ["status-quo agreement", "disagreements (wins / losses)", "false-negative escape", "pooled F1", "worst slice vs pooled", "guardrail"]) {
    assert(shadow.includes(h), "shadow view missing column " + h);
  }
  assert(shadow.includes("91.0%") && shadow.includes("80 shadow, 80 compared"));
  assert(shadow.includes("won/lost 5 / 2"));
  assert(shadow.includes("71.0% / 29.0%"));
  assert(shadow.includes("2.0%") && shadow.includes("2 escaped"));
  assert(shadow.includes("source_b&lt;i&gt;x&lt;/i&gt;"));
  assert(shadow.includes("-0.050") && shadow.includes("worse"));
  assert(shadow.includes("worst slice regressed"));
  assert(shadow.includes("no slices recorded") && shadow.includes("not measured"));

  for (const [html, where] of [[cards, "cards"], [trade, "tradeoff"], [shadow, "shadow"], [elements["stage-strip"].innerHTML, "strip"]]) noXss(html, where);
  assert(cards.includes("demo&lt;script&gt;x&lt;/script&gt;"));

  // calm palette: no crimson/red grade in the new views
  for (const html of [cards, trade, shadow]) assert(!/crimson/i.test(html), "red grade used in new views");

  // empty ledger
  mode = "empty";
  await api.refresh(true);
  assert(elements["ops-cards"].innerHTML.includes("No improvement-loop ledger found"));
  assert(elements["ops-cards-meta"].textContent.includes("no improvement-loop ledger found"));
  assert(elements["tradeoff-body"].innerHTML.includes("No token-efficiency or performance data reported yet."));
  assert(elements["shadow-body"].innerHTML.includes("No shadow-agreement or slice data reported yet."));

  // loops endpoint down: existing panels still render, new views say unavailable
  mode = "loops-fail";
  api.state.lastLoops = null;
  await api.refresh(true);
  assert(elements["poll-error"].textContent.includes("loops down"));
  assert.strictEqual(elements["kpi-version"].textContent, "0.2.3");
  assert(elements["ops-cards"].innerHTML.includes("unavailable"));

  console.log("NODE_LOOP_HARNESS_PASS");
})().catch((err) => { console.error(err); process.exit(1); });
"""
    harness_path = tmp_path / "harness_loops.js"
    harness_path.write_text(harness, encoding="utf-8")
    run = subprocess.run(
        ["node", str(harness_path), str(js_path), str(tmp_path / "loops.json"), str(tmp_path / "tokens.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, "node harness failed:\nSTDOUT:" + run.stdout + "\nSTDERR:" + run.stderr
    assert "NODE_LOOP_HARNESS_PASS" in run.stdout


def test_dashboard_new_views_are_ascii_and_get_only() -> None:
    raw = DASHBOARD_HTML.encode("ascii")
    assert b"sec-ops-cards" in raw
    script = _extract_script(DASHBOARD_HTML)
    assert "XMLHttpRequest" not in script
    assert "sendBeacon" not in script
