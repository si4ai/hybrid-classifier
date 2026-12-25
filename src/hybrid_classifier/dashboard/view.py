"""self-contained HTML view for GET /dashboard (inline CSS and JS, no external assets)."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>hc serve dashboard</title>
<style>
body { font-family: system-ui, sans-serif; margin: 1.5rem; background: #f7f7f8; color: #1d1d1f; }
h1 { font-size: 1.4rem; margin: 0 0 0.25rem 0; }
h2 { font-size: 1.05rem; margin: 0 0 0.5rem 0; }
.muted { color: #666; font-size: 0.85rem; }
section { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 0.75rem 1rem; margin: 0.75rem 0; }
table { border-collapse: collapse; width: 100%; font-size: 0.85rem; }
th, td { text-align: left; padding: 0.25rem 0.5rem; border-bottom: 1px solid #eee; vertical-align: top; }
th { background: #fafafa; }
.pill { display: inline-block; padding: 0 0.4rem; border-radius: 4px; background: #eef; }
.bad { background: #fde8e8; }
code { font-size: 0.8rem; }
</style>
</head>
<body>
<h1>hc serve dashboard</h1>
<div class="muted" id="status">loading...</div>

<section>
<h2>training and recipe-search runs</h2>
<table id="runs"><thead><tr><th>status</th><th>kind</th><th>classifier</th><th>decision</th><th>metrics or best recipe</th><th>bottleneck</th><th>finished</th></tr></thead><tbody></tbody></table>
</section>

<section>
<h2>classifiers and preset configuration</h2>
<table id="classifiers"><thead><tr><th>classifier</th><th>task</th><th>version</th><th>profile</th><th>preset</th><th>low</th><th>high</th><th>gray fallback</th><th>preferred error</th></tr></thead><tbody></tbody></table>
</section>

<section>
<h2>predictions and gray-zone escalation</h2>
<div class="muted" id="pred-total"></div>
<table id="predictions"><thead><tr><th>classifier</th><th>profile</th><th>preset</th><th>decisions</th><th>gray zone</th><th>gray-zone rate</th><th>escalated</th><th>escalation rate</th></tr></thead><tbody></tbody></table>
<h2>recent predictions</h2>
<table id="recent"><thead><tr><th>classifier</th><th>item</th><th>profile decisions</th></tr></thead><tbody></tbody></table>
</section>

<section>
<h2>resources</h2>
<table id="resources"><thead><tr><th>bottleneck</th><th>cpu %</th><th>ram used mb</th><th>ram total mb</th><th>disk free gb</th><th>open fds</th><th>gpu util %</th></tr></thead><tbody></tbody></table>
</section>

<script>
function cell(row, value) { var td = document.createElement("td"); td.textContent = value === null || value === undefined ? "-" : String(value); row.appendChild(td); }
function fill(id, rows) { var body = document.querySelector("#" + id + " tbody"); body.innerHTML = ""; rows.forEach(function (r) { body.appendChild(r); }); }
function short(obj) { if (obj === null || obj === undefined) return "-"; if (typeof obj !== "object") return String(obj); return JSON.stringify(obj); }
function runRow(run, status) {
  var tr = document.createElement("tr");
  cell(tr, status || run.status);
  cell(tr, run.kind);
  cell(tr, run.classifier);
  cell(tr, run.decision);
  var detail = run.best_recipe ? ("best " + (run.best_trial_id || "") + " " + short(run.best_recipe) + " " + short(run.metrics)) : short(run.metrics);
  cell(tr, detail);
  cell(tr, run.bottleneck);
  cell(tr, run.finished_at || run.started_at);
  return tr;
}
async function getJson(path) { var res = await fetch(path, {cache: "no-store"}); if (!res.ok) throw new Error(path + " " + res.status); return res.json(); }
async function refresh() {
  try {
    var summary = await getJson("/api/dashboard/summary");
    var runs = await getJson("/api/dashboard/runs");
    var rows = [];
    runs.active.forEach(function (r) { rows.push(runRow(r, "running")); });
    runs.recent.forEach(function (r) { rows.push(runRow(r)); });
    fill("runs", rows);
    var crows = [];
    summary.classifiers.forEach(function (c) {
      (c.profiles.length ? c.profiles : [{}]).forEach(function (p) {
        var tr = document.createElement("tr");
        cell(tr, c.classifier); cell(tr, c.task); cell(tr, c.artifact_version);
        cell(tr, p.profile); cell(tr, p.preset); cell(tr, p.low); cell(tr, p.high);
        cell(tr, p.gray_fallback); cell(tr, p.preferred_error);
        crows.push(tr);
      });
    });
    fill("classifiers", crows);
    var preds = summary.predictions;
    document.getElementById("pred-total").textContent = "served predictions since daemon start: " + preds.total_predictions;
    var prows = [];
    Object.keys(preds.classifiers).forEach(function (name) {
      var c = preds.classifiers[name];
      Object.keys(c.profiles).forEach(function (pname) {
        var p = c.profiles[pname];
        var tr = document.createElement("tr");
        cell(tr, name); cell(tr, pname); cell(tr, p.preset); cell(tr, p.decisions);
        cell(tr, p.gray_zone); cell(tr, p.gray_zone_rate); cell(tr, p.escalated); cell(tr, p.escalation_rate);
        prows.push(tr);
      });
    });
    fill("predictions", prows);
    fill("recent", preds.recent.map(function (r) {
      var tr = document.createElement("tr");
      cell(tr, r.classifier); cell(tr, r.item_id); cell(tr, short(r.profiles));
      return tr;
    }));
    var s = summary.resources;
    var rt = document.createElement("tr");
    cell(rt, summary.bottleneck); cell(rt, s.cpu_percent); cell(rt, s.ram_used_mb); cell(rt, s.ram_total_mb);
    cell(rt, s.disk_free_gb); cell(rt, s.open_fds); cell(rt, s.gpu_util_percent);
    fill("resources", [rt]);
    document.getElementById("status").textContent = "version " + summary.version + ", uptime " + summary.uptime_s + " s, refreshed " + new Date().toLocaleTimeString();
  } catch (err) {
    document.getElementById("status").textContent = "refresh failed: " + err.message;
  }
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""
