"""hc-loops-ledger/1 reader and operational stat block builder for the hc serve dashboard."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

from hybrid_classifier.dashboard.stats import (
    DEFAULT_AVG_TOKENS_PER_LLM_CALL,
    ROLLOUT_STAGES,
    normalize_stage,
)

LEDGER_SCHEMA = "hc-loops-ledger/1"
ENV_LEDGER_PATH = "HC_LOOPS_LEDGER"
DEFAULT_SHARED_LEDGER = Path("/workspace/hc-loops/ledger.json")


def find_ledger_path(state_dir: Path, explicit_path: str | Path | None = None) -> Path | None:
    """locate the hc-loops-ledger/1 file from explicit path, env var, state_dir, or default."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_val = os.environ.get(ENV_LEDGER_PATH)
    if env_val:
        candidates.append(Path(env_val))
    candidates.append(state_dir / "dashboard" / "ledger.json")
    candidates.append(state_dir / "ledger.json")
    if explicit_path is None and not env_val:
        candidates.append(DEFAULT_SHARED_LEDGER)
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_loops_ledger(
    state_dir: Path, explicit_path: str | Path | None = None
) -> tuple[Path | None, dict[str, Any] | None]:
    """read and validate a hc-loops-ledger/1 JSON document."""
    path = find_ledger_path(state_dir, explicit_path)
    if path is None:
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return path, None
    if not isinstance(data, dict):
        return path, None
    return path, data


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")
_PROFILE_WORDS = ("precision", "recall", "balanced")
_F1_KEYS = ("test_micro_f1", "micro_f1", "heldout_micro_f1", "f1", "argmax_micro_f1")
_PRECISION_KEYS = ("precision", "test_precision", "pos_precision", "pos_p")
_RECALL_KEYS = ("recall", "test_recall", "pos_recall", "pos_r")
_SKIP_CONTAINER_WORDS = (
    "baseline",
    "status_quo",
    "rescored",
    "champion",
    "previous",
    "prior",
    "val",
    "oof",
    "keyword",
    "heuristic",
    "rule",
    "delta",
    "errors",
    "per_source",
    "per_dataset",
    "per_class",
    "fixed",
    "at_050",
    "shadow",
    "live",
)
_ARTIFACT_PATH_KEYS = (
    "candidate_path",
    "candidate_path_not_promoted",
    "artifact_path",
    "artifact",
    "candidate_dir",
    "path",
)
_SPLIT_WORDS = ("split", "dataset", "heldout", "train", "val", "test")
_NOT_SPLIT_WORDS = ("rule", "prereg", "representation", "artifact", "audit")


def _first_float(row: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return None


def _profile_word(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    for word in _PROFILE_WORDS:
        if text.startswith(word):
            return word
    found = [word for word in _PROFILE_WORDS if word in text]
    return found[0] if len(found) == 1 else None


def _metric_row(row: Mapping[str, Any]) -> dict[str, float | None] | None:
    f1 = _first_float(row, _F1_KEYS)
    if f1 is None:
        return None
    return {
        "f1": f1,
        "precision": _first_float(row, _PRECISION_KEYS),
        "recall": _first_float(row, _RECALL_KEYS),
    }


def _heldout_candidates(cyc: Mapping[str, Any]) -> list[tuple[str | None, dict[str, float | None]]]:
    """held-out test metric rows nested under a cycle, tagged by operating profile when named."""
    out: list[tuple[str | None, dict[str, float | None]]] = []
    for key, value in cyc.items():
        kl = str(key).lower()
        if not isinstance(value, dict):
            if (
                kl in ("reload_verified_gold_micro_f1",)
                and _as_float(value) is not None
            ):
                out.append((None, {"f1": _as_float(value), "precision": None, "recall": None}))
            continue
        is_eval_tracks = kl == "eval_tracks"
        is_test = (
            kl.startswith(("test", "heldout"))
            or kl in ("balanced_test", "recall_biased_test")
            or "test_eval" in kl
        )
        if not is_eval_tracks and not is_test:
            continue
        if not is_eval_tracks and any(
            word in kl.replace("eval", "") for word in _SKIP_CONTAINER_WORDS
        ):
            continue
        if is_eval_tracks:
            gold = [
                (sk, sv)
                for sk, sv in value.items()
                if isinstance(sv, dict) and "heldout_gold" in str(sk).lower()
            ]
            for sk, sv in gold:
                row = _metric_row(sv)
                if row is None and _as_float(sv.get("new_candidate_micro_f1")) is not None:
                    row = {
                        "f1": _as_float(sv.get("new_candidate_micro_f1")),
                        "precision": _as_float(sv.get("new_candidate_precision")),
                        "recall": _as_float(sv.get("new_candidate_recall")),
                    }
                if row is not None:
                    out.append((None, row))
            continue
        own = _metric_row(value)
        if own is not None:
            out.append((_profile_word(kl), own))
            continue
        for sk, sv in value.items():
            if not isinstance(sv, dict):
                continue
            skl = str(sk).lower()
            if any(word in skl for word in ("multilabel", "rescored", "baseline")):
                continue
            if "single_label" in skl:
                row = _metric_row(sv)
                if row is not None:
                    out.append(("single_label", row))
                continue
            row = _metric_row(sv)
            if row is not None:
                out.append((_profile_word(skl) or _profile_word(kl), row))
    return out


def _champion_names(ledger_entry: Mapping[str, Any] | None) -> set[str]:
    names: set[str] = set()
    if not ledger_entry:
        return names
    best = ledger_entry.get("best")
    if isinstance(best, dict) and best.get("cycle") is not None:
        raw = best.get("cycle")
        names.add(str(raw))
        if isinstance(raw, int) or (isinstance(raw, str) and raw.isdigit()):
            names.add(f"cycle_{raw}")
    if ledger_entry.get("champion_cycle") is not None:
        names.add(str(ledger_entry["champion_cycle"]))
    return names


def _is_champion_cycle(cyc: Mapping[str, Any], champions: set[str]) -> bool:
    name = str(cyc.get("cycle") or "")
    if not name:
        return False
    for champ in champions:
        if name == champ or name.startswith(champ + "_"):
            return True
    return False


def _best_f1(ledger_entry: Mapping[str, Any] | None) -> float | None:
    best = (ledger_entry or {}).get("best")
    if not isinstance(best, dict):
        return None
    for key in ("test_micro_f1", "micro_f1", "scout_gold_150_micro_f1", "heldout_balanced_micro_f1"):
        value = _as_float(best.get(key))
        if value is not None:
            return value
    return None


def _champion_profile_from_best_f1(ledger_entry: Mapping[str, Any] | None) -> str | None:
    """profile whose nested held-out micro-F1 on the champion cycle equals best test micro-F1."""
    if not ledger_entry:
        return None
    best_f1 = _best_f1(ledger_entry)
    champ = _champion_cycle(ledger_entry)
    if best_f1 is None or champ is None:
        return None
    tags = {tag for tag, row in _heldout_candidates(champ) if row["f1"] == best_f1 and tag}
    return tags.pop() if len(tags) == 1 else None


def _default_profile(ledger_entry: Mapping[str, Any] | None) -> str | None:
    best = (ledger_entry or {}).get("best")
    if isinstance(best, dict):
        word = _profile_word(best.get("profile"))
        if word:
            return word
        inferred = _champion_profile_from_best_f1(ledger_entry)
        if inferred:
            return inferred
    cycles = (ledger_entry or {}).get("cycles")
    if isinstance(cycles, list):
        for cyc in reversed(cycles):
            if isinstance(cyc, dict):
                word = _profile_word(cyc.get("profile"))
                if word:
                    return word
    return None


def _cycle_metrics(
    cyc: Mapping[str, Any],
    ledger_entry: Mapping[str, Any] | None,
) -> dict[str, float | None]:
    """test micro-F1, precision, and recall for one cycle, reading nested held-out blocks."""
    top = {
        "f1": _as_float(cyc.get("test_micro_f1", cyc.get("micro_f1"))),
        "precision": _first_float(cyc, ("precision", "test_precision", "pos_precision")),
        "recall": _first_float(cyc, ("recall", "test_recall", "pos_recall")),
    }
    if top["f1"] is not None and top["precision"] is not None and top["recall"] is not None:
        return top
    candidates = _heldout_candidates(cyc)
    chosen: dict[str, float | None] | None = None
    if candidates:
        champions = _champion_names(ledger_entry)
        best_f1 = _best_f1(ledger_entry)
        if best_f1 is not None and _is_champion_cycle(cyc, champions):
            matches = [row for _, row in candidates if row["f1"] == best_f1]
            if matches:
                chosen = matches[0]
        if chosen is None:
            profile = _profile_word(cyc.get("profile")) or _default_profile(ledger_entry)
            if profile:
                matches = [row for tag, row in candidates if tag == profile]
                if matches:
                    chosen = matches[0]
        if chosen is None:
            distinct = {row["f1"] for _, row in candidates}
            if len(candidates) == 1 or len(distinct) == 1:
                chosen = candidates[0][1]
        if chosen is None:
            balanced = [row for tag, row in candidates if tag == "balanced"]
            if balanced:
                chosen = balanced[0]
        if chosen is None:
            untagged = [row for tag, row in candidates if tag is None]
            if len(untagged) == 1:
                chosen = untagged[0]
    if chosen is None:
        return top
    if top["f1"] is not None:
        same = [row for _, row in candidates if row["f1"] == top["f1"]]
        chosen = same[0] if same else None
        if chosen is None:
            return top
    return {
        "f1": top["f1"] if top["f1"] is not None else chosen["f1"],
        "precision": top["precision"] if top["precision"] is not None else chosen["precision"],
        "recall": top["recall"] if top["recall"] is not None else chosen["recall"],
    }


def _rates_from_counts(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """miss rate and false-alarm rate from tp/fp/fn counts (false alarm = share of flags not relevant)."""
    tp = row.get("tp")
    fp = row.get("fp")
    fn = row.get("fn")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (tp, fp, fn)):
        return None, None
    miss = round(fn / (tp + fn), 4) if tp + fn else None
    false_alarm = round(fp / (tp + fp), 4) if tp + fp else None
    return miss, false_alarm


def _rates_from_metric_row(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
    miss = _as_float(row.get("miss_rate"))
    false_alarm = _as_float(row.get("false_alarm_rate"))
    if miss is None and _as_float(row.get("miss_rate_pct")) is not None:
        miss = round(float(row["miss_rate_pct"]) / 100.0, 4)
    if false_alarm is None and _as_float(row.get("false_alarm_rate_pct")) is not None:
        false_alarm = round(float(row["false_alarm_rate_pct"]) / 100.0, 4)
    precision = _first_float(row, _PRECISION_KEYS)
    recall = _first_float(row, _RECALL_KEYS)
    if miss is None and recall is not None:
        miss = round(1.0 - recall, 4)
    if false_alarm is None and precision is not None:
        false_alarm = round(1.0 - precision, 4)
    if miss is None or false_alarm is None:
        counts = row.get("confusion") if isinstance(row.get("confusion"), dict) else row
        c_miss, c_far = _rates_from_counts(counts)
        miss = miss if miss is not None else c_miss
        false_alarm = false_alarm if false_alarm is not None else c_far
    return miss, false_alarm


def _status_quo_rates(
    ledger_entry: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    """status-quo miss rate, false-alarm rate, and held-out micro-F1 from the ledger status_quo block."""
    if not ledger_entry:
        return None, None, None
    sq = ledger_entry.get("status_quo")
    rows: list[Mapping[str, Any]] = []
    if isinstance(sq, dict):
        rows.append(sq)
    cycles = ledger_entry.get("cycles")
    if isinstance(cycles, list):
        for cyc in reversed(cycles):
            if not isinstance(cyc, dict):
                continue
            for key, value in cyc.items():
                kl = str(key).lower()
                if isinstance(value, dict) and kl.startswith("status_quo") and "test" in kl:
                    rows.append(value)
            for key in ("keyword_baseline_test", "rule_baseline_test", "rule_baseline"):
                kb = cyc.get(key)
                if isinstance(kb, dict) and sq is None:
                    rows.append(kb)
    profile = _default_profile(ledger_entry)
    baselines = set()
    if isinstance(cycles, list):
        for cyc in cycles:
            if isinstance(cyc, dict):
                base = _as_float(cyc.get("baseline_micro_f1"))
                if base is not None:
                    baselines.add(base)
    for row in rows:
        miss, far = _rates_from_metric_row(row)
        f1 = _first_float(row, ("test_micro_f1", "heldout_micro_f1", "micro_f1"))
        if miss is not None or far is not None:
            return miss, far, f1
        nested = [(k, v) for k, v in row.items() if isinstance(v, dict)]
        if not nested:
            continue
        picked: Mapping[str, Any] | None = None
        if profile:
            for k, v in nested:
                if _profile_word(k) == profile:
                    picked = v
                    break
        ambiguous = False
        if picked is None and baselines:
            matched = [
                v
                for _, v in nested
                if _first_float(v, ("micro_f1", "test_micro_f1")) in baselines
            ]
            if len(matched) == 1:
                picked = matched[0]
            elif len(matched) > 1:
                ambiguous = True
        if picked is None and not ambiguous:
            heuristic = [v for k, v in nested if "heuristic" in str(k).lower() and "broad" not in str(k).lower()]
            if len(heuristic) == 1:
                picked = heuristic[0]
        if ambiguous:
            continue
        if picked is None and len(nested) == 1:
            picked = nested[0][1]
        if picked is not None:
            miss, far = _rates_from_metric_row(picked)
            f1 = f1 if f1 is not None else _first_float(picked, ("test_micro_f1", "micro_f1"))
            if miss is not None or far is not None or f1 is not None:
                return miss, far, f1
    return None, None, None


def _champion_cycle(ledger_entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    cycles = ledger_entry.get("cycles")
    if not isinstance(cycles, list):
        return None
    champions = _champion_names(ledger_entry)
    found = None
    for cyc in cycles:
        if isinstance(cyc, dict) and _is_champion_cycle(cyc, champions):
            found = cyc
    if found is not None:
        return found
    prefixes = set()
    for champ in champions:
        m = re.match(r"cycle_?(\d+)", champ)
        if m:
            prefixes.add(m.group(1))
    matches = []
    for cyc in cycles:
        if not isinstance(cyc, dict):
            continue
        m = re.match(r"cycle_?(\d+)", str(cyc.get("cycle") or ""))
        if m and m.group(1) in prefixes:
            matches.append(cyc)
    return matches[0] if len(matches) == 1 else None


def _judge_router_rates(
    ledger_entry: Mapping[str, Any],
) -> tuple[tuple[float | None, float | None] | None, tuple[float | None, float | None] | None]:
    """standalone model and gray-band status-quo rates recorded side by side on the champion cycle."""
    champ = _champion_cycle(ledger_entry)
    if champ is None:
        return None, None
    for value in champ.values():
        if not isinstance(value, dict):
            continue
        model = value.get("test_standalone")
        base = value.get("test_gray_baseline")
        if isinstance(model, dict) and isinstance(base, dict):
            return _rates_from_metric_row(model), _rates_from_metric_row(base)
    return None, None


def _is_absolute_recorded_path(path_value: Any) -> bool:
    """true for absolute POSIX or Windows paths recorded in a ledger entry."""
    if not isinstance(path_value, str) or not path_value:
        return False
    return Path(path_value).is_absolute() or PureWindowsPath(path_value).is_absolute()


def _manifest_sha256(path_value: Any) -> str | None:
    if not _is_absolute_recorded_path(path_value):
        return None
    base = Path(path_value)
    for candidate in (base / "manifest.json", base / "current" / "manifest.json"):
        sha = _read_manifest_sha256(candidate)
        if sha is not None:
            return sha
    return None


def _read_manifest_sha256(candidate: Path) -> str | None:
    try:
        if not candidate.is_file():
            return None
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):
        sha = data.get("manifest_sha256")
        if isinstance(sha, str) and _HEX_RE.match(sha):
            return sha
    return None


def _member_manifest_hashes(path_value: Any) -> dict[str, str]:
    """manifest hashes of ensemble members stored under <candidate>/members/<member>/artifacts/."""
    out: dict[str, str] = {}
    if not _is_absolute_recorded_path(path_value):
        return out
    members = Path(path_value) / "members"
    try:
        if not members.is_dir():
            return out
        children = sorted(p for p in members.iterdir() if p.is_dir())
    except OSError:
        return out
    for child in children:
        artifacts = child / "artifacts"
        if not artifacts.is_dir():
            continue
        for manifest in sorted(artifacts.glob("*/*/manifest.json")):
            if manifest.parent.name == "current":
                continue
            sha = _read_manifest_sha256(manifest)
            if sha is not None:
                out[child.name] = sha
                break
    return out


def _artifact_paths(row: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for key in _ARTIFACT_PATH_KEYS:
        value = row.get(key)
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict) and isinstance(value.get("path"), str) and key != "path":
            out.append(value["path"])
    cand = row.get("candidate")
    if isinstance(cand, dict):
        for key in ("artifact_path", "path", "dir"):
            if isinstance(cand.get(key), str):
                out.append(cand[key])
    elif isinstance(cand, str):
        out.append(cand)
    return out


def _collect_split_hashes(
    obj: Any, prefix: str, out: dict[str, Any], depth: int = 0, parent_hashed: bool = False
) -> None:
    if depth > 4 or not isinstance(obj, dict):
        return
    for key, value in obj.items():
        kl = str(key).lower()
        label = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, str):
            if (
                _HEX_RE.match(value)
                and ("sha" in kl or "hash" in kl or parent_hashed)
                and any(word in label.lower() for word in _SPLIT_WORDS)
                and not any(word in label.lower() for word in _NOT_SPLIT_WORDS)
            ):
                out[label] = value
        elif isinstance(value, dict) and (
            parent_hashed
            or any(word in kl for word in ("split", "hash", "sha", "dataset"))
            or any(word in prefix.lower().split(".") for word in ("splits", "split"))
        ):
            _collect_split_hashes(
                value, label, out, depth + 1, parent_hashed or "sha" in kl or "hash" in kl
            )


def _resolve_state(
    ledger_entry: Mapping[str, Any] | None,
    pred_entry: Mapping[str, Any] | None,
    catalog_row: Mapping[str, Any] | None,
) -> str:
    if pred_entry and pred_entry.get("stage") in ROLLOUT_STAGES and pred_entry.get("stage") != "default":
        return str(pred_entry["stage"])
    if ledger_entry:
        raw = str(ledger_entry.get("status") or "").strip().lower()
        if raw in ROLLOUT_STAGES:
            return raw
        if ledger_entry.get("live_shadow") is True:
            return "shadow"
        if ledger_entry.get("shadow_pending") is True:
            return "shadow_pending"
        if "shadow" in raw:
            return "shadow_pending"
        if "remeasure" in raw:
            return "remeasure"
        if "active" in raw or "live" in raw:
            return "active"
        if "train" in raw or "debug" in raw:
            return "training"
    if catalog_row and catalog_row.get("artifact_version"):
        return "active"
    return "default"


def _resolve_training_status(ledger_entry: Mapping[str, Any] | None) -> dict[str, Any]:
    if not ledger_entry:
        return {
            "mode": "paused",
            "reason": "no improvement loop ledger entry",
            "raw": "untracked",
        }
    offline = str(ledger_entry.get("offline_training") or "").strip()
    tstatus = str(ledger_entry.get("training_status") or "").strip()
    not_live = str(ledger_entry.get("not_live_shadow_reason") or "").strip()
    combined = f"{offline} {tstatus}".lower()
    if "active" in combined or "running" in combined:
        mode = "active"
    elif "pause" in combined or "await" in combined or "stop" in combined or "hold" in combined:
        mode = "paused"
    else:
        status_raw = str(ledger_entry.get("status") or "").lower()
        mode = "active" if status_raw == "training" else "paused"

    reason = tstatus or offline or not_live or str(ledger_entry.get("status") or "idle")
    return {
        "mode": mode,
        "reason": reason,
        "raw": tstatus or offline or str(ledger_entry.get("status") or "idle"),
    }


def _resolve_error_stance(
    catalog_row: Mapping[str, Any] | None,
    ledger_entry: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if ledger_entry and isinstance(ledger_entry.get("error_stance"), dict):
        es = ledger_entry["error_stance"]
        target = str(es.get("target") or "balanced")
        minimize = str(
            es.get("minimize")
            or (
                "false_positives"
                if target == "precision_biased"
                else "false_negatives"
                if target == "recall_biased"
                else "balanced"
            )
        )
        return {
            "target": target,
            "minimize": minimize,
            "rationale": str(es.get("rationale") or ""),
        }

    default_prof = None
    if catalog_row:
        dname = catalog_row.get("default_profile")
        for prof in catalog_row.get("profiles") or []:
            if prof.get("profile") == dname:
                default_prof = prof
                break
        if default_prof is None and catalog_row.get("profiles"):
            default_prof = catalog_row["profiles"][0]

    preset = None
    rationale = ""
    if default_prof:
        preset = str(default_prof.get("preset") or "")
        rationale = str(default_prof.get("rationale") or "")
    elif ledger_entry:
        cycles = ledger_entry.get("cycles")
        if isinstance(cycles, list) and cycles:
            preset = str(cycles[-1].get("profile") or "")

    if preset == "precision":
        return {
            "target": "precision_biased",
            "minimize": "false_positives",
            "rationale": rationale
            or "Precision-biased operating point minimizes false alarms and spurious triggers.",
        }
    if preset == "recall":
        return {
            "target": "recall_biased",
            "minimize": "false_negatives",
            "rationale": rationale
            or "Recall-biased operating point minimizes missed relevant items.",
        }
    return {
        "target": "balanced",
        "minimize": "balanced",
        "rationale": rationale
        or "balanced operating point weights false positives and false negatives equally.",
    }


def extract_worst_slice(
    ledger_entry: Mapping[str, Any] | None,
    *,
    state_dir: Path | None = None,
    classifier: str | None = None,
) -> dict[str, Any]:
    """extract worst per-slice/per-source delta alongside pooled score."""
    slices_out: list[dict[str, Any]] = []
    pooled_f1: float | None = None

    if ledger_entry:
        ws = ledger_entry.get("worst_slice")
        if isinstance(ws, dict):
            delta = _as_float(ws.get("worst_slice_delta", ws.get("delta")))
            return {
                "slice_key": ws.get("slice_key") or ws.get("slice"),
                "pooled_f1": _as_float(ws.get("pooled_f1")),
                "worst_slice_f1": _as_float(ws.get("worst_slice_f1", ws.get("f1"))),
                "worst_slice_delta": delta,
                "regressed": bool(delta is not None and delta < 0.0),
                "slices": ws.get("slices") if isinstance(ws.get("slices"), list) else [],
            }

        best = ledger_entry.get("best")
        if isinstance(best, dict):
            pooled_f1 = _as_float(best.get("test_micro_f1", best.get("micro_f1")))

        cycles = ledger_entry.get("cycles")
        latest_cycle = cycles[-1] if isinstance(cycles, list) and cycles else None
        if isinstance(latest_cycle, dict):
            if pooled_f1 is None:
                pooled_f1 = _as_float(latest_cycle.get("test_micro_f1", latest_cycle.get("micro_f1")))
            raw_slices = (
                latest_cycle.get("slices")
                or latest_cycle.get("per_slice")
                or latest_cycle.get("eval_tracks")
            )
            if isinstance(raw_slices, dict):
                for skey, sval in sorted(raw_slices.items()):
                    if isinstance(sval, dict):
                        f1 = _as_float(
                            sval.get("micro_f1", sval.get("test_micro_f1", sval.get("f1")))
                        )
                        base = _as_float(
                            sval.get("baseline_micro_f1", sval.get("baseline_f1"))
                        )
                        delta = _as_float(sval.get("delta"))
                        if delta is None and f1 is not None and base is not None:
                            delta = round(f1 - base, 4)
                        elif delta is None and f1 is not None and pooled_f1 is not None:
                            delta = round(f1 - pooled_f1, 4)
                        slices_out.append(
                            {
                                "slice": str(skey),
                                "f1": f1,
                                "baseline_f1": base,
                                "delta": delta,
                            }
                        )
            elif isinstance(raw_slices, list):
                for row in raw_slices:
                    if isinstance(row, dict):
                        f1 = _as_float(row.get("micro_f1", row.get("f1")))
                        base = _as_float(row.get("baseline_micro_f1", row.get("baseline_f1")))
                        delta = _as_float(row.get("delta"))
                        if delta is None and f1 is not None and base is not None:
                            delta = round(f1 - base, 4)
                        slices_out.append(
                            {
                                "slice": str(row.get("slice") or row.get("name") or "unknown"),
                                "f1": f1,
                                "baseline_f1": base,
                                "delta": delta,
                            }
                        )

    if not slices_out and state_dir is not None and classifier:
        eval_slices_path = state_dir / classifier / "eval_slices.json"
        if eval_slices_path.is_file():
            try:
                raw = json.loads(eval_slices_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = None
            if isinstance(raw, dict):
                if pooled_f1 is None:
                    pooled_f1 = _as_float(raw.get("pooled_f1", raw.get("micro_f1")))
                for skey, sval in sorted((raw.get("slices") or {}).items()):
                    if isinstance(sval, dict):
                        f1 = _as_float(sval.get("micro_f1", sval.get("f1")))
                        base = _as_float(sval.get("baseline_micro_f1", sval.get("baseline_f1")))
                        delta = _as_float(sval.get("delta"))
                        if delta is None and f1 is not None and base is not None:
                            delta = round(f1 - base, 4)
                        slices_out.append(
                            {"slice": str(skey), "f1": f1, "baseline_f1": base, "delta": delta}
                        )

    scored = [s for s in slices_out if s.get("delta") is not None]
    if scored:
        worst = min(scored, key=lambda s: float(s["delta"]))
        delta_val = _as_float(worst["delta"])
        return {
            "slice_key": worst["slice"],
            "pooled_f1": pooled_f1,
            "worst_slice_f1": worst.get("f1"),
            "worst_slice_delta": delta_val,
            "regressed": bool(delta_val is not None and delta_val < 0.0),
            "slices": slices_out,
        }
    return {
        "slice_key": None,
        "pooled_f1": pooled_f1,
        "worst_slice_f1": None,
        "worst_slice_delta": None,
        "regressed": False,
        "slices": slices_out,
    }


def _extract_operational_errors(ledger_entry: Mapping[str, Any] | None) -> dict[str, Any]:
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    baseline_f1: float | None = None
    f1_delta: float | None = None
    sq_miss: float | None = None
    sq_far: float | None = None
    miss_rate_direct: float | None = None
    far_direct: float | None = None

    if ledger_entry:
        best = ledger_entry.get("best")
        if isinstance(best, dict):
            f1 = _as_float(best.get("test_micro_f1", best.get("micro_f1")))
        cycles = ledger_entry.get("cycles")
        if isinstance(cycles, list) and cycles:
            latest = cycles[-1]
            if isinstance(latest, dict):
                precision = _as_float(latest.get("precision"))
                recall = _as_float(latest.get("recall"))
                if f1 is None:
                    f1 = _as_float(latest.get("test_micro_f1", latest.get("micro_f1")))
                baseline_f1 = _as_float(latest.get("baseline_micro_f1", latest.get("baseline_f1")))
                f1_delta = _as_float(latest.get("delta"))
                sq_miss = _as_float(latest.get("status_quo_miss_rate"))
                sq_far = _as_float(latest.get("status_quo_false_alarm_rate"))
                if precision is None or recall is None:
                    source = latest
                    if precision is None and recall is None:
                        champion = _champion_cycle(ledger_entry)
                        if champion is not None:
                            source = champion
                    nested = _cycle_metrics(source, ledger_entry)
                    if precision is None:
                        precision = nested["precision"]
                    if recall is None:
                        recall = nested["recall"]
            if precision is None or recall is None:
                best_row = best if isinstance(best, dict) else {}
                if precision is None:
                    precision = _first_float(best_row, _PRECISION_KEYS)
                if recall is None:
                    recall = _first_float(best_row, _RECALL_KEYS)
            model_pair, base_pair = _judge_router_rates(ledger_entry)
            if precision is None and recall is None and model_pair is not None:
                miss_rate_direct, far_direct = model_pair
            else:
                miss_rate_direct, far_direct = None, None
            if sq_miss is None or sq_far is None:
                sq_m, sq_f, sq_f1 = _status_quo_rates(ledger_entry)
                if sq_miss is None:
                    sq_miss = sq_m
                if sq_far is None:
                    sq_far = sq_f
                if baseline_f1 is None:
                    baseline_f1 = sq_f1
                if (sq_miss is None or sq_far is None) and base_pair is not None:
                    if sq_miss is None:
                        sq_miss = base_pair[0]
                    if sq_far is None:
                        sq_far = base_pair[1]
        op_err = ledger_entry.get("operational_errors")
        if isinstance(op_err, dict):
            sq_miss = _as_float(op_err.get("status_quo_miss_rate")) or sq_miss
            sq_far = _as_float(op_err.get("status_quo_false_alarm_rate")) or sq_far

    if f1_delta is None and f1 is not None and baseline_f1 is not None:
        f1_delta = round(f1 - baseline_f1, 4)

    miss_rate = round(1.0 - recall, 4) if recall is not None else None
    false_alarm_rate = round(1.0 - precision, 4) if precision is not None else None
    if miss_rate is None and recall is None and precision is None:
        miss_rate = miss_rate_direct
    if false_alarm_rate is None and recall is None and precision is None:
        false_alarm_rate = far_direct
    miss_delta = (
        round(miss_rate - sq_miss, 4)
        if miss_rate is not None and sq_miss is not None
        else None
    )
    far_delta = (
        round(false_alarm_rate - sq_far, 4)
        if false_alarm_rate is not None and sq_far is not None
        else None
    )
    return {
        "miss_rate": miss_rate,
        "false_alarm_rate": false_alarm_rate,
        "status_quo_miss_rate": sq_miss,
        "status_quo_false_alarm_rate": sq_far,
        "miss_rate_delta": miss_delta,
        "false_alarm_rate_delta": far_delta,
        "f1": f1,
        "baseline_f1": baseline_f1,
        "f1_delta": f1_delta,
        "precision": precision,
        "recall": recall,
    }


def _drift_badge(shadow: Mapping[str, Any], worst_slice: Mapping[str, Any], live_volume: int) -> str:
    if worst_slice.get("regressed"):
        return "degraded"
    fn_escape = shadow.get("false_negative_escape_rate")
    if isinstance(fn_escape, (int, float)) and fn_escape > 0.15:
        return "degraded"
    agreement = shadow.get("agreement_rate")
    if isinstance(agreement, (int, float)):
        if agreement < 0.70:
            return "watch"
        return "ok"
    if live_volume > 0:
        return "ok"
    return "no_data"


def _precheck_summary(catalog_row: Mapping[str, Any] | None, ledger_entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """pass through recorded precheck counts (caught, pass_to_hc, combined) when present."""

    candidates: list[Any] = []
    if isinstance(catalog_row, Mapping):
        candidates.append(catalog_row.get("precheck"))
    if isinstance(ledger_entry, Mapping):
        candidates.append(ledger_entry.get("precheck"))
        cycles = ledger_entry.get("cycles")
        if isinstance(cycles, list):
            for cyc in reversed(cycles):
                if isinstance(cyc, Mapping):
                    candidates.append(cyc.get("precheck"))
    for src in candidates:
        if not isinstance(src, Mapping) or not src:
            continue
        out: dict[str, Any] = {}
        for key in ("caught", "pass_to_hc", "combined"):
            if key in src and src[key] is not None:
                out[key] = src[key]
        if out:
            return out
    return None


def _bundle_runtime_format(
    catalog_row: Mapping[str, Any] | None,
    ledger_entry: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """pass through standalone bundle export/runtime format when recorded."""

    blobs: list[Mapping[str, Any]] = []

    def _add(src: Any) -> None:
        if not isinstance(src, Mapping):
            return
        blobs.append(src)
        for key in ("stat_block", "manifest", "bundle", "export"):
            nested = src.get(key)
            if isinstance(nested, Mapping):
                blobs.append(nested)

    _add(catalog_row)
    _add(ledger_entry)
    if isinstance(ledger_entry, Mapping):
        cycles = ledger_entry.get("cycles")
        if isinstance(cycles, list) and cycles and isinstance(cycles[-1], Mapping):
            _add(cycles[-1])

    out: dict[str, Any] = {}
    aliases = (
        ("bundle_format", "format"),
        ("export_format", "format"),
        ("model_file", "model_file"),
        ("artifact_type", "artifact_type"),
        ("runtime_hint", "runtime"),
        ("runtime_target", "runtime"),
        ("hardware_target", "target"),
        ("target", "target"),
    )
    for blob in blobs:
        for src_key, dest in aliases:
            value = blob.get(src_key)
            if dest not in out and isinstance(value, str) and value.strip():
                out[dest] = value.strip()
    if "model_file" not in out:
        artifact_type = str(out.get("artifact_type") or "")
        if artifact_type == "linear_classifier":
            out["model_file"] = "head_linear.json"
        elif artifact_type == "onnx_classifier":
            out["model_file"] = "model.onnx"
    model_file = out.get("model_file")
    if model_file in ("head.json", "head_linear.json"):
        out.setdefault("runtime", "blas_linear")
        out.setdefault("target", "cpu")
    elif model_file == "model.onnx":
        out.setdefault("runtime", "onnxruntime-gpu" if out.get("target") == "gpu" else "onnxruntime-cpu")
    return out or None


def build_operational_stat_block(
    classifier: str,
    *,
    catalog_row: Mapping[str, Any] | None = None,
    ledger_entry: Mapping[str, Any] | None = None,
    pred_entry: Mapping[str, Any] | None = None,
    state_dir: Path | None = None,
    avg_tokens_per_llm_call: int = DEFAULT_AVG_TOKENS_PER_LLM_CALL,
) -> dict[str, Any]:
    """assemble the top-level operational stat block for one classifier."""
    state = _resolve_state(ledger_entry, pred_entry, catalog_row)
    training_status = _resolve_training_status(ledger_entry)
    error_stance = _resolve_error_stance(catalog_row, ledger_entry)
    operational_errors = _extract_operational_errors(ledger_entry)
    worst_slice = extract_worst_slice(ledger_entry, state_dir=state_dir, classifier=classifier)

    outcome = ""
    if ledger_entry and ledger_entry.get("outcome"):
        outcome = str(ledger_entry["outcome"])
    elif catalog_row and catalog_row.get("profiles"):
        outcome = str(catalog_row["profiles"][0].get("rationale") or "")
    if not outcome:
        outcome = f"Local pre-LLM classification for {classifier} with calibrated gray-band escalation."

    token_eff = (pred_entry or {}).get("token_efficiency") or {}
    traffic = (pred_entry or {}).get("traffic") or {}
    live_traffic = traffic.get("live") or {}
    shadow_traffic = traffic.get("shadow") or {}
    shadow_tel = (pred_entry or {}).get("shadow_telemetry") or {}

    decisions = int(token_eff.get("decisions", 0))
    escalated = int(token_eff.get("escalated", 0))
    avoided = int(token_eff.get("llm_calls_avoided", max(0, decisions - escalated)))
    avg_tok = int(token_eff.get("avg_tokens_per_llm_call", avg_tokens_per_llm_call))
    tokens_saved = int(token_eff.get("tokens_saved", avoided * avg_tok))
    judge_tokens = int(token_eff.get("judge_tokens_used", 0))

    gray_fallback = None
    encoder_type = None
    artifact_bytes = None
    operating_profile = None
    model_backend = None
    cycle_id = None
    target_perf_range: dict[str, Any] | None = None
    if catalog_row:
        encoder_type = catalog_row.get("encoder_type")
        artifact_bytes = catalog_row.get("artifact_bytes")
        operating_profile = catalog_row.get("default_profile") or catalog_row.get("operating_profile")
        model_backend = catalog_row.get("model_backend") or catalog_row.get("head_type") or encoder_type
        dprof = operating_profile
        for p in catalog_row.get("profiles") or []:
            if p.get("profile") == dprof:
                gray_fallback = p.get("gray_fallback")
                band = p.get("default_band") if isinstance(p.get("default_band"), dict) else None
                if band is None and (p.get("low") is not None or p.get("high") is not None):
                    band = {"low": p.get("low"), "high": p.get("high")}
                perf: dict[str, Any] = {}
                if band:
                    if band.get("low") is not None:
                        perf["gray_low"] = float(band["low"])
                    if band.get("high") is not None:
                        perf["gray_high"] = float(band["high"])
                for pkey in ("preferred_error", "target_precision", "target_recall", "min_precision", "min_recall"):
                    if p.get(pkey) is not None:
                        perf[pkey] = p[pkey]
                if perf:
                    target_perf_range = perf
                break
    if catalog_row and cycle_id is None and catalog_row.get("cycle_id"):
        cycle_id = str(catalog_row["cycle_id"])
    if ledger_entry:
        if operating_profile is None and ledger_entry.get("operating_profile"):
            operating_profile = str(ledger_entry["operating_profile"])
        if model_backend is None and ledger_entry.get("model_backend"):
            model_backend = str(ledger_entry["model_backend"])
        if target_perf_range is None and isinstance(ledger_entry.get("target_perf_range"), dict):
            target_perf_range = dict(ledger_entry["target_perf_range"])
        cycles = ledger_entry.get("cycles")
        if isinstance(cycles, list) and cycles:
            last_cycle = cycles[-1] if isinstance(cycles[-1], dict) else {}
            if artifact_bytes is None:
                cb = last_cycle.get("candidate_bytes")
                if isinstance(cb, int):
                    artifact_bytes = cb
            cid = last_cycle.get("cycle_id") or last_cycle.get("cycle")
            if cid is not None:
                cycle_id = str(cid)
            if model_backend is None and last_cycle.get("model_backend"):
                model_backend = str(last_cycle["model_backend"])
        if cycle_id is None and ledger_entry.get("cycle_id"):
            cycle_id = str(ledger_entry["cycle_id"])

    live_volume = int(live_traffic.get("predictions", 0))
    shadow_volume = int(shadow_traffic.get("predictions", 0))
    rollback_condition = str(
        (ledger_entry or {}).get("rollback_condition")
        or "Rollback if worst-slice delta < 0 or false-negative escape rate exceeds guardrail."
    )

    return {
        "state": state,
        "training_status": training_status,
        "cycle_id": cycle_id,
        "model_backend": model_backend,
        "operating_profile": operating_profile or "balanced",
        "target_perf_range": target_perf_range,
        "precheck": _precheck_summary(catalog_row, ledger_entry),
        "bundle_runtime": _bundle_runtime_format(catalog_row, ledger_entry),
        "outcome": outcome,
        "error_stance": error_stance,
        "operational_errors": operational_errors,
        "worst_slice": worst_slice,
        "token_and_runtime": {
            "llm_calls_avoided": avoided,
            "avoidance_rate": round(avoided / decisions, 4) if decisions else 0.0,
            "tokens_saved": tokens_saved,
            "avg_tokens_per_llm_call": avg_tok,
            "judge_tokens_used": judge_tokens,
            "net_tokens_saved": max(0, tokens_saved - judge_tokens),
            "gray_band_escalation_rate": round(escalated / decisions, 4) if decisions else 0.0,
            "gray_band_fallback": gray_fallback,
            "runtime_footprint": {
                "encoder_type": encoder_type,
                "artifact_bytes": artifact_bytes,
                "latency_ms_avg": token_eff.get("latency_ms_avg"),
            },
        },
        "trust_health": {
            "live_volume": live_volume,
            "shadow_volume": shadow_volume,
            "shadow_agreement_rate": shadow_tel.get("agreement_rate"),
            "disagreement_count": int(shadow_tel.get("disagreement_count", 0)),
            "disagreement_win_rate": shadow_tel.get("disagreement_win_rate"),
            "disagreement_loss_rate": shadow_tel.get("disagreement_loss_rate"),
            "false_negative_escape_rate": shadow_tel.get("false_negative_escape_rate"),
            "drift_badge": _drift_badge(shadow_tel, worst_slice, live_volume),
            "rollback_condition": rollback_condition,
        },
    }


def build_ml_details(
    ledger_entry: Mapping[str, Any] | None,
    *,
    learning_curve: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """assemble secondary ML drill-down details for one classifier."""
    if not ledger_entry:
        return {
            "current_cycle": None,
            "cycle_count": 0,
            "active_wave": None,
            "best": {},
            "cycles": [],
            "artifact_hashes": {},
            "split_hashes": {},
            "learning_curve": dict(learning_curve) if learning_curve else None,
        }

    raw_cycles = ledger_entry.get("cycles")
    cycles_out: list[dict[str, Any]] = []
    artifact_hashes: dict[str, Any] = {}
    split_hashes: dict[str, Any] = {}
    if isinstance(raw_cycles, list):
        for idx, cyc in enumerate(raw_cycles, start=1):
            if not isinstance(cyc, dict):
                continue
            cname = str(cyc.get("cycle") or f"cycle_{idx}")
            metrics = _cycle_metrics(cyc, ledger_entry)
            if isinstance(cyc.get("artifact_sha256"), str):
                artifact_hashes[cname] = cyc["artifact_sha256"]
            elif isinstance(cyc.get("artifact"), dict) and cyc["artifact"].get("sha256"):
                artifact_hashes[cname] = cyc["artifact"]["sha256"]
            if cname not in artifact_hashes:
                for apath in _artifact_paths(cyc):
                    sha = _manifest_sha256(apath)
                    if sha is not None:
                        artifact_hashes[cname] = sha
                        break
                    members = _member_manifest_hashes(apath)
                    if members:
                        for member, msha in members.items():
                            artifact_hashes[f"{cname}.members.{member}"] = msha
                        break
            found_splits: dict[str, Any] = {}
            _collect_split_hashes(cyc, "", found_splits)
            for skey, sval in found_splits.items():
                split_hashes.setdefault(f"{cname}.{skey}", sval)
            for skey in ("split_hashes", "splits", "split"):
                sval = cyc.get(skey)
                if isinstance(sval, dict):
                    for k, v in sval.items():
                        if isinstance(v, str) and ("sha" in k.lower() or len(v) == 64):
                            split_hashes[f"{cname}.{k}"] = v
                        elif isinstance(v, dict) and isinstance(v.get("sha256"), str):
                            split_hashes[f"{cname}.{k}"] = v["sha256"]
            cycles_out.append(
                {
                    "cycle": cname,
                    "cycle_no": cyc.get("cycle_no", idx),
                    "at_pt": cyc.get("at_pt"),
                    "hc": cyc.get("hc"),
                    "host": cyc.get("host"),
                    "profile": cyc.get("profile"),
                    "test_micro_f1": metrics["f1"],
                    "baseline_micro_f1": _as_float(
                        cyc.get(
                            "baseline_micro_f1",
                            cyc.get("baseline_f1", cyc.get("status_quo_micro_f1")),
                        )
                    ),
                    "delta": _as_float(cyc.get("delta")),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "gray_zone_rate": _as_float(cyc.get("gray_zone_rate")),
                    "llm_tokens": cyc.get("llm_tokens"),
                    "status": cyc.get("status"),
                    "promoted": cyc.get("promoted"),
                    "diagnosis": cyc.get("diagnosis"),
                }
            )

    for key in ("best", "candidate", "candidate_artifact"):
        row = ledger_entry.get(key)
        paths = _artifact_paths(row) if isinstance(row, dict) else ([row] if isinstance(row, str) else [])
        for apath in paths:
            sha = _manifest_sha256(apath)
            if sha is not None:
                artifact_hashes.setdefault(key, sha)
                break
            members = _member_manifest_hashes(apath)
            if members:
                for member, msha in members.items():
                    artifact_hashes.setdefault(f"{key}.members.{member}", msha)
                break
    dataset = ledger_entry.get("dataset")
    if isinstance(dataset, dict):
        found_dataset: dict[str, Any] = {}
        _collect_split_hashes({"dataset": dataset}, "", found_dataset)
        for skey, sval in found_dataset.items():
            split_hashes.setdefault(skey, sval)

    current_cycle = cycles_out[-1]["cycle"] if cycles_out else None
    active_wave = ledger_entry.get("active_wave")
    if active_wave is None and cycles_out:
        last_status = str(cycles_out[-1].get("status") or "").lower()
        if last_status in ("running", "active", "in_progress"):
            active_wave = cycles_out[-1]["cycle"]

    return {
        "current_cycle": current_cycle,
        "cycle_count": len(cycles_out),
        "active_wave": active_wave,
        "best": dict(ledger_entry.get("best")) if isinstance(ledger_entry.get("best"), dict) else {},
        "cycles": cycles_out,
        "artifact_hashes": artifact_hashes,
        "split_hashes": split_hashes,
        "learning_curve": dict(learning_curve) if learning_curve else None,
    }


def build_loops_payload(
    state_dir: Path,
    *,
    catalog_classifiers: Sequence[Mapping[str, Any]],
    prediction_snapshot: Mapping[str, Any],
    learning_curves: Mapping[str, Mapping[str, Any]],
    ledger_path: str | Path | None = None,
    classifier_filter: str | None = None,
    avg_tokens_per_llm_call: int = DEFAULT_AVG_TOKENS_PER_LLM_CALL,
) -> dict[str, Any]:
    """build the /api/dashboard/loops JSON payload."""
    resolved_path, ledger = load_loops_ledger(state_dir, ledger_path)
    loops_map = ledger.get("loops") if isinstance(ledger, dict) and isinstance(ledger.get("loops"), dict) else {}
    catalog_map = {str(row["classifier"]): row for row in catalog_classifiers if "classifier" in row}
    pred_map = prediction_snapshot.get("classifiers") if isinstance(prediction_snapshot, dict) else {}
    if not isinstance(pred_map, dict):
        pred_map = {}

    names = sorted(set(loops_map.keys()) | set(catalog_map.keys()) | set(pred_map.keys()))
    if classifier_filter:
        names = [n for n in names if n == classifier_filter]

    items: list[dict[str, Any]] = []
    by_state: dict[str, int] = {st: 0 for st in ROLLOUT_STAGES}
    for name in names:
        l_entry = loops_map.get(name) if isinstance(loops_map.get(name), dict) else None
        c_row = catalog_map.get(name)
        p_entry = pred_map.get(name) if isinstance(pred_map.get(name), dict) else None
        lc = learning_curves.get(name)
        op_block = build_operational_stat_block(
            name,
            catalog_row=c_row,
            ledger_entry=l_entry,
            pred_entry=p_entry,
            state_dir=state_dir,
            avg_tokens_per_llm_call=avg_tokens_per_llm_call,
        )
        by_state[normalize_stage(op_block["state"])] += 1
        items.append(
            {
                "classifier": name,
                "loop": l_entry.get("loop") if isinstance(l_entry, dict) else None,
                "operational_stat_block": op_block,
                "ml_details": build_ml_details(l_entry, learning_curve=lc),
            }
        )

    return {
        "schema": (ledger or {}).get("schema", LEDGER_SCHEMA),
        "ledger_found": ledger is not None,
        "ledger_path": str(resolved_path) if resolved_path is not None else None,
        "updated_at": (ledger or {}).get("updated_at") or (ledger or {}).get("updated_at_pt"),
        "hc_version": (ledger or {}).get("hc_version"),
        "primary_metric": (ledger or {}).get("primary_metric"),
        "stop_rule": (ledger or {}).get("stop_rule"),
        "summary": {
            "total_classifiers": len(items),
            "by_state": by_state,
        },
        "classifiers": items,
    }
