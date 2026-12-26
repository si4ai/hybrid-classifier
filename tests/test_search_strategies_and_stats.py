"""unit tests for search protocols, monte carlo, successive halving, and bootstrap stats."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_classifier.search import (
    ConfidenceInterval,
    MonteCarloStrategy,
    ObjectiveSpec,
    SearchSpace,
    SearchStrategy,
    SuccessiveHalvingStrategy,
    TrialResult,
    bootstrap_ci,
    default_search_registry,
    evaluate_promotion,
    get_search_strategy,
    load_search_space,
    paired_delta_ci,
    select_pareto_frontier,
)


def _sample_space() -> SearchSpace:
    return SearchSpace(
        classifier="rco_concepts",
        encoders=(
            {"type": "hash_projection", "dims": 64},
            {"type": "hash_projection", "dims": 128},
        ),
        heads=(
            {"type": "linear_logistic", "epochs": 30},
            {"type": "prototype", "scale": 4.0},
        ),
        profiles=("recall", "balanced", "precision"),
        hyperparams={
            "l2": (0.005, 0.01, 0.05),
            "scale": (2.0, 4.0, 6.0),
        },
        rungs=(0.25, 0.5, 1.0),
        eta=2,
        promotion_margin=0.02,
    )


def test_registry_and_protocol_conformance() -> None:
    reg = default_search_registry()
    assert reg.names() == (
        "bandit",
        "bayesian",
        "evolutionary",
        "grid",
        "halving",
        "hyperband",
        "local_search",
        "monte_carlo",
    )
    for name in reg.names():
        strat = get_search_strategy(name)
        assert isinstance(strat, SearchStrategy)
    with pytest.raises(KeyError):
        reg.get("nonexistent")


def test_load_search_space_toml(tmp_path: Path) -> None:
    toml_path = tmp_path / "space.toml"
    toml_path.write_text(
        """
[search]
classifier = "rco_concepts"
profiles = ["recall", "balanced"]
rungs = [0.25, 0.5, 1.0]
eta = 2
promotion_margin = 0.03
confidence_level = 0.90
bootstrap_resamples = 200

[[search.encoders]]
type = "hash_projection"
dims = 64

[[search.heads]]
type = "linear_logistic"
epochs = 40

[search.hyperparams]
l2 = [0.01, 0.05]

[[search.objectives]]
metric = "micro_f1"
direction = "max"

[[search.objectives]]
metric = "latency_ms"
direction = "min"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    space = load_search_space(toml_path)
    assert space.classifier == "rco_concepts"
    assert space.profiles == ("recall", "balanced")
    assert space.rungs == (0.25, 0.5, 1.0)
    assert space.promotion_margin == pytest.approx(0.03)
    assert len(space.objectives) == 2
    assert space.canonical_hash() == space.canonical_hash()


def test_monte_carlo_is_deterministic_and_single_rung() -> None:
    space = _sample_space()
    strat = MonteCarloStrategy()
    a = strat.plan(space, max_trials=6, seed=42)
    b = strat.plan(space, max_trials=6, seed=42)
    c = strat.plan(space, max_trials=6, seed=99)
    assert [s.to_dict() for s in a] == [s.to_dict() for s in b]
    assert [s.config_key for s in a] != [s.config_key for s in c]
    assert all(s.rung == 0 and s.data_fraction == 1.0 for s in a)
    assert strat.next_rung(space, [], seed=42) == []


def test_successive_halving_prunes_and_promotes_top_configs() -> None:
    space = _sample_space()
    strat = SuccessiveHalvingStrategy()
    r0_specs = strat.plan(space, max_trials=8, seed=7)
    assert len(r0_specs) == 8
    assert all(s.rung == 0 and s.data_fraction == pytest.approx(0.25) for s in r0_specs)

    # give deterministic scores so the last 4 specs are strictly better.
    r0_results = [
        TrialResult(
            trial_id=s.trial_id,
            config_key=s.config_key,
            env_id="env-test",
            host_class="workstation",
            rung=0,
            data_fraction=s.data_fraction,
            status="ok",
            metrics={"micro_f1": 0.40 + 0.05 * idx, "latency_ms": 1.0, "gray_zone_rate": 0.1, "judge_cost": 0.001},
            spec=s.to_dict(),
        )
        for idx, s in enumerate(r0_specs)
    ]

    r1_specs = strat.next_rung(space, r0_results, seed=7)
    assert len(r1_specs) == 4
    assert all(s.rung == 1 and s.data_fraction == pytest.approx(0.5) for s in r1_specs)
    expected_top4 = {s.config_key for s in r0_specs[4:]}
    assert {s.config_key for s in r1_specs} == expected_top4

    r1_results = [
        TrialResult(
            trial_id=s.trial_id,
            config_key=s.config_key,
            env_id="env-test",
            host_class="workstation",
            rung=1,
            data_fraction=s.data_fraction,
            status="ok",
            metrics={"micro_f1": 0.70 + 0.05 * idx, "latency_ms": 1.0, "gray_zone_rate": 0.1, "judge_cost": 0.001},
            spec=s.to_dict(),
        )
        for idx, s in enumerate(r1_specs)
    ]
    r2_specs = strat.next_rung(space, r0_results + r1_results, seed=7)
    assert len(r2_specs) == 2
    assert all(s.rung == 2 and s.data_fraction == pytest.approx(1.0) for s in r2_specs)

    r2_results = [
        TrialResult(
            trial_id=s.trial_id,
            config_key=s.config_key,
            env_id="env-test",
            host_class="workstation",
            rung=2,
            data_fraction=s.data_fraction,
            status="ok",
            metrics={"micro_f1": 0.85, "latency_ms": 1.0, "gray_zone_rate": 0.1, "judge_cost": 0.001},
            spec=s.to_dict(),
        )
        for s in r2_specs
    ]
    assert strat.next_rung(space, r0_results + r1_results + r2_results, seed=7) == []


def test_bootstrap_ci_and_paired_delta_ci() -> None:
    outcomes = [1.0, 1.0, 0.8, 0.9, 0.7, 1.0, 0.85, 0.95, 0.6, 0.9]
    ci1 = bootstrap_ci(outcomes, confidence_level=0.95, resamples=300, seed=11, metric="f1")
    ci2 = bootstrap_ci(outcomes, confidence_level=0.95, resamples=300, seed=11, metric="f1")
    assert ci1 == ci2
    assert ci1.lower <= ci1.estimate <= ci1.upper
    assert ci1.n_items == len(outcomes)

    single = bootstrap_ci([0.75], resamples=50, seed=0)
    assert single.lower == single.estimate == single.upper == pytest.approx(0.75)

    incumbent = [0.2, 0.9, 0.3, 0.8, 0.1, 0.95, 0.4, 0.7, 0.25, 0.85]
    challenger = [min(1.0, x + 0.10) for x in incumbent]
    delta = paired_delta_ci(challenger, incumbent, resamples=300, seed=11, metric="delta_f1")
    assert delta.lower > 0.05
    assert delta.estimate == pytest.approx(0.095, abs=1e-6)


def test_pareto_frontier_multi_objective() -> None:
    objectives = (
        ObjectiveSpec("micro_f1", "max"),
        ObjectiveSpec("latency_ms", "min"),
        ObjectiveSpec("gray_zone_rate", "min"),
        ObjectiveSpec("judge_cost", "min"),
    )
    trials = [
        # high quality, moderate latency -> frontier
        TrialResult("t-high-q", "k1", "env-a", "aws", 0, 1.0, "ok",
                    metrics={"micro_f1": 0.92, "latency_ms": 4.0, "gray_zone_rate": 0.10, "judge_cost": 0.001}),
        # slightly lower quality, very fast and low cost -> frontier
        TrialResult("t-fast", "k2", "env-a", "aws", 0, 1.0, "ok",
                    metrics={"micro_f1": 0.84, "latency_ms": 0.5, "gray_zone_rate": 0.05, "judge_cost": 0.0005}),
        # strictly dominated by t-high-q on every objective -> not frontier
        TrialResult("t-dom", "k3", "env-a", "aws", 0, 1.0, "ok",
                    metrics={"micro_f1": 0.80, "latency_ms": 5.0, "gray_zone_rate": 0.20, "judge_cost": 0.002}),
        # failed trial -> ignored
        TrialResult("t-fail", "k4", "env-a", "aws", 0, 1.0, "failed", error="boom"),
    ]
    points = select_pareto_frontier(trials, objectives)
    assert len(points) == 3
    by_id = {p.trial_id: p for p in points}
    assert by_id["t-high-q"].is_frontier is True
    assert by_id["t-fast"].is_frontier is True
    assert by_id["t-dom"].is_frontier is False
    assert by_id["t-dom"].dominated_by >= 1
    assert points[0].trial_id == "t-high-q"


def test_promotion_gate_precision_biased() -> None:
    inc = TrialResult(
        "inc", "k-inc", "env-a", "workstation", 0, 1.0, "ok",
        metrics={"micro_f1": 0.70},
        per_item_outcomes=(0.6, 0.7, 0.8, 0.7, 0.6, 0.8, 0.7, 0.7),
    )
    strong = TrialResult(
        "chal-strong", "k-s", "env-a", "workstation", 0, 1.0, "ok",
        metrics={"micro_f1": 0.85},
        per_item_outcomes=(0.75, 0.85, 0.95, 0.85, 0.75, 0.95, 0.85, 0.85),
    )
    noisy = TrialResult(
        "chal-noisy", "k-n", "env-a", "workstation", 0, 1.0, "ok",
        metrics={"micro_f1": 0.72},
        per_item_outcomes=(0.9, 0.4, 0.9, 0.5, 0.9, 0.5, 0.9, 0.6),
    )
    dec_strong = evaluate_promotion(strong, inc, metric="micro_f1", margin=0.05, resamples=300, seed=0)
    assert dec_strong.promote is True
    assert dec_strong.preferred_error == "false_negative"
    assert dec_strong.delta_lower >= 0.05

    dec_noisy = evaluate_promotion(noisy, inc, metric="micro_f1", margin=0.05, resamples=300, seed=0)
    assert dec_noisy.promote is False
    assert dec_noisy.delta_lower < 0.05

    # conservative fallback when per_item_outcomes are absent (collated bundles)
    c_only_ci = TrialResult(
        "c-ci", "kc", "env-b", "gcp", 0, 1.0, "ok",
        metrics={"micro_f1": 0.92},
        ci={"micro_f1": ConfidenceInterval("micro_f1", 0.92, 0.88, 0.96, 0.95, 200, 50)},
    )
    i_only_ci = TrialResult(
        "i-ci", "ki", "env-a", "aws", 0, 1.0, "ok",
        metrics={"micro_f1": 0.75},
        ci={"micro_f1": ConfidenceInterval("micro_f1", 0.75, 0.70, 0.80, 0.95, 200, 50)},
    )
    dec_ci = evaluate_promotion(c_only_ci, i_only_ci, metric="micro_f1", margin=0.05)
    assert dec_ci.promote is True
    assert dec_ci.delta_lower == pytest.approx(0.08, abs=1e-6)
