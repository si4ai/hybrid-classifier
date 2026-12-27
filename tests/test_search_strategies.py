"""unit and integration tests for the 8 search strategies behind hc search."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.search import (
    ParallelSearchRunner,
    SearchSpace,
    TrialResult,
    TrialSpec,
    default_search_registry,
)
from hybrid_classifier.search.bandit import BanditStrategy, family_arms
from hybrid_classifier.search.bayesian import BayesianStrategy
from hybrid_classifier.search.cli import SEARCH_STRATEGIES
from hybrid_classifier.search.evolutionary import EvolutionaryStrategy
from hybrid_classifier.search.grid import GridStrategy, grid_indexes
from hybrid_classifier.search.hyperband import HyperbandStrategy
from hybrid_classifier.search.local_search import LocalSearchStrategy
from hybrid_classifier.search.recipe_space import (
    dimension_sizes,
    family_key,
    recipe_from_spec,
    space_size,
)
from hybrid_classifier.telemetry.bundles import collate_inputs

ALL_STRATEGIES = (
    "monte_carlo",
    "halving",
    "grid",
    "hyperband",
    "bayesian",
    "evolutionary",
    "bandit",
    "local_search",
)
NEW_STRATEGIES = ALL_STRATEGIES[2:]
ADAPTIVE = ("bayesian", "evolutionary", "bandit", "local_search")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _space() -> SearchSpace:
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
        hyperparams={"l2": (0.005, 0.01, 0.05)},
        rungs=(0.25, 0.5, 1.0),
        eta=2,
        bootstrap_resamples=20,
    )


def _result(spec: TrialSpec, score: float | None, space: SearchSpace) -> TrialResult:
    return TrialResult(
        trial_id=spec.trial_id,
        config_key=spec.config_key,
        env_id="env-test",
        host_class="workstation",
        rung=spec.rung,
        data_fraction=spec.data_fraction,
        status="ok" if score is not None else "failed",
        metrics={} if score is None else {"micro_f1": score},
        spec=spec.to_dict(),
    )


class _LandscapeEvaluator:
    """deterministic synthetic objective: rewards encoder index 1 and head index 0."""

    def __init__(self, space: SearchSpace) -> None:
        self.space = space
        self.calls = 0

    def evaluate(self, spec: TrialSpec) -> TrialResult:
        self.calls += 1
        recipe = recipe_from_spec(self.space, spec.to_dict())
        assert recipe is not None
        score = 0.2 + 0.5 * (recipe[0] == 1) + 0.2 * (recipe[1] == 0) + 0.01 * recipe[2]
        return _result(spec, round(score, 6), self.space)


def _drive(strategy: object, space: SearchSpace, *, trials: int, seed: int, evaluator: object) -> list[TrialResult]:
    runner = ParallelSearchRunner(evaluator=evaluator, max_workers=2, max_workers_cap=2)  # type: ignore[arg-type]
    report = runner.run(space, strategy, max_trials=trials, seed=seed)  # type: ignore[arg-type]
    return list(report.trials)


def test_registry_lists_all_eight_strategies() -> None:
    reg = default_search_registry()
    assert set(reg.names()) == set(ALL_STRATEGIES)
    assert tuple(SEARCH_STRATEGIES) == ALL_STRATEGIES
    for name in ALL_STRATEGIES:
        assert reg.get(name).name == name


def test_invalid_strategy_lists_all_eight_choices() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", "search", "--strategy", "nope"],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 2
    err = json.loads(proc.stderr.strip().splitlines()[-1])
    assert err["argument"] == "--strategy"
    assert err["valid_options"] == list(ALL_STRATEGIES)


def test_search_help_describes_each_strategy() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", "search", "--help"],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=True,
    )
    for name in ALL_STRATEGIES:
        assert name in proc.stdout


def test_recipe_round_trip_from_spec() -> None:
    space = _space()
    strat = GridStrategy()
    for spec in strat.plan(space, max_trials=space_size(space), seed=0):
        recipe = recipe_from_spec(space, spec.to_dict())
        assert recipe is not None
        assert len(recipe) == len(dimension_sizes(space))


def test_grid_covers_space_and_strides_large_spaces() -> None:
    space = _space()
    total = space_size(space)
    full = GridStrategy().plan(space, max_trials=total + 5, seed=0)
    assert len(full) == total
    assert len({s.config_key for s in full}) == total
    strided = GridStrategy().plan(space, max_trials=7, seed=0)
    assert len(strided) == 7
    assert len({s.config_key for s in strided}) == 7
    assert grid_indexes(total, 7)[0] == 0 and grid_indexes(total, 7)[-1] == total - 1
    encoders = {json.dumps(s.encoder, sort_keys=True) for s in strided}
    assert len(encoders) == 2
    assert [s.config_key for s in GridStrategy().plan(space, max_trials=7, seed=1)] == [s.config_key for s in strided]


def test_hyperband_runs_multiple_brackets_within_budget() -> None:
    space = _space()
    strat = HyperbandStrategy()
    results = _drive(strat, space, trials=24, seed=3, evaluator=_LandscapeEvaluator(space))
    assert len(results) <= 24
    brackets = {r.trial_id.split("-")[1] for r in results}
    assert len(brackets) >= 2
    fractions = {round(r.data_fraction, 3) for r in results}
    assert len(fractions) >= 2
    small = _drive(HyperbandStrategy(), space, trials=3, seed=3, evaluator=_LandscapeEvaluator(space))
    assert 0 < len(small) <= 3


@pytest.mark.parametrize("name", NEW_STRATEGIES)
def test_new_strategy_is_deterministic_and_respects_budget(name: str) -> None:
    space = _space()
    reg = default_search_registry()
    a = _drive(reg.get(name), space, trials=10, seed=11, evaluator=_LandscapeEvaluator(space))
    b = _drive(default_search_registry().get(name), space, trials=10, seed=11, evaluator=_LandscapeEvaluator(space))
    assert [r.to_dict()["spec"] for r in a] == [r.to_dict()["spec"] for r in b]
    assert [r.trial_id for r in a] == [r.trial_id for r in b]
    assert 0 < len(a) <= 10 or name == "halving"
    if name != "halving":
        assert len(a) <= 10
    assert len({r.trial_id for r in a}) == len(a)


class _SignedEvaluator:
    """synthetic landscape, or its mirror image when sign is negative."""

    def __init__(self, space: SearchSpace, sign: int) -> None:
        self.inner = _LandscapeEvaluator(space)
        self.space = space
        self.sign = sign

    def evaluate(self, spec: TrialSpec) -> TrialResult:
        base = self.inner.evaluate(spec)
        score = base.metrics["micro_f1"]
        return _result(spec, score if self.sign > 0 else round(1.2 - score, 6), self.space)


def _config_sequence(name: str, space: SearchSpace, seed: int, sign: int) -> list[str]:
    runner = ParallelSearchRunner(evaluator=_SignedEvaluator(space, sign), max_workers=1, max_workers_cap=1)
    report = runner.run(space, default_search_registry().get(name), max_trials=14, seed=seed)
    return [r.config_key for r in sorted(report.trials, key=lambda r: r.trial_id)]


@pytest.mark.parametrize("name", ADAPTIVE)
def test_adaptive_strategies_change_proposals_when_scores_change(name: str) -> None:
    space = _space()
    changed = sum(
        1 for seed in range(8) if _config_sequence(name, space, seed, 1) != _config_sequence(name, space, seed, -1)
    )
    assert changed >= 6, (name, changed)


@pytest.mark.parametrize("name", ("monte_carlo", "grid"))
def test_non_adaptive_strategies_ignore_scores(name: str) -> None:
    space = _space()
    for seed in range(4):
        assert _config_sequence(name, space, seed, 1) == _config_sequence(name, space, seed, -1)


def test_bayesian_prefers_good_dimension_values() -> None:
    space = _space()
    strat = BayesianStrategy()
    specs = strat.plan(space, max_trials=12, seed=2)
    history: list[TrialResult] = []
    evaluator = _LandscapeEvaluator(space)
    history.extend(evaluator.evaluate(s) for s in specs)
    picks = []
    while len(history) < 12:
        nxt = strat.next_rung(space, history, seed=2)
        if not nxt:
            break
        history.extend(evaluator.evaluate(s) for s in nxt)
        picks.append(recipe_from_spec(space, nxt[0].to_dict()))
    assert picks
    assert sum(1 for p in picks if p is not None and p[0] == 1) >= len(picks) / 2


def test_bandit_arms_are_families_and_favor_rewarded_arm() -> None:
    space = _space()
    arms = family_arms(space)
    assert len(arms) == 2 * 2 * 3
    strat = BanditStrategy()
    first = strat.plan(space, max_trials=30, seed=4)
    assert len({family_key(space, recipe_from_spec(space, s.to_dict())) for s in first}) == len(first)
    evaluator = _LandscapeEvaluator(space)
    history = [evaluator.evaluate(s) for s in first]
    chosen = []
    for _ in range(6):
        nxt = strat.next_rung(space, history, seed=4)
        if not nxt:
            break
        history.extend(evaluator.evaluate(s) for s in nxt)
        chosen.append(recipe_from_spec(space, nxt[0].to_dict()))
    assert chosen
    assert all(c is not None and c[0] == 1 for c in chosen)


def test_evolutionary_children_inherit_from_strong_parents() -> None:
    space = _space()
    strat = EvolutionaryStrategy()
    specs = strat.plan(space, max_trials=16, seed=5)
    evaluator = _LandscapeEvaluator(space)
    history = [evaluator.evaluate(s) for s in specs]
    children = strat.breed(space, history, seed=5, count=6)
    assert children
    assert sum(1 for c in children if c[0] == 1) >= len(children) / 2


def test_local_search_moves_to_improved_neighbor() -> None:
    space = _space()
    strat = LocalSearchStrategy()
    start = strat.plan(space, max_trials=6, seed=8)[0]
    start_recipe = recipe_from_spec(space, start.to_dict())
    assert start_recipe is not None
    history = [_result(start, 0.1, space)]
    proposal = strat.next_rung(space, history, seed=8)[0]
    prop_recipe = recipe_from_spec(space, proposal.to_dict())
    assert prop_recipe is not None
    diff = sum(1 for a, b in zip(start_recipe, prop_recipe) if a != b)
    assert 1 <= diff <= 2
    history.append(_result(proposal, 0.9, space))
    nxt = strat.next_rung(space, history, seed=8)[0]
    nxt_recipe = recipe_from_spec(space, nxt.to_dict())
    assert nxt_recipe is not None
    diff2 = sum(1 for a, b in zip(prop_recipe, nxt_recipe) if a != b)
    assert 1 <= diff2 <= 2


def _write_dataset(path: Path) -> Path:
    rows = []
    templates = [
        ("layer.api", "rest http endpoint handler route controller json request"),
        ("layer.ui", "button modal css render component layout click view"),
        ("parse.codegen", "ast parser lexer grammar codegen token emit syntax"),
    ]
    for i in range(36):
        label, base_text = templates[i % len(templates)]
        rows.append({"id": f"item-{i:03d}", "text": f"{base_text} sample_{i}", "labels": [label], "group": f"grp-{i // 3}"})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_cli_search_bundle_collates_for_every_strategy(name: str, tmp_path: Path) -> None:
    data_path = _write_dataset(tmp_path / "data.jsonl")
    space_path = tmp_path / "space.toml"
    space_path.write_text(
        """
[search]
classifier = "rco_concepts"
profiles = ["recall", "balanced", "precision"]
rungs = [0.5, 1.0]
eta = 2
bootstrap_resamples = 20

[[search.encoders]]
type = "hash_projection"
dims = 64

[[search.encoders]]
type = "hash_projection"
dims = 128

[[search.heads]]
type = "linear_logistic"
epochs = 20

[[search.heads]]
type = "prototype"
scale = 4.0

[search.hyperparams]
l2 = [0.005, 0.02]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    bundle = tmp_path / f"{name}.json"
    proc = subprocess.run(
        [
            sys.executable, "-m", "hybrid_classifier.cli.main", "search",
            "--config", str(REPO_ROOT / "examples" / "hybrid-classifier.toml"),
            "--classifier", "rco_concepts",
            "--input", str(data_path),
            "--space", str(space_path),
            "--strategy", name,
            "--trials", "6",
            "--workers", "2",
            "--seed", "3",
            "--env-id", f"env-{name.replace('_', '-')}",
            "--out-bundle", str(bundle),
            "--json",
        ],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["strategy"] == name
    assert report["completed_trials"] >= 1
    if name in NEW_STRATEGIES:
        assert report["total_trials"] <= 6
    merged = collate_inputs([bundle])
    assert merged["protocol_violations"] == {}
    assert merged["search_summary"]["leaderboard"]
