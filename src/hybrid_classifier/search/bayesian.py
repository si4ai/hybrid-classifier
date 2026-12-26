"""bayesian search strategy: tree-structured parzen estimator over discrete recipes."""

from __future__ import annotations

import math
import random
from typing import Sequence

from hybrid_classifier.search.protocol import SearchSpace, TrialResult, TrialSpec
from hybrid_classifier.search.recipe_space import (
    Recipe,
    dimension_sizes,
    evaluated_recipes,
    make_spec,
    observations,
    random_recipe,
    recipe_key,
    space_size,
    unseen_random_recipe,
)

_GAMMA = 0.25
_CANDIDATES = 32


def warmup_count(max_trials: int) -> int:
    """seeded random trials before the density model starts proposing."""

    if max_trials <= 2:
        return max_trials
    return min(max_trials - 1, max(2, max_trials // 3))


def tpe_log_ratio(space: SearchSpace, good: Sequence[Recipe], bad: Sequence[Recipe], candidate: Recipe) -> float:
    """sum over dimensions of log l(x_d) / g(x_d) with add-one smoothed categorical densities."""

    sizes = dimension_sizes(space)
    total = 0.0
    for dim, size in enumerate(sizes):
        good_count = sum(1 for r in good if r[dim] == candidate[dim])
        bad_count = sum(1 for r in bad if r[dim] == candidate[dim])
        l_density = (good_count + 1.0) / (len(good) + size)
        g_density = (bad_count + 1.0) / (len(bad) + size)
        total += math.log(l_density) - math.log(g_density)
    return total


class BayesianStrategy:
    """sequential model-based search with a tree-structured parzen estimator (TPE).

    the first trials are a seeded random warmup. after that, scored recipes are split
    into a good quantile (top gamma = 0.25) and the rest; each step draws candidate
    recipes, scores them by the density ratio l(x) / g(x), and evaluates the best
    unseen candidate. one proposal per step keeps each choice informed by every
    earlier result. pure python, no external optimizer dependency. total evaluations
    are capped by --trials.
    """

    name: str = "bayesian"

    def __init__(self) -> None:
        self._max_trials = 0

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        self._max_trials = max_trials
        rng = random.Random(seed)
        seen: set[Recipe] = set()
        specs: list[TrialSpec] = []
        for idx in range(min(warmup_count(max_trials), space_size(space))):
            recipe = unseen_random_recipe(space, rng, seen)
            if recipe is None:
                break
            seen.add(recipe)
            specs.append(self._spec(space, recipe, idx, rng))
        return specs

    def _spec(self, space: SearchSpace, recipe: Recipe, idx: int, rng: random.Random) -> TrialSpec:
        return make_spec(
            space,
            recipe,
            trial_id=f"tpe-t{idx:03d}-{recipe_key(space, recipe)[:6]}",
            rung=0,
            data_fraction=1.0,
            seed=rng.randint(0, 2**31 - 1),
        )

    def propose(self, space: SearchSpace, previous: Sequence[TrialResult], *, seed: int) -> Recipe | None:
        step = len(previous)
        rng = random.Random(seed + 31 * step + 17)
        seen = evaluated_recipes(space, previous)
        obs = observations(space, previous)
        if len(obs) < 2:
            return unseen_random_recipe(space, rng, seen)
        n_good = max(1, math.ceil(_GAMMA * len(obs)))
        if n_good >= len(obs):
            n_good = len(obs) - 1
        good = [r for r, _ in obs[:n_good]]
        bad = [r for r, _ in obs[n_good:]]
        best: Recipe | None = None
        best_score = float("-inf")
        pool: set[Recipe] = set()
        for _ in range(_CANDIDATES):
            cand = unseen_random_recipe(space, rng, seen | pool)
            if cand is None:
                break
            pool.add(cand)
            score = tpe_log_ratio(space, good, bad, cand)
            if score > best_score or (score == best_score and best is not None and cand < best):
                best, best_score = cand, score
        return best

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        budget = self._max_trials or 0
        if len(previous) >= budget:
            return []
        recipe = self.propose(space, previous, seed=seed)
        if recipe is None:
            return []
        rng = random.Random(seed + 1009 * len(previous))
        return [self._spec(space, recipe, len(previous), rng)]
