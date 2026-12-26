"""local search strategy: simulated annealing over recipe neighborhoods."""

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
    oriented_score,
    random_recipe,
    recipe_from_spec,
    recipe_key,
    space_size,
    unseen_random_recipe,
)

_COOLING = 0.8


def neighbor(space: SearchSpace, center: Recipe, rng: random.Random, seen: set[Recipe]) -> Recipe | None:
    """perturb one dimension, or two with probability 0.3; prefer an unseen neighbor."""

    sizes = dimension_sizes(space)
    mutable = [d for d, size in enumerate(sizes) if size > 1]
    if not mutable:
        return None
    fallback: Recipe | None = None
    for _ in range(48):
        genes = list(center)
        k = 2 if len(mutable) > 1 and rng.random() < 0.3 else 1
        for d in rng.sample(mutable, k=k):
            genes[d] = rng.choice([v for v in range(sizes[d]) if v != genes[d]])
        cand = tuple(genes)
        if cand not in seen:
            return cand
        fallback = cand
    fresh = unseen_random_recipe(space, rng, seen)
    return fresh if fresh is not None else fallback


class LocalSearchStrategy:
    """simulated annealing around the current recipe.

    starts from one seeded random recipe. each step proposes a neighbor that changes
    one or two dimensions of the current recipe. an improvement always becomes the new
    current recipe; a worse neighbor is accepted with probability exp(delta / T), where
    delta is the normalized score change and T cools by 0.8 per step, so early steps can
    escape local optima and later steps behave like hill climbing. capped by --trials.
    """

    name: str = "local_search"

    def __init__(self) -> None:
        self._max_trials = 0

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        self._max_trials = max_trials
        rng = random.Random(seed)
        return [self._spec(space, random_recipe(space, rng), 0, rng)]

    def _spec(self, space: SearchSpace, recipe: Recipe, idx: int, rng: random.Random) -> TrialSpec:
        return make_spec(
            space,
            recipe,
            trial_id=f"ls-t{idx:03d}-{recipe_key(space, recipe)[:6]}",
            rung=0,
            data_fraction=1.0,
            seed=rng.randint(0, 2**31 - 1),
        )

    def _walk(self, space: SearchSpace, previous: Sequence[TrialResult], seed: int) -> tuple[Recipe | None, set[Recipe]]:
        """replay the acceptance decisions to recover the current recipe."""

        ordered = sorted(previous, key=lambda r: r.trial_id)
        seen = evaluated_recipes(space, previous)
        if not ordered:
            return None, seen
        current = recipe_from_spec(space, ordered[0].spec)
        current_score = oriented_score(ordered[0], space)
        scores = [s for s in (oriented_score(r, space) for r in ordered) if s is not None]
        span = (max(scores) - min(scores)) if scores else 0.0
        temperature = 1.0
        for res in ordered[1:]:
            proposal = recipe_from_spec(space, res.spec)
            score = oriented_score(res, space)
            accept = False
            if proposal is not None:
                if current is None or current_score is None:
                    accept = score is not None
                elif score is not None:
                    delta = score - current_score
                    if delta >= 0:
                        accept = True
                    else:
                        scaled = delta / span if span > 0 else delta
                        parts = res.trial_id.split("-")
                        step = int(parts[1][1:]) if len(parts) > 1 and parts[1][1:].isdigit() else 0
                        rng = random.Random(seed + 911 * step + 1)
                        accept = rng.random() < math.exp(scaled / max(temperature, 1e-9))
            if accept and proposal is not None:
                current, current_score = proposal, score
            temperature *= _COOLING
        return current, seen

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        if len(previous) >= (self._max_trials or 0) or not previous:
            return []
        current, seen = self._walk(space, previous, seed)
        if len(seen) >= space_size(space):
            return []
        rng = random.Random(seed + 401 * len(previous) + 9)
        if current is None:
            proposal = unseen_random_recipe(space, rng, seen)
        else:
            proposal = neighbor(space, current, rng, seen)
        if proposal is None:
            return []
        spec_rng = random.Random(seed + 4001 * len(previous))
        return [self._spec(space, proposal, len(previous), spec_rng)]
