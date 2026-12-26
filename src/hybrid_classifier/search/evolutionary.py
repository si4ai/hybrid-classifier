"""evolutionary search strategy: tournament selection, crossover, and mutation."""

from __future__ import annotations

import random
from typing import Sequence

from hybrid_classifier.search.protocol import SearchSpace, TrialResult, TrialSpec
from hybrid_classifier.search.recipe_space import (
    Recipe,
    dimension_sizes,
    evaluated_recipes,
    make_spec,
    observations,
    recipe_key,
    space_size,
    unseen_random_recipe,
)

_TOURNAMENT = 3
_MUTATION_RATE = 0.35


def population_size(max_trials: int) -> int:
    if max_trials <= 2:
        return max_trials
    return min(max_trials - 1, max(3, min(8, max_trials // 2)))


class EvolutionaryStrategy:
    """population search: tournament selection, uniform crossover, and mutation.

    the initial population is seeded random. each later generation breeds children
    from tournament winners among all scored recipes so far (best observation per
    recipe), crossing each dimension from either parent and mutating one or two
    dimensions with probability 0.35. children already evaluated are replaced by a
    fresh unseen recipe. total evaluations are capped by --trials.
    """

    name: str = "evolutionary"

    def __init__(self) -> None:
        self._max_trials = 0

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        self._max_trials = max_trials
        rng = random.Random(seed)
        seen: set[Recipe] = set()
        specs: list[TrialSpec] = []
        for idx in range(min(population_size(max_trials), space_size(space))):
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
            trial_id=f"evo-t{idx:03d}-{recipe_key(space, recipe)[:6]}",
            rung=0,
            data_fraction=1.0,
            seed=rng.randint(0, 2**31 - 1),
        )

    def _tournament(self, ranked: Sequence[Recipe], rng: random.Random) -> Recipe:
        picks = [rng.randrange(len(ranked)) for _ in range(min(_TOURNAMENT, len(ranked)))]
        return ranked[min(picks)]

    def breed(self, space: SearchSpace, previous: Sequence[TrialResult], *, seed: int, count: int) -> list[Recipe]:
        rng = random.Random(seed + 53 * len(previous) + 5)
        seen = evaluated_recipes(space, previous)
        obs = observations(space, previous)
        ranked = [r for r, _ in obs]
        sizes = dimension_sizes(space)
        children: list[Recipe] = []
        for _ in range(count):
            child: Recipe | None = None
            if len(ranked) >= 2:
                a = self._tournament(ranked, rng)
                b = self._tournament(ranked, rng)
                genes = [a[d] if rng.random() < 0.5 else b[d] for d in range(len(sizes))]
                if rng.random() < _MUTATION_RATE:
                    for d in rng.sample(range(len(sizes)), k=min(len(sizes), rng.choice((1, 2)))):
                        if sizes[d] > 1:
                            genes[d] = rng.choice([v for v in range(sizes[d]) if v != genes[d]])
                child = tuple(genes)
            if child is None or child in seen or child in children:
                child = unseen_random_recipe(space, rng, seen | set(children))
            if child is None:
                break
            children.append(child)
        return children

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        budget = self._max_trials or 0
        remaining = budget - len(previous)
        if remaining <= 0 or not previous:
            return []
        count = min(remaining, population_size(budget))
        children = self.breed(space, previous, seed=seed, count=count)
        rng = random.Random(seed + 2003 * len(previous))
        return [self._spec(space, child, len(previous) + i, rng) for i, child in enumerate(children)]
