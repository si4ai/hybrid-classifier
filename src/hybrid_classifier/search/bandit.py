"""multi-armed bandit search strategy: UCB1 allocation across recipe families."""

from __future__ import annotations

import math
import random
from typing import Sequence

from hybrid_classifier.search.protocol import SearchSpace, TrialResult, TrialSpec
from hybrid_classifier.search.recipe_space import (
    Recipe,
    decode_index,
    evaluated_recipes,
    family_key,
    make_spec,
    oriented_score,
    recipe_from_spec,
    recipe_key,
    space_size,
)


def family_arms(space: SearchSpace) -> dict[str, list[Recipe]]:
    """recipes grouped by family (encoder + head + profile); arms ordered by family key."""

    arms: dict[str, list[Recipe]] = {}
    for index in range(space_size(space)):
        recipe = decode_index(space, index)
        arms.setdefault(family_key(space, recipe), []).append(recipe)
    return dict(sorted(arms.items()))


class BanditStrategy:
    """UCB1 bandit that spends trials on the recipe families that score best.

    each arm is a recipe family (encoder + head + profile); pulling an arm evaluates one
    unseen hyperparameter setting of that family. every arm is pulled once in seeded
    order (or a seeded subset when --trials is smaller than the arm count), then each
    step pulls the arm with the highest UCB1 value: normalized mean reward plus
    sqrt(2 ln N / n_arm). rewards are min-max normalized across observed scores so the
    exploration term is comparable for any primary metric. capped by --trials.
    """

    name: str = "bandit"

    def __init__(self) -> None:
        self._max_trials = 0

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        self._max_trials = max_trials
        arms = family_arms(space)
        order = list(arms)
        random.Random(seed).shuffle(order)
        rng = random.Random(seed + 1)
        specs: list[TrialSpec] = []
        for arm in order[:max_trials]:
            recipe = rng.choice(arms[arm])
            specs.append(self._spec(space, recipe, len(specs), rng))
        return specs

    def _spec(self, space: SearchSpace, recipe: Recipe, idx: int, rng: random.Random) -> TrialSpec:
        return make_spec(
            space,
            recipe,
            trial_id=f"ucb-t{idx:03d}-{recipe_key(space, recipe)[:6]}",
            rung=0,
            data_fraction=1.0,
            seed=rng.randint(0, 2**31 - 1),
        )

    def select_arm(self, space: SearchSpace, previous: Sequence[TrialResult], *, seed: int) -> Recipe | None:
        arms = family_arms(space)
        seen = evaluated_recipes(space, previous)
        open_arms = {arm: [r for r in members if r not in seen] for arm, members in arms.items()}
        open_arms = {arm: members for arm, members in open_arms.items() if members}
        if not open_arms:
            return None
        pulls: dict[str, int] = {arm: 0 for arm in arms}
        rewards: dict[str, list[float]] = {arm: [] for arm in arms}
        scored: list[float] = []
        for res in previous:
            recipe = recipe_from_spec(space, res.spec)
            if recipe is None:
                continue
            arm = family_key(space, recipe)
            pulls[arm] = pulls.get(arm, 0) + 1
            score = oriented_score(res, space)
            if score is not None:
                rewards.setdefault(arm, []).append(score)
                scored.append(score)
        total = max(1, sum(pulls.values()))
        low = min(scored) if scored else 0.0
        high = max(scored) if scored else 0.0
        span = high - low

        def ucb(arm: str) -> float:
            n = pulls.get(arm, 0)
            if n == 0:
                return float("inf")
            vals = rewards.get(arm) or []
            if not vals:
                mean = 0.0
            elif span <= 0.0:
                mean = 0.5
            else:
                mean = sum((v - low) / span for v in vals) / len(vals)
            return mean + math.sqrt(2.0 * math.log(total) / n)

        best_arm = max(sorted(open_arms), key=ucb)
        rng = random.Random(seed + 71 * len(previous) + 3)
        return rng.choice(open_arms[best_arm])

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        if len(previous) >= (self._max_trials or 0) or not previous:
            return []
        recipe = self.select_arm(space, previous, seed=seed)
        if recipe is None:
            return []
        rng = random.Random(seed + 3001 * len(previous))
        return [self._spec(space, recipe, len(previous), rng)]
