"""hyperband search strategy: multi-bracket successive halving over data-fraction rungs."""

from __future__ import annotations

import math
import random
from typing import Sequence

from hybrid_classifier.search.protocol import SearchSpace, TrialResult, TrialSpec
from hybrid_classifier.search.recipe_space import (
    Recipe,
    make_spec,
    oriented_score,
    recipe_from_spec,
    unseen_random_recipe,
)

_PREFIX = "hb-b"


def _parse(trial_id: str) -> tuple[int, int] | None:
    if not trial_id.startswith(_PREFIX):
        return None
    try:
        bracket, rest = trial_id[len(_PREFIX):].split("-i", 1)
        stage = rest.split("-", 1)[0]
        return int(bracket), int(stage)
    except ValueError:
        return None


class HyperbandStrategy:
    """runs several successive-halving brackets that trade breadth against budget.

    brackets are indexed by s = s_max .. 0 with s_max = len(rungs) - 1. bracket s starts
    n_s = ceil((s_max + 1) / (s + 1) * eta**s) fresh recipes at rung (s_max - s) and halves
    them by eta at each later rung, so high-s brackets explore many recipes cheaply and
    bracket 0 evaluates a few recipes at full data. unlike halving, the total number of
    trial evaluations across all brackets is capped by --trials: when the classic schedule
    costs more, every bracket's starting count is scaled down proportionally (minimum 1).
    """

    name: str = "hyperband"

    def __init__(self) -> None:
        self._max_trials = 0

    def _brackets(self, space: SearchSpace, max_trials: int) -> list[tuple[int, list[int]]]:
        """[(start_rung_index, [configs per stage])] in execution order, within budget."""

        eta = space.eta
        s_max = len(space.rungs) - 1
        raw: list[tuple[int, int]] = []
        for s in range(s_max, -1, -1):
            n = math.ceil((s_max + 1) / (s + 1) * (eta**s))
            raw.append((s_max - s, n))

        def stages(start: int, n: int) -> list[int]:
            counts = []
            for i in range(len(space.rungs) - start):
                counts.append(max(1, n // (eta**i)))
            return counts

        total = sum(sum(stages(start, n)) for start, n in raw)
        if total > max_trials:
            scale = max_trials / total
            raw = [(start, max(1, int(math.floor(n * scale)))) for start, n in raw]
        plan: list[tuple[int, list[int]]] = []
        spent = 0
        for start, n in raw:
            counts = stages(start, n)
            if spent + len(counts) > max_trials and plan:
                break
            # trim this bracket's stages if it alone would overflow the budget.
            while counts and spent + len(counts) > max_trials:
                counts = counts[:-1]
            if not counts:
                break
            plan.append((start, counts))
            spent += sum(counts)
        return plan

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        self._max_trials = max_trials
        brackets = self._brackets(space, max_trials)
        if not brackets:
            return []
        start, counts = brackets[0]
        return self._fresh(space, bracket=0, start=start, count=min(counts[0], max_trials), seed=seed, seen=set())

    def _fresh(
        self,
        space: SearchSpace,
        *,
        bracket: int,
        start: int,
        count: int,
        seed: int,
        seen: set[Recipe],
    ) -> list[TrialSpec]:
        rng = random.Random(seed + 7919 * (bracket + 1))
        specs: list[TrialSpec] = []
        local_seen = set(seen)
        for idx in range(count):
            recipe = unseen_random_recipe(space, rng, local_seen)
            if recipe is None:
                break
            local_seen.add(recipe)
            specs.append(
                make_spec(
                    space,
                    recipe,
                    trial_id=f"hb-b{bracket}-i0-t{idx:03d}-{recipe_tag(space, recipe)}",
                    rung=start,
                    data_fraction=space.rungs[start],
                    seed=rng.randint(0, 2**31 - 1),
                )
            )
        return specs

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        budget = self._max_trials or len(previous)
        remaining = budget - len(previous)
        if remaining <= 0 or not previous:
            return []
        brackets = self._brackets(space, budget)
        parsed = [(res, _parse(res.trial_id)) for res in previous]
        mine = [(res, tag) for res, tag in parsed if tag is not None]
        if not mine:
            return []
        bracket = max(tag[0] for _, tag in mine)
        if bracket >= len(brackets):
            return []
        start, counts = brackets[bracket]
        stage = max(tag[1] for _, tag in mine if tag[0] == bracket)
        if stage + 1 < len(counts):
            current = [res for res, tag in mine if tag[0] == bracket and tag[1] == stage and res.status == "ok"]
            ranked = sorted(
                current,
                key=lambda r: (-(oriented_score(r, space) if oriented_score(r, space) is not None else float("-inf")), r.trial_id),
            )
            keep = min(counts[stage + 1], max(1, len(ranked) // space.eta)) if ranked else 0
            rng = random.Random(seed + 104729 * (bracket + 1) + stage)
            next_rung_idx = start + stage + 1
            promoted: list[TrialSpec] = []
            for idx, res in enumerate(ranked[:keep][:remaining]):
                recipe = recipe_from_spec(space, res.spec)
                if recipe is None:
                    continue
                promoted.append(
                    make_spec(
                        space,
                        recipe,
                        trial_id=f"hb-b{bracket}-i{stage + 1}-t{idx:03d}-{recipe_tag(space, recipe)}",
                        rung=next_rung_idx,
                        data_fraction=space.rungs[next_rung_idx],
                        seed=rng.randint(0, 2**31 - 1),
                    )
                )
            if promoted:
                return promoted
        next_bracket = bracket + 1
        if next_bracket >= len(brackets):
            return []
        start, counts = brackets[next_bracket]
        seen = {r for r in (recipe_from_spec(space, res.spec) for res in previous) if r is not None}
        return self._fresh(
            space,
            bracket=next_bracket,
            start=start,
            count=min(counts[0], remaining),
            seed=seed,
            seen=seen,
        )


def recipe_tag(space: SearchSpace, recipe: Recipe) -> str:
    from hybrid_classifier.search.recipe_space import recipe_key

    return recipe_key(space, recipe)[:6]
