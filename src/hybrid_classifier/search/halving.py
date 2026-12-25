"""successive halving (multi-fidelity rung promotion) search strategy."""

from __future__ import annotations

import random
from typing import Sequence

from hybrid_classifier.search.monte_carlo import _sample_recipe
from hybrid_classifier.search.protocol import (
    ObjectiveSpec,
    SearchSpace,
    TrialResult,
    TrialSpec,
)


def _rank_key(result: TrialResult, primary: ObjectiveSpec) -> tuple[float, str]:
    raw = result.metrics.get(primary.metric)
    if raw is None:
        score = float("-inf")
    else:
        score = float(raw) if primary.direction == "max" else -float(raw)
    # negate score so ascending sort puts best first; tie-break deterministically by trial_id.
    return (-score, result.trial_id)


class SuccessiveHalvingStrategy:
    """prunes weak candidates on smaller data fractions before promoting winners.

    rungs are defined by space.rungs (strictly increasing fractions in (0, 1]) and
    space.eta (>= 2). rung 0 evaluates max_trials candidates on rungs[0]; each next
    rung keeps max(1, len(completed) // eta) top configs by the primary objective.
    """

    name: str = "halving"

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        rng = random.Random(seed)
        seen: set[str] = set()
        specs: list[TrialSpec] = []
        frac = space.rungs[0]
        max_dedup_attempts = max(16, max_trials * 4)

        for idx in range(max_trials):
            encoder, head, profile, hyperparams, key = _sample_recipe(space, rng)
            attempts = 0
            while key in seen and attempts < max_dedup_attempts:
                encoder, head, profile, hyperparams, key = _sample_recipe(space, rng)
                attempts += 1
            seen.add(key)
            trial_seed = rng.randint(0, 2**31 - 1)
            specs.append(
                TrialSpec(
                    trial_id=f"sh-r0-t{idx:03d}-{key[:6]}",
                    config_key=key,
                    rung=0,
                    data_fraction=frac,
                    encoder=encoder,
                    head=head,
                    profile=profile,
                    hyperparams=hyperparams,
                    seed=trial_seed,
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
        if not previous:
            return []
        current_rung = max(r.rung for r in previous)
        next_idx = current_rung + 1
        if next_idx >= len(space.rungs):
            return []

        completed = [r for r in previous if r.rung == current_rung and r.status == "ok"]
        if not completed:
            return []

        primary = space.objectives[0]
        ranked = sorted(completed, key=lambda r: _rank_key(r, primary))
        keep = max(1, len(ranked) // space.eta)
        promoted = ranked[:keep]
        next_frac = space.rungs[next_idx]
        rng = random.Random(seed + next_idx * 9973)

        specs: list[TrialSpec] = []
        for idx, res in enumerate(promoted):
            raw_spec = res.spec
            specs.append(
                TrialSpec(
                    trial_id=f"sh-r{next_idx}-t{idx:03d}-{res.config_key[:6]}",
                    config_key=res.config_key,
                    rung=next_idx,
                    data_fraction=next_frac,
                    encoder=dict(raw_spec.get("encoder", {})),
                    head=dict(raw_spec.get("head", {})),
                    profile=str(raw_spec.get("profile", "balanced")),
                    hyperparams=dict(raw_spec.get("hyperparams", {})),
                    seed=rng.randint(0, 2**31 - 1),
                )
            )
        return specs
