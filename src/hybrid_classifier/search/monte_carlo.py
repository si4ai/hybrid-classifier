"""seeded monte carlo random recipe search strategy."""

from __future__ import annotations

import random
from typing import Any, Sequence

from hybrid_classifier.search.protocol import (
    SearchSpace,
    TrialResult,
    TrialSpec,
    config_fingerprint,
)


def _sample_recipe(
    space: SearchSpace,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any], str]:
    encoder = dict(rng.choice(space.encoders))
    head = dict(rng.choice(space.heads))
    profile = str(rng.choice(space.profiles))
    hyperparams = {
        key: rng.choice(vals) for key, vals in sorted(space.hyperparams.items())
    }
    key = config_fingerprint(
        encoder=encoder,
        head=head,
        profile=profile,
        hyperparams=hyperparams,
    )
    return encoder, head, profile, hyperparams, key


class MonteCarloStrategy:
    """seeded random recipe sampler over encoders, heads, profiles, and hyperparams."""

    name: str = "monte_carlo"

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        rng = random.Random(seed)
        seen: set[str] = set()
        specs: list[TrialSpec] = []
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
                    trial_id=f"mc-r0-t{idx:03d}-{key[:6]}",
                    config_key=key,
                    rung=0,
                    data_fraction=1.0,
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
        """single-fidelity strategy: no subsequent rungs after plan()."""

        return []
