"""deterministic cartesian grid sweep search strategy."""

from __future__ import annotations

from typing import Sequence

from hybrid_classifier.search.protocol import SearchSpace, TrialResult, TrialSpec
from hybrid_classifier.search.recipe_space import decode_index, make_spec, space_size


def grid_indexes(total: int, max_trials: int) -> list[int]:
    """all indexes when the space fits the budget, else an even deterministic stride."""

    if total <= max_trials:
        return list(range(total))
    if max_trials == 1:
        return [0]
    picked = sorted({(i * (total - 1)) // (max_trials - 1) for i in range(max_trials)})
    return picked


class GridStrategy:
    """exhaustive cartesian sweep over the space, strided down to --trials when larger.

    every recipe is evaluated once at full data (single fidelity). when the product of
    choices exceeds max_trials, evenly spaced indexes across the flattened product are
    kept so the sample still spans every dimension instead of a prefix of one corner.
    """

    name: str = "grid"

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]:
        if max_trials <= 0:
            raise ValueError("max_trials must be positive")
        specs: list[TrialSpec] = []
        for idx, flat in enumerate(grid_indexes(space_size(space), max_trials)):
            recipe = decode_index(space, flat)
            specs.append(
                make_spec(
                    space,
                    recipe,
                    trial_id=f"grid-r0-t{idx:03d}",
                    rung=0,
                    data_fraction=1.0,
                    seed=seed,
                )
            )
        # trial ids get the config key suffix after construction for readability.
        return [
            TrialSpec(
                trial_id=f"{s.trial_id}-{s.config_key[:6]}",
                config_key=s.config_key,
                rung=s.rung,
                data_fraction=s.data_fraction,
                encoder=s.encoder,
                head=s.head,
                profile=s.profile,
                hyperparams=s.hyperparams,
                seed=s.seed,
            )
            for s in specs
        ]

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]:
        """single-fidelity strategy: no subsequent rungs after plan()."""

        return []
