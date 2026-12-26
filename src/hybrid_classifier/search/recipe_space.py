"""discrete recipe coordinates shared by the search strategies."""

from __future__ import annotations

import json
import math
import random
from typing import Any, Sequence

from hybrid_classifier.search.protocol import (
    SearchSpace,
    TrialResult,
    TrialSpec,
    config_fingerprint,
)

# one recipe is a tuple of choice indexes: (encoder, head, profile, *hyperparams in sorted key order).
Recipe = tuple[int, ...]


def dimension_sizes(space: SearchSpace) -> tuple[int, ...]:
    """number of choices per recipe dimension."""

    return (
        len(space.encoders),
        len(space.heads),
        len(space.profiles),
        *(len(vals) for _, vals in sorted(space.hyperparams.items())),
    )


def space_size(space: SearchSpace) -> int:
    """count of distinct recipes in the cartesian product."""

    return math.prod(dimension_sizes(space))


def decode_index(space: SearchSpace, index: int) -> Recipe:
    """map a flat cartesian index to a recipe (last dimension varies fastest)."""

    sizes = dimension_sizes(space)
    coords = [0] * len(sizes)
    for pos in range(len(sizes) - 1, -1, -1):
        coords[pos] = index % sizes[pos]
        index //= sizes[pos]
    return tuple(coords)


def random_recipe(space: SearchSpace, rng: random.Random) -> Recipe:
    return tuple(rng.randrange(size) for size in dimension_sizes(space))


def recipe_parts(space: SearchSpace, recipe: Recipe) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    encoder = dict(space.encoders[recipe[0]])
    head = dict(space.heads[recipe[1]])
    profile = str(space.profiles[recipe[2]])
    keys = sorted(space.hyperparams)
    hyperparams = {key: space.hyperparams[key][recipe[3 + i]] for i, key in enumerate(keys)}
    return encoder, head, profile, hyperparams


def recipe_key(space: SearchSpace, recipe: Recipe) -> str:
    encoder, head, profile, hyperparams = recipe_parts(space, recipe)
    return config_fingerprint(encoder=encoder, head=head, profile=profile, hyperparams=hyperparams)


def family_key(space: SearchSpace, recipe: Recipe) -> str:
    """recipe family arm: encoder + head + profile, ignoring hyperparams."""

    encoder, head, profile, _ = recipe_parts(space, recipe)
    raw = json.dumps({"encoder": encoder, "head": head, "profile": profile}, sort_keys=True, default=str)
    return raw


def make_spec(
    space: SearchSpace,
    recipe: Recipe,
    *,
    trial_id: str,
    rung: int,
    data_fraction: float,
    seed: int,
) -> TrialSpec:
    encoder, head, profile, hyperparams = recipe_parts(space, recipe)
    return TrialSpec(
        trial_id=trial_id,
        config_key=config_fingerprint(encoder=encoder, head=head, profile=profile, hyperparams=hyperparams),
        rung=rung,
        data_fraction=data_fraction,
        encoder=encoder,
        head=head,
        profile=profile,
        hyperparams=hyperparams,
        seed=seed,
    )


def recipe_from_spec(space: SearchSpace, spec: dict[str, Any]) -> Recipe | None:
    """recover recipe coordinates from a recorded trial spec; None when it is not in the space."""

    def _find(options: Sequence[Any], value: Any) -> int | None:
        target = json.dumps(value, sort_keys=True, default=str)
        for idx, option in enumerate(options):
            if json.dumps(option, sort_keys=True, default=str) == target:
                return idx
        return None

    enc = _find([dict(e) for e in space.encoders], dict(spec.get("encoder", {})))
    head = _find([dict(h) for h in space.heads], dict(spec.get("head", {})))
    profile = str(spec.get("profile", ""))
    if enc is None or head is None or profile not in space.profiles:
        return None
    coords = [enc, head, list(space.profiles).index(profile)]
    hyper = dict(spec.get("hyperparams", {}))
    for key, vals in sorted(space.hyperparams.items()):
        idx = _find(list(vals), hyper.get(key))
        if idx is None:
            return None
        coords.append(idx)
    return tuple(coords)


def oriented_score(result: TrialResult, space: SearchSpace) -> float | None:
    """primary-objective score where larger is always better; None for failed or unscored trials."""

    if result.status != "ok":
        return None
    primary = space.objectives[0]
    raw = result.metrics.get(primary.metric)
    if raw is None:
        return None
    value = float(raw)
    return value if primary.direction == "max" else -value


def observations(space: SearchSpace, results: Sequence[TrialResult]) -> list[tuple[Recipe, float]]:
    """(recipe, oriented score) pairs for scored trials, best observation kept per recipe."""

    best: dict[Recipe, float] = {}
    for res in results:
        score = oriented_score(res, space)
        if score is None:
            continue
        recipe = recipe_from_spec(space, res.spec)
        if recipe is None:
            continue
        if recipe not in best or score > best[recipe]:
            best[recipe] = score
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))


def evaluated_recipes(space: SearchSpace, results: Sequence[TrialResult]) -> set[Recipe]:
    found: set[Recipe] = set()
    for res in results:
        recipe = recipe_from_spec(space, res.spec)
        if recipe is not None:
            found.add(recipe)
    return found


def unseen_random_recipe(
    space: SearchSpace,
    rng: random.Random,
    seen: set[Recipe],
    *,
    attempts: int = 64,
) -> Recipe | None:
    """random recipe not in seen; None when the space looks exhausted."""

    if len(seen) >= space_size(space):
        return None
    for _ in range(attempts):
        recipe = random_recipe(space, rng)
        if recipe not in seen:
            return recipe
    for index in range(space_size(space)):
        recipe = decode_index(space, index)
        if recipe not in seen:
            return recipe
    return None
