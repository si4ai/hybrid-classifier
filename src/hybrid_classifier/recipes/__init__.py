"""declarative TOML recipe catalog and 3-tier execution engine."""

from hybrid_classifier.recipes.engine import RecipeRunResult, run_recipe
from hybrid_classifier.recipes.gpu_stack import GpuDependencyError, GpuStackConfig, GpuStackResult
from hybrid_classifier.recipes.loader import (
    BUILTINS_DIR,
    RecipeEntry,
    check_default_recipe_conflict,
    init_recipe,
    list_recipes,
    load_recipe,
    resolve_recipe_path,
)
from hybrid_classifier.recipes.schema import RECIPE_SCHEMA_VERSION, RecipeSpec, RecipeValidationError

__all__ = [
    "BUILTINS_DIR",
    "RECIPE_SCHEMA_VERSION",
    "GpuDependencyError",
    "GpuStackConfig",
    "GpuStackResult",
    "RecipeEntry",
    "RecipeRunResult",
    "RecipeSpec",
    "RecipeValidationError",
    "check_default_recipe_conflict",
    "init_recipe",
    "list_recipes",
    "load_recipe",
    "resolve_recipe_path",
    "run_recipe",
]
