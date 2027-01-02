"""folder-based TOML recipe discovery, exact lookup order, conflict check, and init scaffolding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_classifier.recipes.schema import (
    RecipeSpec,
    RecipeValidationError,
    deep_merge_recipe,
    parse_raw_toml_recipe,
    validate_recipe_dict,
)

BUILTINS_DIR = Path(__file__).resolve().parent / "builtins"


@dataclass(frozen=True)
class RecipeEntry:
    name: str
    path: Path
    source: str  # "builtin" | "local"
    description: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "source": self.source,
            "description": self.description,
            "kind": self.kind,
        }


def _scan_toml_dir(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not folder.is_dir():
        return found
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() == ".toml":
            found[p.stem] = p
    return found


def check_default_recipe_conflict(cwd: Path) -> None:
    """fail fast if both ./recipe.toml and ./recipes/recipe.toml exist and differ."""
    root_toml = cwd / "recipe.toml"
    nested_toml = cwd / "recipes" / "recipe.toml"
    if root_toml.is_file() and nested_toml.is_file():
        if root_toml.read_bytes() != nested_toml.read_bytes():
            raise RecipeValidationError(
                f"conflicting default recipes: both {root_toml} and {nested_toml} exist with different contents; "
                "keep only one or pass an explicit recipe path"
            )


def discover_recipe_paths(*, recipes_dir: str | Path | None = None, cwd: str | Path | None = None) -> dict[str, tuple[Path, str]]:
    """discover TOML recipes from packaged builtins/, ./recipes/, and --recipes-dir."""
    out: dict[str, tuple[Path, str]] = {}
    for name, path in _scan_toml_dir(BUILTINS_DIR).items():
        out[name] = (path, "builtin")
    base_cwd = Path(cwd) if cwd is not None else Path.cwd()
    for name, path in _scan_toml_dir(base_cwd / "recipes").items():
        out[name] = (path, "local")
    if recipes_dir is not None:
        for name, path in _scan_toml_dir(Path(recipes_dir)).items():
            out[name] = (path, "local")
    return out


def list_recipes(*, recipes_dir: str | Path | None = None, cwd: str | Path | None = None) -> list[RecipeEntry]:
    entries: list[RecipeEntry] = []
    discovered = discover_recipe_paths(recipes_dir=recipes_dir, cwd=cwd)
    for name in sorted(discovered):
        path, source = discovered[name]
        raw, _, _ = parse_raw_toml_recipe(path)
        rec = raw.get("recipe") or {}
        entries.append(
            RecipeEntry(
                name=str(rec.get("name", name)),
                path=path,
                source=source,
                description=str(rec.get("description", "")),
                kind=str((raw.get("train") or {}).get("kind", "blend_onnx" if raw.get("members") else "cpu_linear")),
            )
        )
    return entries


def resolve_recipe_path(
    recipe: str | Path | None = None,
    *,
    recipes_dir: str | Path | None = None,
    cwd: str | Path | None = None,
    has_teacher_oof: bool = False,
) -> Path:
    """resolve recipe path using the exact shared CLI/API lookup order.

    Unnamed run:
      - fail fast if ./recipe.toml and ./recipes/recipe.toml both exist and differ
      - use ./recipe.toml if present
      - else built-in cpu-distill if has_teacher_oof else cpu-fast

    Named run:
      1. explicit .toml path
      2. --recipes-dir/<name>.toml
      3. ./recipes/<name>.toml
      4. built-in <name>.toml
    """
    base_cwd = Path(cwd) if cwd is not None else Path.cwd()
    if recipe is None or str(recipe).strip() == "recipe":
        check_default_recipe_conflict(base_cwd)

    if recipe is None:
        local_toml = base_cwd / "recipe.toml"
        if local_toml.is_file():
            return local_toml
        default_name = "cpu-distill" if has_teacher_oof else "cpu-fast"
        return BUILTINS_DIR / f"{default_name}.toml"

    raw_str = str(recipe).strip()
    candidate = Path(raw_str)
    # 1. Explicit .toml path (or reject non-.toml file path)
    if candidate.is_file():
        if candidate.suffix.lower() != ".toml":
            raise RecipeValidationError(
                f"unsupported recipe format {candidate.suffix!r} for {candidate.name}; recipes must be .toml files"
            )
        return candidate
    if raw_str.endswith((".yaml", ".yml", ".json")):
        raise RecipeValidationError(
            f"unsupported recipe format for {raw_str!r}; recipes are TOML-only (.toml)"
        )

    stem = raw_str[:-5] if raw_str.endswith(".toml") else raw_str

    # 2. --recipes-dir/<name>.toml
    if recipes_dir is not None:
        in_dir = Path(recipes_dir) / f"{stem}.toml"
        if in_dir.is_file():
            return in_dir

    # 3. ./recipes/<name>.toml
    in_local = base_cwd / "recipes" / f"{stem}.toml"
    if in_local.is_file():
        return in_local

    # 4. built-in <name>.toml
    in_builtin = BUILTINS_DIR / f"{stem}.toml"
    if in_builtin.is_file():
        return in_builtin

    discovered = sorted(discover_recipe_paths(recipes_dir=recipes_dir, cwd=base_cwd))
    raise RecipeValidationError(f"unknown recipe {recipe!r}; available: {discovered}")


def _load_resolved_dict(
    path: Path,
    *,
    recipes_dir: str | Path | None = None,
    cwd: str | Path | None = None,
    seen: set[Path] | None = None,
) -> tuple[dict[str, Any], dict[str, int], str]:
    visited = set(seen or ())
    resolved = path.resolve()
    if resolved in visited:
        raise RecipeValidationError(f"cyclic recipe extends detected at {resolved}")
    visited.add(resolved)

    raw, line_map, sha = parse_raw_toml_recipe(resolved)
    rec = raw.get("recipe")
    extends = rec.get("extends") if isinstance(rec, dict) else None
    if extends is not None:
        if not isinstance(extends, str) or not extends.strip():
            raise RecipeValidationError(f"{resolved.name}: key 'recipe.extends': must be a non-empty string")
        parent_path = resolve_recipe_path(extends, recipes_dir=recipes_dir, cwd=cwd)
        parent_raw, _, _ = _load_resolved_dict(parent_path, recipes_dir=recipes_dir, cwd=cwd, seen=visited)
        merged = deep_merge_recipe(parent_raw, raw)
        return merged, line_map, sha
    return raw, line_map, sha


def load_recipe(
    recipe: str | Path | None = None,
    *,
    recipes_dir: str | Path | None = None,
    cwd: str | Path | None = None,
    has_teacher_oof: bool = False,
) -> RecipeSpec:
    """load and strictly validate a TOML recipe, recording resolved source_path and recipe_sha256."""
    path = resolve_recipe_path(
        recipe,
        recipes_dir=recipes_dir,
        cwd=cwd,
        has_teacher_oof=has_teacher_oof,
    )
    resolved_dict, line_map, sha = _load_resolved_dict(path, recipes_dir=recipes_dir, cwd=cwd)
    return validate_recipe_dict(resolved_dict, source_path=path, line_map=line_map, recipe_sha256=sha)


def init_recipe(
    *,
    from_builtin: str,
    output_path: str | Path,
    name: str | None = None,
    recipes_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """scaffold a custom TOML recipe extending a built-in TOML recipe."""
    parent_path = resolve_recipe_path(from_builtin, recipes_dir=recipes_dir)
    parent = load_recipe(parent_path, recipes_dir=recipes_dir)
    out = Path(output_path)
    if out.suffix.lower() != ".toml":
        raise RecipeValidationError("recipe output path must end with .toml")
    if out.exists() and not overwrite:
        raise RecipeValidationError(f"output file already exists: {out} (pass --overwrite to replace)")
    out.parent.mkdir(parents=True, exist_ok=True)
    recipe_name = name or out.stem
    wf = parent.gate.worst_fold_recall_floor if parent.gate.worst_fold_recall_floor is not None else 0.90
    content = (
        f'[recipe]\n'
        f'schema_version = "hc.recipe.v1"\n'
        f'name = "{recipe_name}"\n'
        f'extends = "{parent.name}"\n'
        f'description = "Custom recipe extending {parent.name}."\n'
        f'\n'
        f'[features]\n'
        f'# Override signals or TF-IDF limits here:\n'
        f'signals = []\n'
        f'\n'
        f'[gate]\n'
        f'recall_floor = {parent.gate.recall_floor}\n'
        f'worst_fold_recall_floor = {wf}\n'
    )
    out.write_text(content, encoding="utf-8")
    load_recipe(out, recipes_dir=recipes_dir)
    return out
