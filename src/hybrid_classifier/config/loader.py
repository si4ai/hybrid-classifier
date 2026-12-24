"""TOML configuration loader with preset inheritance and CLI precedence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.config.schema import (
    CatalogConfig,
    ClassifierConfig,
    EncoderCacheConfig,
    EncoderConfig,
    HeadConfig,
    JudgeConfig,
    RuntimeConfig,
    build_profile,
)
from hybrid_classifier.models import PresetKind, ThresholdBand


def _parse_presets(raw_presets: dict[str, Any]) -> dict[PresetKind, PresetDefinition]:
    merged: dict[PresetKind, PresetDefinition] = dict(BUILTIN_PRESETS)
    for key, table in raw_presets.items():
        if key not in ("recall", "balanced", "precision"):
            raise ValueError(f"Unsupported preset name {key!r}; expected recall, balanced, or precision")
        preset_key: PresetKind = key
        base = merged[preset_key]
        low = float(table.get("low", base.default_band.low))
        high = float(table.get("high", base.default_band.high))
        merged[preset_key] = PresetDefinition(
            name=preset_key,
            objective=str(table.get("objective", base.objective)),
            default_band=ThresholdBand(low=low, high=high, source=f"preset:{preset_key}"),
            gray_fallback=table.get("gray_fallback", base.gray_fallback),
            preferred_error=table.get("preferred_error", base.preferred_error),
            precision_floor=(
                float(table["precision_floor"])
                if "precision_floor" in table
                else base.precision_floor
            ),
            recall_floor=(
                float(table["recall_floor"]) if "recall_floor" in table else base.recall_floor
            ),
            rationale=str(table.get("rationale", base.rationale)),
        )
    return merged


def _parse_classifier(
    name: str,
    table: dict[str, Any],
    presets: dict[PresetKind, PresetDefinition],
) -> ClassifierConfig:
    labels = tuple(str(x) for x in table.get("labels", ()))
    raw_profiles = dict(table.get("profiles", {}))
    default_profile = str(table.get("default_profile", "balanced"))
    raw_active = table.get("active_profiles", [default_profile])
    active_profiles = tuple(str(x) for x in raw_active)

    profiles = {}
    for p_name, p_table in raw_profiles.items():
        profiles[p_name] = build_profile(p_name, p_table, presets)
    for needed in (default_profile, *active_profiles):
        if needed not in profiles:
            if needed in presets:
                profiles[needed] = build_profile(needed, {"preset": needed}, presets)
            else:
                raise ValueError(
                    f"Classifier {name!r} references undefined profile {needed!r}"
                )

    enc_raw = table.get("encoder", {})
    encoder = EncoderConfig(
        type=str(enc_raw.get("type", "hash_projection")),
        encoder_id=str(enc_raw.get("encoder_id", "hash-proj-v1")),
        revision=str(enc_raw.get("revision", "1")),
        device=str(enc_raw.get("device", "cpu")),
        dtype=str(enc_raw.get("dtype", "float32")),
        dims=int(enc_raw.get("dims", 128)),
        model_name=str(enc_raw.get("model_name", "")),
    )

    head_raw = table.get("head", {})
    head = HeadConfig(
        type=str(head_raw.get("type", "linear_logistic")),
        learning_rate=float(head_raw.get("learning_rate", 0.2)),
        epochs=int(head_raw.get("epochs", 80)),
        l2=float(head_raw.get("l2", 0.01)),
    )

    judge_raw = table.get("judge", {})
    judge = JudgeConfig(
        adapter=str(judge_raw.get("adapter", "noop")),
        mode=judge_raw.get("mode", "off"),
        max_calls_per_run=int(judge_raw.get("max_calls_per_run", 200)),
        max_concurrency=int(judge_raw.get("max_concurrency", 4)),
        queue_dir=str(judge_raw.get("queue_dir", "")),
        command=tuple(str(c) for c in judge_raw.get("command", ())),
        endpoint=str(judge_raw.get("endpoint", "")),
        model=str(judge_raw.get("model", "")),
        api_key_env=str(judge_raw.get("api_key_env", "OPENAI_API_KEY")),
    )

    return ClassifierConfig(
        name=name,
        labels=labels,
        default_profile=default_profile,
        active_profiles=active_profiles,
        profiles=profiles,
        encoder=encoder,
        head=head,
        judge=judge,
        preload=bool(table.get("preload", False)),
    )


def load_config_dict(
    data: dict[str, Any],
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> CatalogConfig:
    """Build and validate a CatalogConfig from a parsed TOML dict plus CLI overrides."""

    rt_raw = data.get("runtime", {})
    runtime = RuntimeConfig(
        artifact_dir=str(rt_raw.get("artifact_dir", "artifacts")),
        state_dir=str(rt_raw.get("state_dir", "state")),
        max_workers=int(rt_raw.get("max_workers", 4)),
    )

    ec_raw = data.get("encoder_cache", {})
    encoder_cache = EncoderCacheConfig(
        max_batch_size=int(ec_raw.get("max_batch_size", 64)),
        max_wait_ms=int(ec_raw.get("max_wait_ms", 5)),
        embedding_cache=bool(ec_raw.get("embedding_cache", True)),
    )

    presets = _parse_presets(data.get("presets", {}))
    classifiers: dict[str, ClassifierConfig] = {}
    for name, table in data.get("classifiers", {}).items():
        classifiers[name] = _parse_classifier(name, table, presets)

    if cli_overrides:
        target_clf = cli_overrides.get("classifier")
        if target_clf and target_clf in classifiers:
            clf = classifiers[target_clf]
            target_profile = cli_overrides.get("profile") or clf.default_profile
            if target_profile in clf.profiles:
                prof = clf.profiles[target_profile]
                low = (
                    float(cli_overrides["threshold_low"])
                    if cli_overrides.get("threshold_low") is not None
                    else prof.default_band.low
                )
                high = (
                    float(cli_overrides["threshold_high"])
                    if cli_overrides.get("threshold_high") is not None
                    else prof.default_band.high
                )
                updated_prof = replace(
                    prof,
                    default_band=ThresholdBand(low=low, high=high, source="cli"),
                )
                new_profiles = dict(clf.profiles)
                new_profiles[target_profile] = updated_prof
                clf = replace(clf, profiles=new_profiles)
            if cli_overrides.get("judge_mode"):
                clf = replace(clf, judge=replace(clf.judge, mode=cli_overrides["judge_mode"]))
            classifiers[target_clf] = clf

    cfg = CatalogConfig(
        runtime=runtime,
        encoder_cache=encoder_cache,
        presets=presets,
        classifiers=classifiers,
    )
    cfg.validate()
    return cfg


def load_config(
    path: str | Path,
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> CatalogConfig:
    """Load and validate a TOML config file with optional CLI overrides."""

    raw_bytes = Path(path).read_bytes()
    data = tomllib.loads(raw_bytes.decode("utf-8"))
    return load_config_dict(data, cli_overrides=cli_overrides)
