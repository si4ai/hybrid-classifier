"""TOML configuration loader with preset inheritance, feature adapters, and CLI precedence."""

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
    EstimatorModelConfig,
    EncoderCacheConfig,
    EncoderConfig,
    FeatureAdapterConfig,
    CalibrationConfig,
    HeadConfig,
    JudgeConfig,
    MinerConfig,
    PrecheckConfig,
    PrecheckRuleConfig,
    RuntimeConfig,
    build_profile,
)
from hybrid_classifier.estimators.policy import (
    BUILTIN_ESTIMATOR_PRESETS,
    BucketSpec,
    EstimatorProfile,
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


def _profiles_table(name: str, table: dict[str, Any]) -> dict[str, Any]:
    """return classifiers.<name>.profiles, rejecting a non-table value with a fix hint."""
    raw = table.get("profiles", {})
    if not isinstance(raw, dict):
        got = "a list" if isinstance(raw, list) else f"a {type(raw).__name__} value"
        raise ValueError(
            f"classifiers.{name}.profiles must be a TOML table (not {got}); "
            f"define each profile as a table [classifiers.{name}.profiles.<profile>], "
            f"for example [classifiers.{name}.profiles.balanced] with preset = 'balanced'"
        )
    return dict(raw)


def _parse_estimator_profiles(
    name: str,
    table: dict[str, Any],
    default_profile: str,
    active_profiles: tuple[str, ...],
) -> dict[str, EstimatorProfile]:
    raw_profiles = _profiles_table(name, table)
    for needed in (default_profile, *active_profiles):
        if needed not in raw_profiles:
            if needed in BUILTIN_ESTIMATOR_PRESETS:
                raw_profiles[needed] = {"preset": needed}
            else:
                raise ValueError(f"estimator {name!r} references undefined profile {needed!r}")
    profiles: dict[str, EstimatorProfile] = {}
    for p_name, p_table in raw_profiles.items():
        preset_name = str(p_table.get("preset", p_name if p_name in BUILTIN_ESTIMATOR_PRESETS else "balanced"))
        if preset_name not in BUILTIN_ESTIMATOR_PRESETS:
            raise ValueError(f"unknown estimator preset {preset_name!r} for profile {p_name!r}")
        preset = BUILTIN_ESTIMATOR_PRESETS[preset_name]
        overridden = "max_relative_width" in p_table or "interval_z" in p_table
        profiles[p_name] = EstimatorProfile(
            name=p_name,
            preset=preset_name,
            max_relative_width=float(p_table.get("max_relative_width", preset.max_relative_width)),
            interval_z=float(p_table.get("interval_z", 1.96)),
            preferred_error=preset.preferred_error,
            rationale=str(p_table.get("rationale", preset.rationale)),
            source="config" if overridden else "preset",
        )
    return profiles


def _parse_classifier(
    name: str,
    table: dict[str, Any],
    presets: dict[PresetKind, PresetDefinition],
) -> ClassifierConfig:
    labels = tuple(str(x) for x in table.get("labels", ()))
    raw_profiles = _profiles_table(name, table)
    task = str(table.get("task", table.get("mode", "classifier")))
    if "task" in table and "mode" in table and str(table["task"]) != str(table["mode"]):
        raise ValueError(f"classifier {name!r} sets conflicting task and mode")
    default_profile = str(
        table.get("default_profile", "balanced")
    )
    raw_active = table.get("active_profiles", [default_profile])
    active_profiles = tuple(str(x) for x in raw_active)

    profiles = {}
    from hybrid_classifier.tasks import default_registry

    registry = default_registry()
    numeric_target = registry.has(task) and registry.get(task).uses_numeric_target()
    if not numeric_target:
        for p_name, p_table in raw_profiles.items():
            profiles[p_name] = build_profile(p_name, p_table, presets)
        for needed in (default_profile, *active_profiles):
            if needed not in profiles:
                if needed in presets:
                    profiles[needed] = build_profile(needed, {"preset": needed}, presets)
                else:
                    raise ValueError(
                        f"classifier {name!r} references undefined profile {needed!r}"
                    )

    enc_raw = table.get("encoder", {})
    lora_targets_raw = enc_raw.get("lora_target_modules", ("query", "value"))
    encoder = EncoderConfig(
        type=str(enc_raw.get("type", "hash_projection")),
        encoder_id=str(enc_raw.get("encoder_id", "hash-proj-v1")),
        revision=str(enc_raw.get("revision", "1")),
        device=str(enc_raw.get("device", "cpu")),
        dtype=str(enc_raw.get("dtype", "float32")),
        dims=int(enc_raw.get("dims", 128)),
        model_name=str(enc_raw.get("model_name", "")),
        strategy=str(enc_raw.get("strategy", "projection_finetune")),
        base_encoder=str(enc_raw.get("base_encoder", "hash_projection")),
        input_dims=int(enc_raw.get("input_dims", 256)),
        epochs=int(enc_raw.get("epochs", 15)),
        learning_rate=float(enc_raw.get("learning_rate", 0.05)),
        l2=float(enc_raw.get("l2", 0.001)),
        margin=float(enc_raw.get("margin", 0.25)),
        pairs_per_example=int(enc_raw.get("pairs_per_example", 4)),
        lora_r=int(enc_raw.get("lora_r", 8)),
        lora_alpha=int(enc_raw.get("lora_alpha", 16)),
        lora_dropout=float(enc_raw.get("lora_dropout", 0.05)),
        lora_target_modules=tuple(str(m) for m in lora_targets_raw),
        batch_size=int(enc_raw.get("batch_size", 16)),
        seed=int(enc_raw.get("seed", 0)),
        checkpoint_dir=str(enc_raw.get("checkpoint_dir", "")),
        backend=str(enc_raw.get("backend", "")),
        model_path=str(enc_raw.get("model_path", "")),
        onnx_path=str(enc_raw.get("onnx_path", "")),
        quantization=str(enc_raw.get("quantization", enc_raw.get("quantize", "fp32"))),
        pooling=str(enc_raw.get("pooling", "auto")),
        intra_op_num_threads=int(enc_raw.get("intra_op_num_threads", 0)),
    )

    feat_raw = table.get("features", {})
    features = FeatureAdapterConfig(
        type=str(feat_raw.get("type", "text")),
        metadata_fields=tuple(str(x) for x in feat_raw.get("metadata_fields", ())),
        signal_keys=tuple(str(x) for x in feat_raw.get("signal_keys", ())),
        include_text=bool(feat_raw.get("include_text", True)),
        signal_prefix=str(feat_raw.get("signal_prefix", "sig")),
    )

    head_raw = table.get("head", {})
    head = HeadConfig(
        type=str(head_raw.get("type", "linear_logistic")),
        learning_rate=float(head_raw.get("learning_rate", 0.2)),
        epochs=int(head_raw.get("epochs", 80)),
        l2=float(head_raw.get("l2", 0.01)),
    )

    cal_raw = table.get("calibration", {})
    if isinstance(cal_raw, str):
        calibration = CalibrationConfig(method=cal_raw)
    elif isinstance(cal_raw, dict):
        calibration = CalibrationConfig(
            method=str(cal_raw.get("method", "none")),
            bins=int(cal_raw.get("bins", 10)),
        )
    else:
        calibration = CalibrationConfig()

    judge_raw = table.get("judge", {})
    max_tok_win = judge_raw.get("max_tokens_per_window")
    max_tok = judge_raw.get("max_tokens")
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
        max_tokens_per_window=None if max_tok_win is None else int(max_tok_win),
        max_tokens=None if max_tok is None else int(max_tok),
        lease_ttl_s=float(judge_raw.get("lease_ttl_s", 60.0)),
        timeout_s=float(judge_raw.get("timeout_s", 30.0)),
        budget_window=str(judge_raw.get("budget_window", "default")),
        max_retries=int(judge_raw.get("max_retries", 0)),
        pricing_table_version=str(judge_raw.get("pricing_table_version", "none")),
        candidate_scope=str(judge_raw.get("candidate_scope", "gray")),
        include_local_scores=bool(judge_raw.get("include_local_scores", False)),
        local_scores_top_k=(
            None
            if judge_raw.get("local_scores_top_k") is None
            else int(judge_raw["local_scores_top_k"])
        ),
        poll_timeout_s=float(judge_raw.get("poll_timeout_s", 0.0)),
    )

    estimator_profiles: dict[str, EstimatorProfile] = {}
    buckets: BucketSpec | None = None
    est_raw = table.get("estimator", {})
    estimator = EstimatorModelConfig(
        type=str(est_raw.get("type", "ridge_ensemble")),
        l2=float(est_raw.get("l2", 1.0)),
        members=int(est_raw.get("members", 5)),
        seed=int(est_raw.get("seed", 0)),
    )
    if numeric_target:
        estimator_profiles = _parse_estimator_profiles(
            name, table, default_profile, active_profiles
        )
        profiles = {}
        buckets_raw = table.get("buckets")
        if buckets_raw:
            buckets = BucketSpec(
                edges=tuple(float(x) for x in buckets_raw.get("edges", ())),
                labels=tuple(str(x) for x in buckets_raw.get("labels", ())),
            )

    miners_raw = table.get("miners", ())
    miners: list[MinerConfig] = []
    if isinstance(miners_raw, (list, tuple)):
        for m_tbl in miners_raw:
            if not isinstance(m_tbl, dict):
                continue
            miners.append(
                MinerConfig(
                    type=str(m_tbl.get("type", "escalation_log")),
                    path=str(m_tbl.get("path", "")),
                    limit=int(m_tbl.get("limit", 200)),
                    only_escalated=bool(m_tbl.get("only_escalated", True)),
                    require_verdict=bool(m_tbl.get("require_verdict", True)),
                    high_confidence_fp_threshold=float(
                        m_tbl.get("high_confidence_fp_threshold", 0.70)
                    ),
                    high_confidence_fn_threshold=float(
                        m_tbl.get("high_confidence_fn_threshold", 0.30)
                    ),
                    boundary_center=float(m_tbl.get("boundary_center", 0.50)),
                    boundary_margin=float(m_tbl.get("boundary_margin", 0.15)),
                    include_near_boundary=bool(m_tbl.get("include_near_boundary", True)),
                )
            )

    return ClassifierConfig(
        name=name,
        labels=labels,
        default_profile=default_profile,
        active_profiles=active_profiles,
        profiles=profiles,
        encoder=encoder,
        features=features,
        head=head,
        calibration=calibration,
        judge=judge,
        preload=bool(table.get("preload", False)),
        task=task,
        target=str(table.get("target", "target")),
        estimator=estimator,
        estimator_profiles=estimator_profiles,
        buckets=buckets,
        cascade_delimiter=(
            None if table.get("cascade_delimiter") is None else str(table["cascade_delimiter"])
        ),
        cascade_top2_fallback=(
            None
            if table.get("cascade_top2_fallback") is None
            else bool(table["cascade_top2_fallback"])
        ),
        miners=tuple(miners),
        precheck=_parse_precheck(name, table),
    )



def _parse_precheck(name: str, table: dict[str, Any]) -> PrecheckConfig:
    raw = table.get("precheck")
    if raw is None:
        return PrecheckConfig()
    if not isinstance(raw, dict):
        raise ValueError(
            f"classifier {name!r} precheck must be a table, for example "
            "[classifiers.<name>.precheck] with preset = 'ci_triage'"
        )
    labels_raw = raw.get("labels", {})
    if labels_raw and not isinstance(labels_raw, dict):
        raise ValueError(
            f"classifier {name!r} precheck.labels must be a table of decision = label"
        )
    rules_raw = raw.get("rules", ())
    rules: list[PrecheckRuleConfig] = []
    if isinstance(rules_raw, (list, tuple)):
        for idx, rule in enumerate(rules_raw):
            if not isinstance(rule, dict):
                raise ValueError(f"classifier {name!r} precheck.rules[{idx}] must be a table")
            label = rule.get("label")
            rules.append(
                PrecheckRuleConfig(
                    id=str(rule.get("id", "")),
                    kind=str(rule.get("kind", "")),
                    label=None if label is None else str(label),
                    pattern=str(rule.get("pattern", "")),
                    field=str(rule.get("field", "text")),
                    value=str(rule.get("value", "")),
                    limit=int(rule.get("limit", 0)),
                    ignore_case=bool(rule.get("ignore_case", False)),
                )
            )
    elif rules_raw:
        raise ValueError(f"classifier {name!r} precheck.rules must be an array of tables")
    preset = str(raw.get("preset", "") or "")
    enabled = bool(raw.get("enabled", True if preset or rules else False))
    return PrecheckConfig(
        enabled=enabled,
        preset=preset,
        labels=tuple((str(k), str(v)) for k, v in dict(labels_raw).items()),
        rules=tuple(rules),
    )


def load_config_dict(
    data: dict[str, Any],
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> CatalogConfig:
    """build and validate a CatalogConfig from a parsed TOML dict plus CLI overrides."""

    rt_raw = data.get("runtime", {})
    runtime = RuntimeConfig(
        artifact_dir=str(rt_raw.get("artifact_dir", "artifacts")),
        state_dir=str(rt_raw.get("state_dir", "state")),
        max_workers=int(rt_raw.get("max_workers", 4)),
        env_id=str(rt_raw.get("env_id", "")),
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
    """load and validate a TOML config file with optional CLI overrides."""

    raw_bytes = Path(path).read_bytes()
    data = tomllib.loads(raw_bytes.decode("utf-8"))
    cfg = load_config_dict(data, cli_overrides=cli_overrides)
    return _resolve_miner_paths(cfg, Path(path).resolve().parent)


def _resolve_relative_miner_path(path: str, base_dir: Path) -> Path:
    """resolve a relative miner path against the config directory, falling back to cwd.

    the config directory wins when the file (or directory) exists there. when it does
    not, but the same relative path exists under the working directory, the working
    directory copy is used, so a config kept in a subdirectory still finds logs written
    next to the command. when neither exists, the config-directory path is kept and the
    miner later treats it as an empty source.
    """
    config_path = base_dir / path
    if config_path.exists():
        return config_path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path.resolve()
    return config_path


def _resolve_miner_paths(cfg: CatalogConfig, base_dir: Path) -> CatalogConfig:
    """make relative configured miner paths relative to the config file directory."""

    changed = False
    classifiers = dict(cfg.classifiers)
    for name, clf in cfg.classifiers.items():
        miners = []
        for miner in clf.miners:
            if miner.path and not Path(miner.path).is_absolute():
                miner = replace(miner, path=str(_resolve_relative_miner_path(miner.path, base_dir)))
                changed = True
            miners.append(miner)
        if changed:
            classifiers[name] = replace(clf, miners=tuple(miners))
    if not changed:
        return cfg
    return replace(cfg, classifiers=classifiers)
