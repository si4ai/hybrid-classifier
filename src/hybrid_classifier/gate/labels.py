"""shared binary label parsing for recipe runs and calibration/verification gates."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

_POSITIVE_ALIASES = frozenset({"1", "true", "pos", "positive", "yes"})
_NEGATIVE_ALIASES = frozenset({"0", "false", "neg", "negative", "no"})
_HINT = "set [train] pos_label in the recipe or pass --pos-label to hc gate"


def binary_value(value: Any) -> int | None:
    """return 0 or 1 for canonical binary encodings, otherwise None."""
    if isinstance(value, (bool, int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value in ("0", "1"):
        return int(value)
    return None


def require_both_classes(y: Sequence[Any], dataset: str) -> None:
    pos = 0
    neg = 0
    if len(y) == 0:
        raise ValueError(
            f"{dataset} dataset is empty or unlabeled; provide labeled rows with 'y', 'label', or 'labels' "
            "containing both positive and negative classes"
        )
    for idx, value in enumerate(y, 1):
        parsed = binary_value(value.item() if hasattr(value, "item") else value)
        if parsed is None:
            raise ValueError(f"{dataset} row {idx} is unlabeled or invalid: expected binary 0 or 1, got {value!r}")
        if parsed == 1:
            pos += 1
        else:
            neg += 1
    if pos == 0 or neg == 0:
        raise ValueError(
            f"{dataset} dataset contains only one class ({pos} positive, {neg} negative rows); "
            f"binary classification requires both positive and negative rows. Provide both classes or {_HINT}"
        )


def _is_categorical_mapping(mapping: Any) -> bool:
    return isinstance(mapping, Mapping) and isinstance(mapping.get("positive"), str)


def _select_positive(classes: Sequence[str]) -> str:
    """deterministically choose the positive class of two named classes."""
    ordered = sorted(classes)
    positives = [c for c in ordered if c.strip().lower() in _POSITIVE_ALIASES]
    if len(positives) == 1:
        return positives[0]
    negatives = [c for c in ordered if c.strip().lower() in _NEGATIVE_ALIASES]
    if len(negatives) == 1 and len(ordered) == 2:
        return next(c for c in ordered if c != negatives[0])
    for c in ordered:
        if c.startswith(("non_", "non-", "not_", "not-")):
            other = [x for x in ordered if x != c]
            if len(other) == 1 and c.split("_", 1)[-1].split("-", 1)[-1] == other[0]:
                return other[0]
    return ordered[0]


def resolve_labels(
    rows: Sequence[Mapping[str, Any]],
    pos_label: str | None = None,
    *,
    dataset: str = "training",
    frozen: Mapping[str, Any] | None = None,
    line_numbers: Sequence[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """parse 'y', else 'labels' arrays (as hc train does), else 'label', into binary targets.

    An empty 'labels' array is a negative row. The returned mapping names the positive
    (encoded as 1) and negative (encoded as 0) classes.
    """
    if len(rows) == 0:
        require_both_classes([], dataset)

    frozen_positive: str | None = None
    if frozen is not None:
        if not isinstance(frozen, Mapping) or "positive" not in frozen:
            raise ValueError(f"{dataset} dataset: invalid stored label_mapping; expected a positive label")
        if _is_categorical_mapping(frozen):
            frozen_positive = str(frozen["positive"])
    if pos_label is not None:
        pos_label = str(pos_label)
    effective = pos_label if pos_label is not None else frozen_positive

    # entry kinds: binary (canonical y), array, scalar
    entries: list[tuple[str, Any]] = []

    def loc(i: int) -> str:
        n = line_numbers[i] if line_numbers is not None else i + 1
        return f"{dataset} {'line' if line_numbers is not None else 'row'} {n}"

    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{loc(i)} must be a JSON object with 'y', 'label', or 'labels'")
        key = next((k for k in ("y", "labels", "label") if k in row), None)
        if key is None:
            raise ValueError(f"{loc(i)} is unlabeled: rows must contain 'y', 'label', or 'labels'")
        val = row[key]
        if val is None or (isinstance(val, str) and not val.strip()):
            raise ValueError(f"{loc(i)} is unlabeled: '{key}' is empty; provide a positive or negative label")
        if key == "labels" or (key == "label" and isinstance(val, (list, tuple))):
            if not isinstance(val, (list, tuple)):
                raise ValueError(
                    f"{loc(i)}: 'labels' must be a list of label strings (use [] for a negative row), "
                    f"got {type(val).__name__}"
                )
            arr: list[str] = []
            for item in val:
                if not isinstance(item, (str, int)) or isinstance(item, bool) or (isinstance(item, str) and not item.strip()):
                    raise ValueError(f"{loc(i)}: invalid item in '{key}': expected non-empty label strings, got {item!r}")
                arr.append(str(item))
            entries.append(("array", arr))
            continue
        if not isinstance(val, (str, int, float, bool)):
            raise ValueError(f"{loc(i)}: invalid '{key}' value {val!r}; expected a binary value or a label string")
        if isinstance(val, (int, float)) and not isinstance(val, (bool,)) and val not in (0, 1):
            if effective is None or str(val) != effective:
                raise ValueError(f"{loc(i)}: invalid '{key}' value {val!r}; expected binary 0 or 1")
        binary = binary_value(val)
        if (
            key == "label"
            and binary is not None
            and pos_label is None
            and frozen_positive is not None
            and str(val) != frozen_positive
            and str(val) != str(frozen.get("negative") if frozen is not None else None)
        ):
            entries.append(("binary", binary))
            continue
        if key == "y" and binary is not None:
            entries.append(("binary", binary))
        elif effective is None and binary is not None:
            entries.append(("binary", binary))
        else:
            entries.append(("scalar", str(val)))

    categorical = [(kind, val) for kind, val in entries if kind != "binary"]

    # Canonical numeric y rows may also carry the original names; retain those names for verification.
    binary_mapping: dict[str, Any] = {"positive": 1, "negative": 0}
    if not categorical:
        y = [int(val) for _, val in entries]
        require_both_classes(y, dataset)
        if all("y" in row for row in rows):
            pos_names: set[str] = set()
            neg_names: set[str] = set()
            empty_negative = False
            for row, target in zip(rows, y):
                names: list[Any] = []
                arr = row.get("labels")
                scalar = row.get("label")
                if isinstance(scalar, str) and scalar.strip():
                    names.append(scalar)
                elif isinstance(arr, (list, tuple)):
                    names.extend(x for x in arr if isinstance(x, str) and x.strip())
                    if not arr and target == 0:
                        empty_negative = True
                (pos_names if target == 1 else neg_names).update(names)
            if len(pos_names) == 1 and not (pos_names & neg_names):
                positive_name = next(iter(pos_names))
                if len(neg_names) == 1:
                    binary_mapping = {"positive": positive_name, "negative": next(iter(neg_names))}
                elif not neg_names and empty_negative:
                    binary_mapping = {"positive": positive_name, "negative": []}
        if _is_categorical_mapping(frozen):
            binary_mapping = dict(frozen)  # type: ignore[arg-type]
        return y, binary_mapping

    array_values = sorted({item for kind, val in categorical if kind == "array" for item in val})
    scalar_values = sorted({val for kind, val in categorical if kind == "scalar"})
    has_empty = any(kind == "array" and not val for kind, val in categorical)
    classes = sorted(set(array_values) | set(scalar_values))

    negative: Any = None
    positive: str

    if effective is not None:
        positive = effective
    elif has_empty:
        if len(array_values) > 1:
            raise ValueError(
                f"{dataset} dataset has multiple labels in 'labels' arrays: {array_values}; "
                f"choose the binary positive class: {_HINT}"
            )
        if not array_values:
            raise ValueError(
                f"{dataset} dataset contains only one class (0 positive, {len(categorical)} negative or unlabeled rows); "
                f"provide both positive and negative rows or {_HINT}"
            )
        positive = array_values[0]
    else:
        for i, (kind, val) in enumerate(entries):
            if kind == "array" and len(set(val)) > 1:
                raise ValueError(f"{loc(i)}: multiple labels {val!r}; choose the binary positive class: {_HINT}")
        if len(classes) == 1:
            # One named class cannot define a binary problem, even alongside mixed binary rows.
            raise ValueError(
                f"{dataset} dataset must contain both positive and negative classes; found only label {classes[0]!r}. "
                f"add both classes or {_HINT}"
            )
        if len(classes) > 2:
            raise ValueError(
                f"{dataset} dataset has {len(classes)} label classes {classes}; binary classification requires two. "
                f"To select one class, {_HINT}"
            )
        positive = _select_positive(classes)

    out: list[int] = []
    observed_negative: set[str] = set()
    observed_empty = False

    # When reusing a frozen mapping, reject labels that were not seen during selection.
    allowed_negative: set[str] | None = None
    if pos_label is None and frozen_positive is not None and frozen is not None:
        fn = frozen.get("negative")
        if isinstance(fn, str):
            allowed_negative = {fn}
        elif isinstance(fn, list):
            allowed_negative = {str(x) for x in fn}

    for i, (kind, val) in enumerate(entries):
        if kind == "binary":
            out.append(int(val))
            continue
        if kind == "array":
            items: list[str] = val
            is_pos = positive in items
            negatives = [item for item in items if item != positive]
            if not is_pos:
                if not items:
                    observed_empty = True
                    scalar = rows[i].get("label")
                    if isinstance(scalar, str) and scalar.strip() and scalar != positive:
                        observed_negative.add(scalar)
                for item in negatives:
                    if allowed_negative is not None and item not in allowed_negative:
                        raise ValueError(
                            f"{loc(i)}: unknown label {item!r}; selection used positive {positive!r} "
                            f"and negative {frozen.get('negative') if frozen else None!r}"
                        )
                    observed_negative.add(item)
            out.append(1 if is_pos else 0)
        else:
            is_pos = val == positive
            if not is_pos:
                if allowed_negative is not None and val not in allowed_negative:
                    raise ValueError(
                        f"{loc(i)}: unknown label {val!r}; selection used positive {positive!r} "
                        f"and negative {frozen.get('negative') if frozen else None!r}"
                    )
                observed_negative.add(val)
            out.append(1 if is_pos else 0)

    # Inferred scalar datasets with arrays must still describe only two classes.
    if effective is None and has_empty and len(observed_negative) > 1:
        # A negative row can carry both [] and its named scalar label; that is one negative class.
        raise ValueError(
            f"{dataset} dataset has multiple negative labels {sorted(observed_negative)}; "
            f"choose the binary positive class: {_HINT}"
        )

    require_both_classes(out, dataset)

    if pos_label is None and frozen_positive is not None and frozen is not None:
        return out, dict(frozen)
    if len(observed_negative) == 1:
        negative = next(iter(observed_negative))
    elif len(observed_negative) > 1:
        negative = sorted(observed_negative)
    elif observed_empty:
        negative = []
    else:
        negative = 0
    return out, {"positive": positive, "negative": negative}
