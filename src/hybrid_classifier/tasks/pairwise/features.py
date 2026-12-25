"""pair extraction and cosine/interaction feature builder over the shared EncoderCache."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey

PAIR_SEPARATOR = "||"


def extract_pair(item: Item) -> tuple[str, str]:
    """extract (left, right) text strings from an item's metadata or text.

    supported forms:
    - metadata keys 'left' and 'right'
    - metadata keys 'text_a' and 'text_b'
    - metadata key 'pair' with a two-element sequence
    - item.text containing '||' separating left and right
    """
    meta = item.metadata or {}
    if "left" in meta and "right" in meta:
        return str(meta["left"]), str(meta["right"])
    if "text_a" in meta and "text_b" in meta:
        return str(meta["text_a"]), str(meta["text_b"])
    pair_val = meta.get("pair")
    if isinstance(pair_val, (list, tuple)) and len(pair_val) == 2:
        return str(pair_val[0]), str(pair_val[1])
    if PAIR_SEPARATOR in item.text:
        left, right = item.text.split(PAIR_SEPARATOR, 1)
        return left.strip(), right.strip()
    raise ValueError(
        f"pairwise item {item.id!r} requires metadata ('left', 'right') or "
        f"'left {PAIR_SEPARATOR} right' text"
    )


def _unit_vector(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    inv = 1.0 / norm
    return [x * inv for x in vec]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """cosine similarity in [-1.0, 1.0], returning 0.0 for zero-norm inputs."""
    if not left or not right or len(left) != len(right):
        return 0.0
    norm_l = math.sqrt(sum(x * x for x in left))
    norm_r = math.sqrt(sum(x * x for x in right))
    if norm_l <= 1e-12 or norm_r <= 1e-12:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    return max(-1.0, min(1.0, dot / (norm_l * norm_r)))


def _bounded_signal(value: float) -> float:
    return value / (1.0 + abs(value))


def pair_interaction_vector(
    left_vec: Sequence[float],
    right_vec: Sequence[float],
    extra_signals: Sequence[float] = (),
) -> list[float]:
    """build a symmetric pair interaction vector from two dense embeddings.

    layout:
    - index 0: cosine similarity in [-1, 1]
    - index 1: inverse L2 distance 1 / (1 + ||u - v||_2) in (0, 1]
    - index 2: mean absolute difference over unit-normalized embeddings
    - index 3..3+d-1: elementwise |u_i - v_i|
    - index 3+d..3+2d-1: elementwise u_i * v_i
    - trailing: optional bounded structured signals from FeatureAdapter
    """
    u = _unit_vector(left_vec)
    v = _unit_vector(right_vec)
    cos = cosine_similarity(u, v)
    diffs = [abs(a - b) for a, b in zip(u, v)]
    prods = [a * b for a, b in zip(u, v)]
    l2 = math.sqrt(sum((a - b) * (a - b) for a, b in zip(u, v)))
    l2_sim = 1.0 / (1.0 + l2)
    l1_mean = (sum(diffs) / len(diffs)) if diffs else 0.0
    feats = [cos, l2_sim, l1_mean, *diffs, *prods]
    for sig in extra_signals:
        feats.append(_bounded_signal(float(sig)))
    return feats


def configured_signal_keys(feature_adapter: FeatureAdapter | None) -> tuple[str, ...]:
    """return deterministic sorted numeric signal keys declared by a feature adapter."""
    if feature_adapter is None:
        return ()
    keys = getattr(feature_adapter, "signal_keys", ())
    if keys:
        return tuple(sorted(str(k) for k in keys))
    fields = getattr(feature_adapter, "metadata_fields", ())
    if fields:
        return tuple(sorted(str(k) for k in fields))
    return ()


def encode_pairs(
    encoder_cache: EncoderCache,
    encoder_key: EncoderKey,
    items: Sequence[Item],
    *,
    feature_adapter: FeatureAdapter | None = None,
    signal_keys: Sequence[str] | None = None,
) -> tuple[list[list[float]], list[float]]:
    """encode (left, right) pairs via the shared warm EncoderCache and build interaction features.

    each side text is encoded independently so repeated texts hit the content-hash cache.
    returns (feature_vectors, cosine_similarities).
    """
    if not items:
        return [], []
    pairs = [extract_pair(item) for item in items]
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for left, right in pairs:
        for txt in (left, right):
            if txt not in text_to_idx:
                text_to_idx[txt] = len(unique_texts)
                unique_texts.append(txt)

    side_items = [
        Item(
            id=f"pair-side-{hashlib.sha256(txt.encode('utf-8')).hexdigest()[:12]}",
            text=txt,
        )
        for txt in unique_texts
    ]
    side_vecs = encoder_cache.encode_items(encoder_key, side_items)

    resolved_keys = (
        tuple(signal_keys)
        if signal_keys is not None
        else configured_signal_keys(feature_adapter)
    )
    raw_signals: list[dict[str, float]] = (
        feature_adapter.extract_signals(items)
        if (feature_adapter is not None and resolved_keys)
        else [{} for _ in items]
    )

    features: list[list[float]] = []
    cosines: list[float] = []
    for idx, (left, right) in enumerate(pairs):
        u = side_vecs[text_to_idx[left]]
        v = side_vecs[text_to_idx[right]]
        sig_map = raw_signals[idx]
        extra = [float(sig_map.get(k, 0.0)) for k in resolved_keys]
        vec = pair_interaction_vector(u, v, extra_signals=extra)
        features.append(vec)
        cosines.append(vec[0])
    return features, cosines
