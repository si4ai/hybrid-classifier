"""zero-dependency ONNX IR v7 / opset 13 protobuf emitter and runtime x format matrix.

Implements the three practical runtime x format combinations for standalone hc bundles:
1. zero_dep_cpu: head_linear.json + blas_linear (target=cpu, format=linear)
2. portable_cpu: model.onnx + onnxruntime-cpu (target=cpu, format=onnx)
3. gpu_batch: model.onnx + onnxruntime-gpu (target=gpu|both, format=onnx)

Any unsupported target x format combination is rejected fail-closed at export time.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Mapping, Sequence

from hybrid_classifier.bundles.manifest import BundleError, assert_finite_floats

EXPORT_FORMATS = ("auto", "linear", "onnx")

# Canonical 3 practical runtime x format combos (card #1706).
SUPPORTED_RUNTIME_FORMAT_COMBOS: tuple[dict[str, str], ...] = (
    {
        "combo": "zero_dep_cpu",
        "target": "cpu",
        "format": "linear",
        "model_file": "head_linear.json",
        "runtime": "blas_linear",
    },
    {
        "combo": "portable_cpu",
        "target": "cpu",
        "format": "onnx",
        "model_file": "model.onnx",
        "runtime": "onnxruntime-cpu",
    },
    {
        "combo": "gpu_batch",
        "target": "gpu",
        "format": "onnx",
        "model_file": "model.onnx",
        "runtime": "onnxruntime-gpu",
    },
)


def resolve_export_format(
    *,
    target: str,
    export_format: str = "auto",
    has_explicit_onnx: bool = False,
) -> str:
    """validate target x export_format against the 3 practical combos (fail closed)."""

    if export_format not in EXPORT_FORMATS:
        raise BundleError(
            f"unsupported export format {export_format!r}; must be one of {EXPORT_FORMATS}"
        )
    if target not in ("cpu", "gpu", "both"):
        raise BundleError(f"unsupported export target {target!r}; must be 'cpu', 'gpu', or 'both'")
    if has_explicit_onnx and export_format == "linear":
        raise BundleError(
            "unsupported runtime x format combo: --format linear cannot be combined with --onnx-model"
        )
    if export_format == "linear" and target in ("gpu", "both"):
        raise BundleError(
            f"unsupported runtime x format combo: target={target!r} requires format='onnx' "
            "(linear/blas_linear is CPU-only)"
        )
    if export_format == "auto":
        if has_explicit_onnx or target in ("gpu", "both"):
            return "onnx"
        return "linear"
    return export_format


# ---------------------------------------------------------------- minimal protobuf encoder


def _varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_no: int, value: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(value)


def _field_bytes(field_no: int, data: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(data)) + data


def _field_str(field_no: int, text: str) -> bytes:
    return _field_bytes(field_no, text.encode("utf-8"))


def _tensor_proto_float(name: str, dims: Sequence[int], values: Sequence[float]) -> bytes:
    for v in values:
        if not math.isfinite(float(v)):
            raise BundleError(f"non-finite float in ONNX initializer {name!r}: {v!r}")
    parts = [
        *(_field_varint(1, int(d)) for d in dims),
        _field_varint(2, 1),  # TensorProto.FLOAT
        _field_str(8, name),
        _field_bytes(9, struct.pack(f"<{len(values)}f", *(float(v) for v in values))),
    ]
    return b"".join(parts)


def _tensor_proto_int64(name: str, dims: Sequence[int], values: Sequence[int]) -> bytes:
    parts = [
        *(_field_varint(1, int(d)) for d in dims),
        _field_varint(2, 7),  # TensorProto.INT64
        _field_str(8, name),
        _field_bytes(9, struct.pack(f"<{len(values)}q", *(int(v) for v in values))),
    ]
    return b"".join(parts)


def _value_info_float(name: str, dims: Sequence[int | str]) -> bytes:
    dim_msgs = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_field_bytes(1, _field_varint(1, d)))
        else:
            dim_msgs.append(_field_bytes(1, _field_str(2, str(d))))
    shape_proto = b"".join(dim_msgs)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape_proto)  # elem_type=FLOAT
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _attr_int(name: str, value: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, value) + _field_varint(20, 2)


def _node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    name: str,
    attributes: Sequence[bytes] = (),
) -> bytes:
    parts = [
        *(_field_str(1, inp) for inp in inputs),
        *(_field_str(2, out) for out in outputs),
        _field_str(3, name),
        _field_str(4, op_type),
        *(_field_bytes(5, attr) for attr in attributes),
    ]
    return b"".join(parts)


def _model_proto(
    *,
    graph_name: str,
    nodes: Sequence[bytes],
    initializers: Sequence[bytes],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    opset_version: int = 13,
) -> bytes:
    graph_parts = [
        *(_field_bytes(1, n) for n in nodes),
        _field_str(2, graph_name),
        *(_field_bytes(5, init) for init in initializers),
        *(_field_bytes(11, vi) for vi in inputs),
        *(_field_bytes(12, vo) for vo in outputs),
    ]
    graph_proto = b"".join(graph_parts)
    opset_import = _field_str(1, "") + _field_varint(2, opset_version)
    return b"".join(
        [
            _field_varint(1, 7),  # ir_version = 7
            _field_str(2, "hybrid-classifier"),
            _field_bytes(7, graph_proto),
            _field_bytes(8, opset_import),
        ]
    )


def build_head_onnx_bytes(head: Mapping[str, Any]) -> bytes:
    """compile a linear_logistic, prototype, or multiclass_softmax head.json into an opset-13 model.onnx.

    Input tensor:  "features" FLOAT [batch, dims]
    Output tensor: "logits"   FLOAT [batch, num_labels]
    """

    assert_finite_floats(head, path="head")
    kind = head.get("type")
    labels = list(head.get("labels") or ())
    dims = int(head.get("dims", 0))
    if not labels or dims <= 0:
        raise BundleError("head.json must define non-empty labels and positive dims for ONNX export")
    num_labels = len(labels)
    inp_vi = _value_info_float("features", ["batch", dims])
    out_vi = _value_info_float("logits", ["batch", num_labels])

    if kind == "linear_logistic":
        weights = head.get("weights") or {}
        biases = head.get("biases") or {}
        # W_T shape: [dims, num_labels] in row-major order
        w_flat: list[float] = []
        for i in range(dims):
            for label in labels:
                w_vec = weights[label]
                if len(w_vec) != dims:
                    raise BundleError(f"weight vector for {label!r} has len {len(w_vec)} != dims {dims}")
                w_flat.append(float(w_vec[i]))
        b_flat = [float(biases[label]) for label in labels]
        initializers = [
            _tensor_proto_float("W", [dims, num_labels], w_flat),
            _tensor_proto_float("B", [num_labels], b_flat),
        ]
        nodes = [
            _node_proto("MatMul", ["features", "W"], ["mm_out"], name="linear_matmul"),
            _node_proto("Add", ["mm_out", "B"], ["logits"], name="linear_bias"),
        ]
        return _model_proto(
            graph_name="hc_linear_logistic",
            nodes=nodes,
            initializers=initializers,
            inputs=[inp_vi],
            outputs=[out_vi],
        )

    if kind == "prototype":
        positive = head.get("positive") or {}
        negative = head.get("negative") or {}
        scale = float(head.get("scale", 1.0))
        # sim_pos - sim_neg = dot(xn, pos - neg)
        diff_flat: list[float] = []
        for i in range(dims):
            for label in labels:
                p_vec = positive[label]
                n_vec = negative[label]
                if len(p_vec) != dims or len(n_vec) != dims:
                    raise BundleError(f"prototype vectors for {label!r} do not match dims {dims}")
                diff_flat.append(float(p_vec[i]) - float(n_vec[i]))
        initializers = [
            _tensor_proto_int64("axes_1", [1], [1]),
            _tensor_proto_float("zero_f", [], [0.0]),
            _tensor_proto_float("one_f", [], [1.0]),
            _tensor_proto_float("diff_T", [dims, num_labels], diff_flat),
            _tensor_proto_float("scale_f", [], [scale]),
            _tensor_proto_float("clip_min", [], [-60.0]),
            _tensor_proto_float("clip_max", [], [60.0]),
        ]
        nodes = [
            _node_proto("mul".capitalize(), ["features", "features"], ["sq"], name="proto_sq"),
            _node_proto("ReduceSum", ["sq", "axes_1"], ["sq_sum"], name="proto_sum", attributes=[_attr_int("keepdims", 1)]),
            _node_proto("sqrt".capitalize(), ["sq_sum"], ["norm"], name="proto_sqrt"),
            _node_proto("equal".capitalize(), ["norm", "zero_f"], ["is_zero"], name="proto_is_zero"),
            _node_proto("where".capitalize(), ["is_zero", "one_f", "norm"], ["safe_norm"], name="proto_safe_norm"),
            _node_proto("div".capitalize(), ["features", "safe_norm"], ["xn"], name="proto_norm"),
            _node_proto("MatMul", ["xn", "diff_T"], ["raw_sim"], name="proto_dot"),
            _node_proto("mul".capitalize(), ["raw_sim", "scale_f"], ["scaled"], name="proto_scale"),
            _node_proto("clip".capitalize(), ["scaled", "clip_min", "clip_max"], ["logits"], name="proto_clip"),
        ]
        return _model_proto(
            graph_name="hc_prototype",
            nodes=nodes,
            initializers=initializers,
            inputs=[inp_vi],
            outputs=[out_vi],
        )

    if kind == "multiclass_softmax":
        weights = head.get("weights")
        biases = head.get("biases")
        if not isinstance(weights, Sequence) or len(weights) != num_labels:
            raise BundleError(
                f"multiclass_softmax weights must have {num_labels} rows, got {len(weights) if isinstance(weights, Sequence) else type(weights).__name__}"
            )
        if not isinstance(biases, Sequence) or len(biases) != num_labels:
            raise BundleError(
                f"multiclass_softmax biases must have {num_labels} entries, got {len(biases) if isinstance(biases, Sequence) else type(biases).__name__}"
            )
        for k, w_vec in enumerate(weights):
            if not isinstance(w_vec, Sequence) or len(w_vec) != dims:
                raise BundleError(
                    f"weight vector for {labels[k]!r} has len {len(w_vec) if isinstance(w_vec, Sequence) else type(w_vec).__name__} != dims {dims}"
                )
        w_flat: list[float] = []
        for i in range(dims):
            for k in range(num_labels):
                w_flat.append(float(weights[k][i]))
        b_flat = [float(biases[k]) for k in range(num_labels)]
        initializers = [
            _tensor_proto_float("W", [dims, num_labels], w_flat),
            _tensor_proto_float("B", [num_labels], b_flat),
        ]
        nodes = [
            _node_proto("MatMul", ["features", "W"], ["mm_out"], name="multiclass_matmul"),
            _node_proto("Add", ["mm_out", "B"], ["logits"], name="multiclass_bias"),
        ]
        return _model_proto(
            graph_name="hc_multiclass_softmax",
            nodes=nodes,
            initializers=initializers,
            inputs=[inp_vi],
            outputs=[out_vi],
        )

    raise BundleError(
        f"unsupported head type {kind!r} for automatic ONNX export; "
        "supported heads: 'linear_logistic', 'prototype', 'multiclass_softmax'"
    )


__all__ = [
    "EXPORT_FORMATS",
    "SUPPORTED_RUNTIME_FORMAT_COMBOS",
    "build_head_onnx_bytes",
    "resolve_export_format",
]
