"""static ONNX protobuf inspection before any onnx runtime load.

parses the model with a minimal stdlib protobuf wire reader, so the op, domain,
external-data, and finite-float checks work without the onnx package. when onnx is
installed, its parser is additionally used as a cross-check that the bytes decode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import struct
from typing import Any, Iterator

from hybrid_classifier.bundles.manifest import BundleError

# standard ONNX operators (default domain "" or "ai.onnx") used by transformer
# encoders, pooling, linear heads, softmax, and normalization.
DEFAULT_ALLOWED_ONNX_OPS = frozenset(
    {
        "abs".capitalize(), "Add", "And", "ArgMax", "ArgMin", "AveragePool", "BatchNormalization",
        "cast".capitalize(), "ceil".capitalize(), "Clip", "concat".capitalize(), "Constant", "ConstantOfShape", "cos".capitalize(),
        "CumSum", "Div", "dropout".capitalize(), "einsum".capitalize(), "elu".capitalize(), "equal".capitalize(), "erf".capitalize(), "exp".capitalize(), "expand".capitalize(),
        "flatten".capitalize(), "Floor", "gather".capitalize(), "GatherElements", "GatherND", "gelu".capitalize(), "gemm".capitalize(),
        "GlobalAveragePool", "greater".capitalize(), "GreaterOrEqual", "HardSigmoid", "HardSwish",
        "Identity", "InstanceNormalization", "IsNaN", "LayerNormalization", "LeakyRelu",
        "less".capitalize(), "LessOrEqual", "Log", "LogSoftmax", "MatMul", "Max", "MaxPool", "mean".capitalize(),
        "min".capitalize(), "Mod", "Mul", "neg".capitalize(), "Not", "Or", "pad".capitalize(), "pow".capitalize(), "range".capitalize(), "reciprocal".capitalize(),
        "ReduceL2", "ReduceMax", "ReduceMean", "ReduceMin", "ReduceSum", "relu".capitalize(),
        "reshape".capitalize(), "resize".capitalize(), "Round", "Shape", "sigmoid".capitalize(), "Sign", "sin".capitalize(), "Slice",
        "softmax".capitalize(), "Split", "sqrt".capitalize(), "squeeze".capitalize(), "Sub", "Sum", "tanh".capitalize(), "tile".capitalize(),
        "transpose".capitalize(), "trilu".capitalize(), "unsqueeze".capitalize(), "Where",
        # subgraph containers: nested graphs are inspected with the same policy
        "If", "Loop", "Scan",
    }
)
STANDARD_ONNX_DOMAINS = frozenset({"", "ai.onnx"})

# TensorProto.DataType values that hold floating point data
_FLOAT_TYPES = {
    1: ("<f", 4),    # FLOAT
    11: ("<d", 8),   # DOUBLE
    14: ("<f", 4),   # COMPLEX64
    15: ("<d", 8),   # COMPLEX128
}
_HALF_TYPES = {10, 16}  # FLOAT16, BFLOAT16
_EXTERNAL = 1


class OnnxInspectionError(BundleError):
    """model is malformed or violates the static ONNX policy."""


@dataclass(frozen=True)
class OnnxOpPolicy:
    allowed_ops: frozenset[str] = DEFAULT_ALLOWED_ONNX_OPS
    allowed_domains: frozenset[str] = STANDARD_ONNX_DOMAINS
    max_model_bytes: int = 2 * 1024 * 1024 * 1024
    reject_external_data: bool = False


@dataclass(frozen=True)
class OnnxNodeInfo:
    op_type: str
    domain: str


@dataclass
class OnnxInspectionResult:
    ok: bool
    parser: str
    ir_version: int | None = None
    opset_imports: tuple[tuple[str, int], ...] = ()
    nodes: tuple[OnnxNodeInfo, ...] = ()
    external_data: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    initializer_count: int = 0


class _WireError(OnnxInspectionError):
    pass


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise _WireError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise _WireError("varint too long")


def _iter_fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    """yield (field_number, wire_type, value) where value is int or bytes."""

    pos = 0
    end = len(buf)
    while pos < end:
        key, pos = _read_varint(buf, pos)
        number = key >> 3
        wire = key & 0x07
        if number == 0:
            raise _WireError("invalid field number 0")
        if wire == 0:
            value, pos = _read_varint(buf, pos)
            yield number, wire, value
        elif wire == 1:
            if pos + 8 > end:
                raise _WireError("truncated fixed64")
            yield number, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > end:
                raise _WireError("truncated length-delimited field")
            yield number, wire, buf[pos : pos + length]
            pos += length
        elif wire == 5:
            if pos + 4 > end:
                raise _WireError("truncated fixed32")
            yield number, wire, buf[pos : pos + 4]
            pos += 4
        elif wire in (3, 4):
            raise _WireError("deprecated group wire type")
        else:
            raise _WireError(f"unknown wire type {wire}")


def _text(value: Any) -> str:
    if not isinstance(value, (bytes, bytearray)):
        raise _WireError("expected length-delimited string field")
    try:
        return bytes(value).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _WireError("invalid UTF-8 string") from exc


def _packed_varints(value: Any) -> list[int]:
    out: list[int] = []
    pos = 0
    while pos < len(value):
        item, pos = _read_varint(value, pos)
        out.append(item)
    return out


def _half_is_finite(bits: int, exponent_bits: int, mantissa_bits: int) -> bool:
    exponent_mask = ((1 << exponent_bits) - 1) << mantissa_bits
    return (bits & exponent_mask) != exponent_mask


@dataclass
class _Scan:
    nodes: list[OnnxNodeInfo] = field(default_factory=list)
    external: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    initializers: int = 0
    opsets: list[tuple[str, int]] = field(default_factory=list)
    ir_version: int | None = None


def _check_floats(values: Iterator[float], where: str, scan: _Scan) -> None:
    for value in values:
        if not math.isfinite(value):
            scan.errors.append(f"non-finite float in {where}")
            return


def _scan_tensor(buf: bytes, where: str, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    data_type = 0
    float_data: list[float] = []
    double_data: list[float] = []
    raw: bytes | None = None
    external: dict[str, str] = {}
    data_location = 0
    for number, wire, value in _iter_fields(buf):
        if number == 2 and wire == 0:
            data_type = value if value < (1 << 63) else value - (1 << 64)
        elif number == 4:
            if wire == 5:
                float_data.append(struct.unpack("<f", value)[0])
            elif wire == 2:
                if len(value) % 4:
                    raise _WireError("misaligned packed float_data")
                float_data.extend(struct.unpack(f"<{len(value) // 4}f", value))
            elif wire == 1:
                float_data.append(struct.unpack("<d", value)[0])
        elif number == 10:
            if wire == 1:
                double_data.append(struct.unpack("<d", value)[0])
            elif wire == 2:
                if len(value) % 8:
                    raise _WireError("misaligned packed double_data")
                double_data.extend(struct.unpack(f"<{len(value) // 8}d", value))
        elif number == 9 and wire == 2:
            raw = bytes(value)
        elif number == 13 and wire == 2:
            key = ""
            val = ""
            for k_num, _, k_val in _iter_fields(value):
                if k_num == 1:
                    key = _text(k_val)
                elif k_num == 2:
                    val = _text(k_val)
            external[key] = val
        elif number == 14 and wire == 0:
            data_location = value
    _check_floats(iter(float_data), f"{where}.float_data", scan)
    _check_floats(iter(double_data), f"{where}.double_data", scan)
    if raw:
        if data_type in _FLOAT_TYPES:
            fmt, size = _FLOAT_TYPES[data_type]
            if len(raw) % size:
                raise _WireError(f"misaligned raw_data in {where}")
            count = len(raw) // size
            _check_floats((v[0] for v in struct.iter_unpack(fmt, raw)), f"{where}.raw_data", scan)
            del count
        elif data_type in _HALF_TYPES:
            if len(raw) % 2:
                raise _WireError(f"misaligned raw_data in {where}")
            exp_bits, mant_bits = (5, 10) if data_type == 10 else (8, 7)
            for (bits,) in struct.iter_unpack("<H", raw):
                if not _half_is_finite(bits, exp_bits, mant_bits):
                    scan.errors.append(f"non-finite float in {where}.raw_data")
                    break
    if data_location == _EXTERNAL or external:
        location = external.get("location")
        scan.external.append(location if location is not None else "<missing>")
        if policy.reject_external_data:
            scan.errors.append(f"external tensor data rejected in {where}")
        if location is None:
            scan.errors.append(f"external tensor data without location in {where}")
        else:
            problem = _external_location_problem(location, bundle_dir)
            if problem:
                scan.errors.append(f"{problem} in {where}: {location!r}")


def _external_location_problem(location: str, bundle_dir: Path) -> str | None:
    if not location or "\x00" in location:
        return "empty or NUL external data path"
    unified = location.replace("\\", "/")
    if unified.startswith("/") or PureWindowsPath(location).drive or PureWindowsPath(location).is_absolute():
        return "absolute external data path rejected"
    if any(part == ".." for part in PurePosixPath(unified).parts):
        return "external data path escape rejected"
    root = os.path.abspath(bundle_dir)
    target = os.path.abspath(os.path.join(root, *PurePosixPath(unified).parts))
    if os.path.commonpath([root, target]) != root:
        return "external data path escape rejected"
    probe = Path(root)
    for part in PurePosixPath(unified).parts:
        probe = probe / part
        if probe.is_symlink():
            return "external data path through symlink rejected"
    return None


def _scan_sparse(buf: bytes, where: str, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    for number, wire, value in _iter_fields(buf):
        if number in (1, 2) and wire == 2:
            _scan_tensor(value, f"{where}.{'values' if number == 1 else 'indices'}", scan, policy, bundle_dir)


def _scan_attribute(buf: bytes, where: str, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    for number, wire, value in _iter_fields(buf):
        if number == 2 and wire == 5:
            _check_floats(iter([struct.unpack("<f", value)[0]]), f"{where}.f", scan)
        elif number == 5 and wire == 2:
            _scan_tensor(value, f"{where}.t", scan, policy, bundle_dir)
        elif number == 6 and wire == 2:
            _scan_graph(value, f"{where}.g", scan, policy, bundle_dir)
        elif number == 7:
            if wire == 5:
                _check_floats(iter([struct.unpack("<f", value)[0]]), f"{where}.floats", scan)
            elif wire == 2:
                if len(value) % 4:
                    raise _WireError("misaligned packed floats attribute")
                _check_floats(
                    (v[0] for v in struct.iter_unpack("<f", value)), f"{where}.floats", scan
                )
        elif number == 10 and wire == 2:
            _scan_tensor(value, f"{where}.tensors", scan, policy, bundle_dir)
        elif number == 11 and wire == 2:
            _scan_graph(value, f"{where}.graphs", scan, policy, bundle_dir)
        elif number == 22 and wire == 2:
            _scan_sparse(value, f"{where}.sparse_tensor", scan, policy, bundle_dir)
        elif number == 23 and wire == 2:
            _scan_sparse(value, f"{where}.sparse_tensors", scan, policy, bundle_dir)


def _scan_node(buf: bytes, where: str, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    op_type = ""
    domain = ""
    attributes: list[bytes] = []
    for number, wire, value in _iter_fields(buf):
        if number == 4 and wire == 2:
            op_type = _text(value)
        elif number == 7 and wire == 2:
            domain = _text(value)
        elif number == 5 and wire == 2:
            attributes.append(bytes(value))
    scan.nodes.append(OnnxNodeInfo(op_type=op_type, domain=domain))
    label = f"{where} node {op_type or '<missing>'}"
    if not op_type:
        scan.errors.append(f"{label}: missing op_type")
    if domain not in policy.allowed_domains:
        scan.errors.append(f"{label}: custom domain {domain!r} rejected")
    elif op_type not in policy.allowed_ops:
        scan.errors.append(f"{label}: op {op_type!r} is not in the static allowlist")
    for index, attr in enumerate(attributes):
        _scan_attribute(attr, f"{label} attribute[{index}]", scan, policy, bundle_dir)


def _scan_graph(buf: bytes, where: str, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    for number, wire, value in _iter_fields(buf):
        if number == 1 and wire == 2:
            _scan_node(value, where, scan, policy, bundle_dir)
        elif number == 5 and wire == 2:
            scan.initializers += 1
            _scan_tensor(value, f"{where} initializer[{scan.initializers}]", scan, policy, bundle_dir)
        elif number == 15 and wire == 2:
            _scan_sparse(value, f"{where} sparse_initializer", scan, policy, bundle_dir)


def _scan_opset(buf: bytes, scan: _Scan, policy: OnnxOpPolicy, where: str) -> None:
    domain = ""
    version = 0
    for number, wire, value in _iter_fields(buf):
        if number == 1 and wire == 2:
            domain = _text(value)
        elif number == 2 and wire == 0:
            version = value
    scan.opsets.append((domain, version))
    if domain not in policy.allowed_domains:
        scan.errors.append(f"{where}: custom opset domain {domain!r} rejected")


def _scan_function(buf: bytes, scan: _Scan, policy: OnnxOpPolicy, bundle_dir: Path) -> None:
    name = ""
    domain = ""
    nodes: list[bytes] = []
    attrs: list[bytes] = []
    for number, wire, value in _iter_fields(buf):
        if number == 1 and wire == 2:
            name = _text(value)
        elif number == 10 and wire == 2:
            domain = _text(value)
        elif number == 7 and wire == 2:
            nodes.append(bytes(value))
        elif number == 9 and wire == 2:
            _scan_opset(value, scan, policy, f"function {name!r} opset_import")
        elif number == 11 and wire == 2:
            attrs.append(bytes(value))
    if domain not in policy.allowed_domains:
        scan.errors.append(f"function {name!r}: custom domain {domain!r} rejected")
    for node in nodes:
        _scan_node(node, f"function {name!r}", scan, policy, bundle_dir)
    for index, attr in enumerate(attrs):
        _scan_attribute(attr, f"function {name!r} attribute[{index}]", scan, policy, bundle_dir)


def parse_onnx_model_stdlib(data: bytes, policy: OnnxOpPolicy, bundle_dir: Path) -> _Scan:
    """parse ModelProto bytes with the stdlib wire reader."""

    scan = _Scan()
    graph: bytes | None = None
    functions: list[bytes] = []
    training: list[bytes] = []
    for number, wire, value in _iter_fields(data):
        if number == 1 and wire == 0:
            scan.ir_version = value
        elif number == 7 and wire == 2:
            graph = bytes(value)
        elif number == 8 and wire == 2:
            _scan_opset(value, scan, policy, "opset_import")
        elif number == 25 and wire == 2:
            functions.append(bytes(value))
        elif number == 20 and wire == 2:
            training.append(bytes(value))
    if graph is None:
        raise _WireError("model has no graph")
    _scan_graph(graph, "graph", scan, policy, bundle_dir)
    for fn in functions:
        _scan_function(fn, scan, policy, bundle_dir)
    for index, info in enumerate(training):
        for number, wire, value in _iter_fields(info):
            if number in (1, 2) and wire == 2:
                _scan_graph(value, f"training_info[{index}]", scan, policy, bundle_dir)
    return scan


def _onnx_available() -> bool:
    try:
        import onnx  # noqa: F401
    except Exception:
        return False
    return True


def inspect_onnx_model(
    path: str | Path,
    policy: OnnxOpPolicy | None = None,
    *,
    bundle_dir: str | Path | None = None,
) -> OnnxInspectionResult:
    """statically inspect an ONNX model file without loading it into a runtime.

    never raises for a policy violation or malformed model; returns ok=False with errors.
    """

    policy = policy or OnnxOpPolicy()
    model_path = Path(path)
    root = Path(bundle_dir) if bundle_dir is not None else model_path.parent
    parser = "stdlib"
    try:
        if model_path.is_symlink():
            raise OnnxInspectionError("model file is a symlink")
        size = model_path.stat().st_size
        if size > policy.max_model_bytes:
            raise OnnxInspectionError(f"model exceeds max_model_bytes={policy.max_model_bytes}")
        data = model_path.read_bytes()
        scan = parse_onnx_model_stdlib(data, policy, root)
        if _onnx_available():
            import onnx

            try:
                onnx.load_model_from_string(data)
            except Exception as exc:
                raise OnnxInspectionError(f"onnx parser rejected model: {exc}") from exc
            parser = "stdlib+onnx"
    except (OnnxInspectionError, OSError) as exc:
        return OnnxInspectionResult(ok=False, parser=parser, errors=(str(exc),))
    except RecursionError:
        return OnnxInspectionResult(ok=False, parser=parser, errors=("model nesting too deep",))
    return OnnxInspectionResult(
        ok=not scan.errors,
        parser=parser,
        ir_version=scan.ir_version,
        opset_imports=tuple(scan.opsets),
        nodes=tuple(scan.nodes),
        external_data=tuple(scan.external),
        errors=tuple(scan.errors),
        initializer_count=scan.initializers,
    )
