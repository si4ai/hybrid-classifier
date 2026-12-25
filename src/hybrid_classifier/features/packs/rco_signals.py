"""reference code-graph signal pack implementing FeatureAdapter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from hybrid_classifier.models import Item

_TEST_ROLES = frozenset({"test", "tests", "spec", "fixture", "fixtures"})
_CONFIG_ROLES = frozenset({"config", "cfg", "manifest", "build", "ci", "lock"})
_DOC_ROLES = frozenset({"doc", "docs", "readme", "guide", "markdown"})
_SOURCE_ROLES = frozenset({"source", "src", "code", "lib", "module", "runtime"})

_TEST_EXTS = frozenset({".spec.ts", ".test.ts", ".spec.js", ".test.js"})
_CONFIG_EXTS = frozenset({".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".lock"})
_DOC_EXTS = frozenset({".md", ".rst", ".txt", ".adoc"})
_SOURCE_EXTS = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".kt", ".cs",
    ".rb", ".php", ".swift", ".c", ".cc", ".cpp", ".h", ".hpp", ".sql", ".sh",
})


def _nonneg_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0.0 else default
    if isinstance(value, (list, tuple, set, dict)):
        return float(len(value))
    return default


def _bool_flag(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return 1.0 if value > 0 else 0.0
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "yes"} else 0.0
    return 0.0


def _log1p_norm(value: float, scale: float) -> float:
    if value <= 0.0 or scale <= 0.0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(scale))


def _bucket(value: float, low: float, high: float) -> str:
    if value <= 0.0:
        return "none"
    if value < low:
        return "low"
    if value < high:
        return "mid"
    return "high"


def _extract_extension(meta: dict[str, Any]) -> str:
    raw_ext = meta.get("extension") or meta.get("ext") or ""
    if isinstance(raw_ext, str) and raw_ext.strip():
        ext = raw_ext.strip().lower()
        return ext if ext.startswith(".") else f".{ext}"
    path = meta.get("path") or meta.get("file_path") or ""
    if isinstance(path, str) and path.strip():
        lower = path.strip().lower()
        for suffix in _TEST_EXTS:
            if lower.endswith(suffix):
                return suffix
        dot = lower.rfind(".")
        slash = max(lower.rfind("/"), lower.rfind("\\"))
        if dot > slash and dot >= 0:
            return lower[dot:]
    return ""


def _infer_role_flags(meta: dict[str, Any], ext: str) -> tuple[float, float, float, float, str]:
    raw_role = str(meta.get("file_role") or meta.get("role") or "").strip().lower()
    path = str(meta.get("path") or meta.get("file_path") or "").strip().lower()

    is_test = 1.0 if (
        raw_role in _TEST_ROLES
        or ext in _TEST_EXTS
        or "/test" in path
        or "tests/" in path
        or path.startswith("test_")
        or "_test." in path
    ) else 0.0
    is_config = 1.0 if (raw_role in _CONFIG_ROLES or ext in _CONFIG_EXTS) else 0.0
    is_doc = 1.0 if (raw_role in _DOC_ROLES or ext in _DOC_EXTS) else 0.0
    is_source = 1.0 if (
        raw_role in _SOURCE_ROLES
        or (ext in _SOURCE_EXTS and is_test == 0.0)
    ) else 0.0

    if raw_role:
        role_label = raw_role
    elif is_test:
        role_label = "test"
    elif is_config:
        role_label = "config"
    elif is_doc:
        role_label = "doc"
    elif is_source:
        role_label = "source"
    else:
        role_label = "unknown"
    return is_test, is_config, is_doc, is_source, role_label


@dataclass(frozen=True)
class RcoGraphSignalAdapter:
    """extracts normalized code-graph signals from optional item metadata.

    this adapter has zero runtime dependency on external graph tools: callers
    pass ordinary dict keys in item.metadata and any omitted key defaults
    safely to zero.
    """

    adapter_id: str = "rco_graph"
    include_text: bool = True
    signal_prefix: str = "rco"

    def _compute_row(self, item: Item) -> tuple[dict[str, float], str, str]:
        meta = item.metadata
        symbol_count = _nonneg_float(meta.get("symbol_count", meta.get("symbols")))
        public_symbol_count = _nonneg_float(meta.get("public_symbol_count"))
        import_degree = _nonneg_float(meta.get("import_degree", meta.get("imports")))
        caller_degree = _nonneg_float(
            meta.get("caller_degree", meta.get("callers", meta.get("fan_in")))
        )
        callee_degree = _nonneg_float(
            meta.get("callee_degree", meta.get("callees", meta.get("fan_out")))
        )

        raw_proximity = meta.get("test_proximity")
        if raw_proximity is not None and not isinstance(raw_proximity, bool):
            test_proximity = min(1.0, max(0.0, _nonneg_float(raw_proximity)))
        elif "nearest_test_hops" in meta and meta["nearest_test_hops"] is not None:
            hops = _nonneg_float(meta.get("nearest_test_hops"))
            test_proximity = 1.0 / (1.0 + hops)
        else:
            test_proximity = 0.0

        has_direct_test = _bool_flag(meta.get("has_direct_test"))
        if has_direct_test == 0.0 and test_proximity >= 0.99:
            has_direct_test = 1.0
        test_count = _nonneg_float(meta.get("test_count"))

        ext = _extract_extension(meta)
        is_test, is_config, is_doc, is_source, role_label = _infer_role_flags(meta, ext)

        line_count = _nonneg_float(meta.get("line_count"))
        if line_count == 0.0 and item.text:
            line_count = float(len(item.text.splitlines()))
        token_count = _nonneg_float(meta.get("token_count"))
        if token_count == 0.0 and item.text:
            token_count = float(len(item.text.split()))
        raw_density = meta.get("token_density")
        if raw_density is not None and not isinstance(raw_density, bool):
            token_density = _nonneg_float(raw_density)
        elif line_count > 0.0:
            token_density = token_count / line_count
        else:
            token_density = 0.0

        signals: dict[str, float] = {
            "symbol_count": symbol_count,
            "symbol_count_norm": _log1p_norm(symbol_count, 100.0),
            "public_symbol_count": public_symbol_count,
            "import_degree": import_degree,
            "import_degree_norm": _log1p_norm(import_degree, 50.0),
            "caller_degree": caller_degree,
            "caller_degree_norm": _log1p_norm(caller_degree, 50.0),
            "callee_degree": callee_degree,
            "test_proximity": test_proximity,
            "has_direct_test": has_direct_test,
            "test_count": test_count,
            "is_test_file": is_test,
            "is_config_file": is_config,
            "is_doc_file": is_doc,
            "is_source_file": is_source,
            "line_count": line_count,
            "token_count": token_count,
            "token_density": token_density,
            "token_density_norm": min(1.0, token_density / 20.0),
        }
        return signals, role_label, ext

    def to_text(self, item: Item) -> str:
        signals, role_label, ext = self._compute_row(item)
        p = self.signal_prefix
        parts: list[str] = []
        if self.include_text and item.text:
            parts.append(item.text)
        parts.append(f"{p}.role={role_label}")
        if ext:
            parts.append(f"{p}.ext={ext}")
        parts.append(f"{p}.symbols={_bucket(signals['symbol_count'], 5.0, 25.0)}")
        parts.append(f"{p}.imports={_bucket(signals['import_degree'], 3.0, 12.0)}")
        parts.append(f"{p}.callers={_bucket(signals['caller_degree'], 3.0, 12.0)}")
        parts.append(f"{p}.test_prox={_bucket(signals['test_proximity'], 0.35, 0.75)}")
        parts.append(f"{p}.direct_test={int(signals['has_direct_test'])}")
        parts.append(f"{p}.density={_bucket(signals['token_density'], 4.0, 12.0)}")
        return "\n".join(parts)

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]:
        return [self._compute_row(item)[0] for item in items]

    def adapt_items(self, items: Sequence[Item]) -> list[Item]:
        return [
            Item(id=item.id, text=self.to_text(item), metadata=dict(item.metadata))
            for item in items
        ]
