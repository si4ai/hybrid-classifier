"""reference PR, documentation, and security-log structural signal pack."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

from hybrid_classifier.models import Item

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@")
_CRITICAL_RE = re.compile(
    r"\b(critical|fatal|panic|segfault|cve-\d{4}-\d+|exploit|rce|unauthorized)\b",
    re.IGNORECASE,
)
_ERROR_RE = re.compile(
    r"\b(error|exception|failed|failure|traceback|denied|refused|timeout)\b",
    re.IGNORECASE,
)
_WARN_RE = re.compile(r"\b(warn|warning|deprecated|retry|fallback)\b", re.IGNORECASE)
_TRACEBACK_RE = re.compile(r"(traceback \(most recent call last\)|at line \d+)", re.IGNORECASE)


def _nonneg_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0.0 else default
    return default


def _bucket(value: float, low: float, high: float) -> str:
    if value <= 0.0:
        return "none"
    if value < low:
        return "low"
    if value < high:
        return "mid"
    return "high"


@dataclass(frozen=True)
class DocumentStructureSignalAdapter:
    """extracts generic structural signals from PRs, docs, and security logs."""

    adapter_id: str = "document_structure"
    include_text: bool = True
    signal_prefix: str = "doc"

    def _compute_row(self, item: Item) -> dict[str, float]:
        text = item.text or ""
        lines = text.splitlines()
        line_count = float(len(lines))
        char_count = float(len(text))

        heading_count = 0
        code_block_count = 0
        code_lines = 0
        in_fence = False
        diff_hunk_count = 0
        diff_added = 0
        diff_removed = 0

        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                if not in_fence:
                    in_fence = True
                    code_block_count += 1
                else:
                    in_fence = False
                continue
            if in_fence:
                code_lines += 1
                continue
            if _HEADING_RE.match(line):
                heading_count += 1
            if _HUNK_RE.match(line):
                diff_hunk_count += 1
            elif line.startswith("+") and not line.startswith("+++"):
                diff_added += 1
            elif line.startswith("-") and not line.startswith("---"):
                diff_removed += 1

        meta = item.metadata
        if "heading_count" in meta:
            heading_count = int(_nonneg_float(meta.get("heading_count")))
        if "diff_hunk_count" in meta:
            diff_hunk_count = int(_nonneg_float(meta.get("diff_hunk_count")))

        if "code_block_ratio" in meta and meta["code_block_ratio"] is not None:
            code_block_ratio = min(1.0, max(0.0, _nonneg_float(meta.get("code_block_ratio"))))
        elif line_count > 0.0:
            code_block_ratio = min(1.0, float(code_lines) / line_count)
        else:
            code_block_ratio = 0.0

        heading_ratio = (float(heading_count) / line_count) if line_count > 0.0 else 0.0

        has_critical = 1.0 if _CRITICAL_RE.search(text) else 0.0
        has_error = 1.0 if _ERROR_RE.search(text) else 0.0
        has_warning = 1.0 if _WARN_RE.search(text) else 0.0
        has_traceback = 1.0 if _TRACEBACK_RE.search(text) else 0.0

        severity_score = min(
            1.0,
            0.5 * has_critical + 0.3 * has_error + 0.15 * has_traceback + 0.1 * has_warning,
        )

        return {
            "line_count": line_count,
            "char_count": char_count,
            "heading_count": float(heading_count),
            "heading_ratio": heading_ratio,
            "code_block_count": float(code_block_count),
            "code_block_ratio": code_block_ratio,
            "diff_hunk_count": float(diff_hunk_count),
            "diff_added_lines": float(diff_added),
            "diff_removed_lines": float(diff_removed),
            "has_diff": 1.0 if (diff_hunk_count > 0 or (diff_added + diff_removed) > 0) else 0.0,
            "has_critical_token": has_critical,
            "has_error_token": has_error,
            "has_warning_token": has_warning,
            "has_traceback": has_traceback,
            "severity_score": severity_score,
        }

    def to_text(self, item: Item) -> str:
        signals = self._compute_row(item)
        p = self.signal_prefix
        parts: list[str] = []
        if self.include_text and item.text:
            parts.append(item.text)
        parts.append(f"{p}.headings={_bucket(signals['heading_count'], 2.0, 6.0)}")
        parts.append(f"{p}.code_ratio={_bucket(signals['code_block_ratio'], 0.2, 0.5)}")
        parts.append(f"{p}.diff_hunks={_bucket(signals['diff_hunk_count'], 1.0, 4.0)}")
        parts.append(f"{p}.severity={_bucket(signals['severity_score'], 0.25, 0.6)}")
        if signals["has_critical_token"] > 0.0:
            parts.append(f"{p}.critical=1")
        if signals["has_error_token"] > 0.0:
            parts.append(f"{p}.error=1")
        if signals["has_traceback"] > 0.0:
            parts.append(f"{p}.traceback=1")
        return "\n".join(parts)

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]:
        return [self._compute_row(item) for item in items]

    def adapt_items(self, items: Sequence[Item]) -> list[Item]:
        return [
            Item(id=item.id, text=self.to_text(item), metadata=dict(item.metadata))
            for item in items
        ]
