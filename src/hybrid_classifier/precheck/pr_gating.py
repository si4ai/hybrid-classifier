"""PR gating invariants matching the Boxwatch pr_gating precheck."""

from __future__ import annotations

import re
from typing import Any, Mapping

DOC_EXT = {".md", ".rst", ".txt", ".adoc", ".markdown"}
LOCK_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock",
    "cargo.lock", "go.sum", "gemfile.lock", "packages.lock.json", "composer.lock",
    "pdm.lock", "pipfile.lock", "bun.lockb", "bun.lock",
}
WORKFLOW_HINTS = (
    ".github/workflows/", ".github/actions/", ".gitlab-ci", "azure-pipelines",
    "jenkinsfile", ".circleci/", "buildkite", ".travis.yml",
)
SENSITIVE_RE = re.compile(
    r"(auth|oauth|crypto|ssl|tls|permission|rbac|secret|password|passwd|token|jwt|credential|security|cert|acl)",
    re.I,
)
TEST_RE = re.compile(
    r"(^|/)(tests?|specs?|__tests__|testing)(/|$)|(^|/)(test_|_test\.|\.test\.|\.spec\.)",
    re.I,
)
DOC_PATH_RE = re.compile(
    r"(^|/)(docs?|documentation|man|website/docs)(/|$)|(^|/)(readme|changelog|contributing|authors|news)(\.[^/]+)?$",
    re.I,
)


def _ext(path: str) -> str:
    base = path.rsplit("/", 1)[-1]
    if "." not in base or base.startswith("."):
        return ""
    return "." + base.rsplit(".", 1)[-1].lower()


def _is_doc(path: str) -> bool:
    p = path.lower()
    return _ext(p) in DOC_EXT or bool(DOC_PATH_RE.search(p))


def _is_test(path: str) -> bool:
    return bool(TEST_RE.search(path.lower()))


def _is_lock(path: str) -> bool:
    return path.rsplit("/", 1)[-1].lower() in LOCK_NAMES


def _is_workflow(path: str) -> bool:
    p = path.lower()
    return any(h in p for h in WORKFLOW_HINTS)


def parse_diff_paths(diff: str) -> list[str]:
    paths: list[str] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*) b/(.*)$", line)
            paths.append(m.group(2) if m else line[11:])
    return paths


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def flags_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    if "n_files" not in metadata:
        return None
    if not any(k in metadata for k in ("docs_only", "lock_only", "lockfile_only", "workflow_touch", "auth_touch")):
        return None
    lock = metadata["lockfile_only"] if "lockfile_only" in metadata else metadata.get("lock_only", 0)
    return {
        "n_files": int(float(metadata.get("n_files") or 0)),
        "docs_only": _truthy(metadata.get("docs_only", 0)),
        "tests_only": _truthy(metadata.get("tests_only", 0)),
        "lockfile_only": _truthy(lock),
        "workflow_touch": _truthy(metadata.get("workflow_touch", 0)),
        "auth_touch": _truthy(metadata.get("auth_touch", 0)),
    }


def flags_from_diff(diff: str) -> dict[str, Any]:
    paths = parse_diff_paths(diff or "")
    n_files = len(paths)
    n_doc = sum(1 for p in paths if _is_doc(p))
    n_test = sum(1 for p in paths if _is_test(p))
    n_lock = sum(1 for p in paths if _is_lock(p))
    n_workflow = sum(1 for p in paths if _is_workflow(p))
    n_sensitive = sum(1 for p in paths if SENSITIVE_RE.search(p))
    return {
        "n_files": n_files,
        "docs_only": n_files > 0 and n_doc == n_files,
        "tests_only": n_files > 0 and n_test == n_files,
        "lockfile_only": n_files > 0 and n_lock == n_files,
        "workflow_touch": n_workflow > 0,
        "auth_touch": n_sensitive > 0,
    }


def check_pr_invariants(text: str, metadata: Mapping[str, Any] | None = None) -> tuple[str, str | None, str]:
    flags = flags_from_metadata(metadata or {})
    if flags is None:
        flags = flags_from_diff(text or "")
    if flags["n_files"] == 0:
        return "pass_to_hc", None, "empty_or_unparsed_diff"
    if flags["docs_only"]:
        return "docs_only", None, "all changed paths are documentation"
    if flags["tests_only"]:
        return "pass_to_hc", None, "tests_only_not_exact"
    if flags["lockfile_only"]:
        return "lockfile_only", None, "lockfile-only dependency change"
    if flags["workflow_touch"] or flags["auth_touch"]:
        which = "workflow" if flags["workflow_touch"] else "auth_or_sensitive_path"
        return "workflow_or_auth_touch", None, which
    return "pass_to_hc", None, "residual"


PRESET_LABELS = {
    "docs_only": "routine_change",
    "lockfile_only": "needs_deep_review",
    "workflow_or_auth_touch": "needs_deep_review",
}
