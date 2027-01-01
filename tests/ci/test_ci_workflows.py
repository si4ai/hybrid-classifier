"""checks for shared workflow pins, selection mappings, and the ci gate."""
from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:  # python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
PIN = "5e6ca1e758c6caf598e508f8ccf95707f35ee77c"


def _text(name):
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _config():
    return tomllib.loads((ROOT / "ci" / "test-select.toml").read_text(encoding="utf-8"))


def test_shared_workflows_use_one_pin():
    found = []
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        found += re.findall(r"si4ai/\.github/[^@\s]+@([^\s]+)", text)
        found += re.findall(r"repository: si4ai/\.github\s+ref: ([^\s]+)", text)
    assert found
    assert set(found) == {PIN}


def test_selection_covers_subsystems_and_existing_tests():
    cfg = _config()
    rules = {p for rule in cfg["rule"] for p in rule["paths"]}
    for path in (ROOT / "src" / "hybrid_classifier").iterdir():
        if path.is_dir() and (path / "__init__.py").exists():
            glob = f"src/hybrid_classifier/{path.name}/**"
            assert glob in rules, glob
            assert glob in cfg["path_map"], glob
    for pattern, targets in cfg["path_map"].items():
        assert targets, pattern
        for target in targets:
            assert (ROOT / target.split("::", 1)[0]).exists(), (pattern, target)


def _jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    return set(re.findall(r"(?m)^  ([a-z_][a-z0-9_]*):\s*$", body))


def test_gate_covers_planned_jobs_and_excludes_macos():
    cfg = _config()
    text = _text("ci.yml")
    gate_body = text.split("\n  ci_gate:\n", 1)[1].split("    if:", 1)[0]
    jobs = _jobs(text)
    gated = set(re.findall(r"(?m)^      - ([a-z_][a-z0-9_]*)$", gate_body))
    assert gated == jobs - {"ci_gate"}
    planned = {j for rule in cfg["rule"] for j in rule["jobs"]}
    gate = tomllib.loads((ROOT / "ci" / "gate.toml").read_text(encoding="utf-8"))

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in ("base", "head_prefix"):
                    collect(item)
        elif isinstance(value, list):
            planned.update(value)

    collect(gate)
    core_jobs = {
        "reuse", "hygiene", "hidden_code", "pytest", "pytest_py311", "pytest_py313",
        "pytest_windows", "pack", "codeql_python", "codeql_actions", "actionlint", "validator",
    }
    assert jobs == {"core", "protocol_conformance", "ci_gate"}
    assert f"uses: si4ai/.github/.github/workflows/ci-core.yml@{PIN}" in text
    assert planned <= core_jobs | (jobs - {"core", "ci_gate"})
    assert not any("macos" in job for job in jobs)
    assert "pytest_windows" in gate["into_release"]
    assert "pytest_windows" in gate["into_main"]
    assert not (ROOT / ".github" / "workflows" / "macos-check.yml").exists()
    daily = _text("pytest-os.yml")
    assert "schedule:" in daily
    assert "daily_os_check: true" in daily
    for name in ("run_macos", "run_linux_arm64"):
        line = next(line for line in daily.splitlines() if line.strip().startswith(name + ":"))
        assert "github.event_name == 'schedule'" in line

    pr_text = _text("pr_text.yml")
    assert f"uses: si4ai/.github/.github/workflows/pr_text.yml@{PIN}" in pr_text
    assert "edited" in pr_text
    assert "merge_group:" in pr_text
    assert "edited" not in text.split("\njobs:\n", 1)[0]


def test_codeql_languages_are_separate():
    for name in ("codeql.yml",):
        text = _text(name)
        assert "codeql_python" in _jobs(text)
        assert "codeql_actions" in _jobs(text)
        assert """languages: '["python"]'""" in text
        assert """languages: '["actions"]'""" in text


def test_release_grants_ci_reuse_permissions():
    release = _text("release.yml").split("    uses: ./.github/workflows/ci.yml", 1)[0]
    assert "actions: read" in release
    assert "checks: read" in release
    assert "statuses: read" in release
    assert "\n  workflow_call:\n" in _text("ci.yml")
