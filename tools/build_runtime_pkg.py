#!/usr/bin/env python3
"""sync the zero-training runtime subset into runtime_pkg/src/hc_runtime/_bundles.

Builds the standalone hc-runtime source tree without any dependency on the
hybrid-classifier training stack. Exported model bundles remain standalone
signed directories/archives and are never packaged as pip-installable wheels.
"""

from __future__ import annotations

from pathlib import Path
import shutil

RUNTIME_MODULES: tuple[str, ...] = (
    "__init__.py",
    "archive.py",
    "daemon.py",
    "manifest.py",
    "onnx_inspect.py",
    "service_wrappers.py",
    "signing.py",
    "transposition.py",
    "verify.py",
)


def sync_runtime_package(repo_root: Path) -> Path:
    src_dir = repo_root / "src" / "hybrid_classifier" / "bundles"
    dst_dir = repo_root / "runtime_pkg" / "src" / "hc_runtime" / "_bundles"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_MODULES:
        src_file = src_dir / name
        if not src_file.is_file():
            raise FileNotFoundError(f"missing runtime source module: {src_file}")
        text = src_file.read_text(encoding="utf-8")
        # Rewrite internal bundle imports so hc-runtime has zero dependency on hybrid_classifier.
        text = text.replace("from hybrid_classifier.bundles.", "from hc_runtime._bundles.")
        text = text.replace("from hybrid_classifier.bundles import ", "from hc_runtime._bundles import ")
        text = text.replace("import hybrid_classifier.bundles.", "import hc_runtime._bundles.")
        text = text.replace("from hybrid_classifier import __version__", "from hc_runtime import __version__")
        (dst_dir / name).write_text(text, encoding="utf-8")
    return dst_dir


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    out = sync_runtime_package(repo_root)
    print(f"synced {len(RUNTIME_MODULES)} runtime modules to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
