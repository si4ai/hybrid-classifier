"""standalone hc-artifactd entrypoint for hc-runtime (zero dependency on hybrid-classifier)."""

from __future__ import annotations

from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from hc_runtime._bundles.daemon import main as _main
    except ImportError:
        from hybrid_classifier.bundles.daemon import main as _main
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
