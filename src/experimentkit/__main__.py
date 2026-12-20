"""Command-line entry point: ``python -m experimentkit``."""

from __future__ import annotations

import json
import sys

import experimentkit


def main() -> int:
    """Print package version and public modules."""
    info = {"name": "experimentkit", "version": experimentkit.__version__, "modules": list(experimentkit.__all__)}
    if "--json" in sys.argv[1:]:
        print(json.dumps(info, indent=2))
    else:
        print(f"experimentkit {experimentkit.__version__} — modules: {', '.join(experimentkit.__all__)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
