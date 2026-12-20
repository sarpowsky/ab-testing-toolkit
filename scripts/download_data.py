#!/usr/bin/env python
"""Download and verify the Cookie Cats dataset (raw CSV stays gitignored)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cases.cookie_cats.data import download_cookie_cats  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "cookie_cats.yaml"))
    parser.add_argument("--dest", default=None, help="override destination CSV path")
    parser.add_argument("--manifest", default=None, help="override manifest path")
    parser.add_argument("--force", action="store_true", help="re-download even if cached copy exists")
    args = parser.parse_args(argv)
    manifest = download_cookie_cats(
        config_path=args.config,
        dest=args.dest,
        manifest_path=args.manifest,
        force=args.force,
    )
    print(f"dataset: {manifest['name']}  rows: {manifest['rows']}  groups: {manifest['group_counts']}")
    print(f"sha256: {manifest['sha256']}  matches expected: {manifest['checksum_matches']}")
    print(f"source: {manifest['source_url']}")
    print(f"manifest: {args.manifest or ROOT / 'data' / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
