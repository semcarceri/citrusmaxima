#!/usr/bin/env python3
"""Compatibility wrapper for the CitrusMaxima Pomelo social preview banner.

The canonical, reproducible brand-asset generator is
``tools/make_brand_assets.py``: it composites the exact pixel-art Pomelo
emblem from ``docs/assets/pomelo.png`` (NEAREST scaling, 1280x640) and renders
the dashboard preview from a captured cockpit ANSI frame. This script keeps
the historical entry point working and never renders the old vector design.

Usage:
  python3 scripts/make_social_preview.py            # generate all brand assets
  python3 scripts/make_social_preview.py --check    # verify outputs + emblem
  python3 scripts/make_social_preview.py OUT.png    # generate + copy preview to OUT.png
  python3 scripts/make_social_preview.py --help     # generator help

Requires Pillow + NumPy (same as tools/make_brand_assets.py).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "tools" / "make_brand_assets.py"
DEFAULT_PREVIEW = ROOT / "docs" / "assets" / "social_preview.png"


def main(argv: list[str]) -> int:
    if not GENERATOR.is_file():
        print(f"error: brand generator missing: {GENERATOR}", file=sys.stderr)
        return 1

    # Backwards-compatible optional positional output path.
    if len(argv) == 1 and not argv[0].startswith("-"):
        out_path = Path(argv[0]).resolve()
        rc = subprocess.call([sys.executable, str(GENERATOR), "--generate"])
        if rc != 0:
            return rc
        if out_path != DEFAULT_PREVIEW.resolve():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DEFAULT_PREVIEW, out_path)
        print(f"wrote {out_path} (1280x640)")
        return 0

    args = argv if argv else ["--generate"]
    return subprocess.call([sys.executable, str(GENERATOR), *args])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
