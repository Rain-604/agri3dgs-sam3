#!/usr/bin/env python3
"""Run sparse Structure-from-Motion (SfM) on a folder of images using pycolmap.

Example:
    python run_pycolmap.py --images-dir /path/to/scene/input --output-dir /path/to/scene/sparse/0
"""

from __future__ import annotations

import argparse
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True, help="directory containing input RGB images")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory where sparse reconstruction is written")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if not args.images_dir.is_dir():
        raise SystemExit(f"Images directory not found: {args.images_dir}")

    import pycolmap

    args.output_dir.mkdir(parents=True, exist_ok=True)
    database_path = args.output_dir / "database.db"

    print("Extracting SIFT features...")
    pycolmap.extract_features(str(database_path), str(args.images_dir))

    print("Matching features (exhaustive)...")
    pycolmap.match_exhaustive(str(database_path))

    print("Running incremental sparse mapping...")
    maps = pycolmap.incremental_mapping(str(database_path), str(args.images_dir), str(args.output_dir))
    if not maps:
        raise SystemExit("pycolmap produced no valid sparse reconstruction.")

    maps[0].write(str(args.output_dir))
    print(f"COLMAP reconstruction complete! Results stored in: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
