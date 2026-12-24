#!/usr/bin/env python3
"""Run the 3D Gaussian Splatting conversion and training pipeline for a single scene.

This script is a lightweight wrapper around ``gaussian-splatting/convert.py`` and
``gaussian-splatting/train.py``. It uses the active Python interpreter by default,
so it works from any activated Conda or virtual environment without hardcoded paths.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_DIR = SCRIPT_DIR / "gaussian-splatting"
DATA_DIR = SCRIPT_DIR.parent / "datasets" / "dogtooth_3dgs_datasets"
DEFAULT_SCENE = DATA_DIR / "scene"
DEFAULT_MODEL = DEFAULT_PROJECT_DIR / "output" / "scene"
DEFAULT_ITERATIONS = 30_000


def run_command(command: list[str], project_dir: Path) -> None:
    """Run a pipeline command and abort immediately on failure."""
    print("$", " ".join(shlex.quote(arg) for arg in command), flush=True)
    subprocess.run(command, cwd=str(project_dir), check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=DEFAULT_SCENE,
        help="COLMAP/NeRF scene directory (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="training output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="number of training iterations (default: %(default)s)",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter for convert.py and train.py (default: current interpreter)",
    )
    parser.add_argument(
        "--convert",
        action="store_true",
        help="run convert.py before training; omit for an already prepared COLMAP scene",
    )
    parser.add_argument(
        "--resize",
        action="store_true",
        help="also create resized image sets when --convert is enabled",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="hold out every 8th image as a test split (train.py --eval)",
    )
    parser.add_argument(
        "--keep-viewer",
        action="store_true",
        help="keep the SIBR network viewer enabled during training",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.iterations < 1:
        raise SystemExit("--iterations must be at least 1")
    if args.resize and not args.convert:
        raise SystemExit("--resize requires --convert")

    project_dir = DEFAULT_PROJECT_DIR.resolve()
    scene = args.scene.expanduser().resolve()
    model = args.model.expanduser().resolve()
    # Keep symlinked venv/conda python path un-resolved so its environment packages stay active.
    python = args.python.expanduser().absolute()

    if not project_dir.is_dir():
        raise SystemExit(f"3DGS project directory not found: {project_dir}")
    if not python.is_file():
        raise SystemExit(f"Python interpreter not found: {python}")
    if not scene.is_dir():
        raise SystemExit(f"Scene directory not found: {scene}")

    if args.convert:
        convert_command = [str(python), "convert.py", "--source_path", str(scene)]
        if args.resize:
            convert_command.append("--resize")
        run_command(convert_command, project_dir)

    train_command = [
        str(python),
        "train.py",
        "--source_path",
        str(scene),
        "--model_path",
        str(model),
        "--iterations",
        str(args.iterations),
        "--save_iterations",
        str(args.iterations),
        "--test_iterations",
        str(args.iterations),
    ]
    if args.eval:
        train_command.append("--eval")
    if not args.keep_viewer:
        train_command.append("--disable_viewer")
    run_command(train_command, project_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
