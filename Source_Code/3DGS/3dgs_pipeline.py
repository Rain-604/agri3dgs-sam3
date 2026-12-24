#!/usr/bin/env python3
"""Batch pipeline: Dogtooth strawberry datasets -> trained 3D Gaussian Splatting models.

Results mirror the input dataset's folder structure:

  <dataset>/                               <results-dir>/
    hemispherical_lightfields/      ->       hemispherical_lightfields/
      Sector_Nearside_<ts>_<id>/               Sector_Nearside_<ts>_<id>/
        local_images/ ...                        input/ images/ sparse/ ...   (COLMAP scene)
        Sector_Nearside_....json                 Sector_Nearside_....json
                                                 model/point_cloud/iteration_N/point_cloud.ply
    survey_scans/                   ->       survey_scans/
      Sector_Nearside_<ts>/ ...                Sector_Nearside_<ts>/ ...      (same layout)

For every discovered scene, in order:

  1. copy     Select left/right stereo PNGs and copy into <scene>/input/
  2. convert  Run gaussian-splatting/convert.py (COLMAP SfM + undistortion)
  3. train    Run gaussian-splatting/train.py -> <scene>/model/

Every step is skipped when its output already exists, so an interrupted run can
be resumed safely (use --force to redo steps). One scene failing does not abort
the remaining scenes; a summary is printed at the end.

Standard library only (Python 3.8+). Choose the interpreter used for convert.py
and train.py with --python (or the AGRI3DGS_PYTHON environment variable).

Examples:
    python3 3dgs_pipeline.py --dataset ./datasets --results-dir ./results --dry-run
    python3 3dgs_pipeline.py --only 20251208T074031Z_3 --eval
    python3 3dgs_pipeline.py --kind lightfields --iterations 30000
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configurable defaults (override via environment variables or CLI flags)
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR / "gaussian-splatting"

DATASET_DIR = Path(
    os.environ.get("AGRI3DGS_DATASET_DIR", str(SCRIPT_DIR.parent / "datasets" / "dogtooth_3dgs_datasets"))
)
RESULTS_DIR = Path(
    os.environ.get("AGRI3DGS_RESULTS_DIR", str(SCRIPT_DIR.parent / "results" / "dogtooth_3dgs_results"))
)
GSPLAT_PYTHON = Path(os.environ.get("AGRI3DGS_PYTHON", sys.executable))
DEFAULT_ITERATIONS = 30_000

# Legacy flat layout directories (only used when --adopt-old is passed).
OLD_SCENES_DIR = Path(
    os.environ.get("AGRI3DGS_OLD_SCENES_DIR", str(SCRIPT_DIR.parent / "dogtooth_scenes"))
)
OLD_OUTPUT_DIR = SCRIPT_DIR / "output"

# kind -> (folder inside dataset root, subfolder containing raw images)
KINDS: dict[str, tuple[str, str]] = {
    "lightfields": ("hemispherical_lightfields", "local_images"),
    "surveys": ("survey_scans", "survey_images"),
}

# Matches stereo captures such as '20_3_-30_40_left.png' and '..._650.000_left_raw.png'
SIDE_RE = re.compile(r"_(left|right)(?:_raw)?\.png$", re.IGNORECASE)


@dataclass
class Scene:
    name: str
    kind: str
    src_dir: Path       # Scene directory inside the dataset
    image_dir: Path     # Scene's local_images/ or survey_images/

    @property
    def rel(self) -> str:
        return f"{KINDS[self.kind][0]}/{self.name}"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_scenes(dataset: Path, kinds: list[str]) -> list[Scene]:
    """Discover all valid scenes under the requested dataset kinds."""
    scenes: list[Scene] = []
    for kind in kinds:
        folder, image_subdir = KINDS[kind]
        root = dataset / folder
        if not root.is_dir():
            print(f"warning: {root} not found, skipping {kind}")
            continue
        for scene_dir in sorted(root.iterdir()):
            image_dir = scene_dir / image_subdir
            if image_dir.is_dir():
                scenes.append(Scene(scene_dir.name, kind, scene_dir, image_dir))
    return scenes


def matches(name: str, patterns: list[str]) -> bool:
    """Return True if scene name matches any substring or glob pattern."""
    for pat in patterns:
        if not any(ch in pat for ch in "*?["):
            pat = f"*{pat}*"
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def select_images(image_dir: Path, sides: str) -> list[Path]:
    """Select stereo PNG images matching the requested side(s)."""
    images: list[Path] = []
    for path in sorted(image_dir.iterdir()):
        match = SIDE_RE.search(path.name)
        if match and (sides == "both" or match.group(1).lower() == sides):
            images.append(path)
    return images


def copy_images(images: list[Path], dest: Path, dry_run: bool) -> int:
    """Copy images into dest, skipping files with matching size already present."""
    todo = [
        src
        for src in images
        if not ((dest / src.name).is_file() and (dest / src.name).stat().st_size == src.stat().st_size)
    ]
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        for src in todo:
            shutil.copy2(str(src), str(dest / src.name))

    if dest.is_dir():
        wanted = {p.name for p in images}
        extras = [p.name for p in dest.iterdir() if p.name not in wanted]
        if extras:
            print(
                f"warning: {len(extras)} file(s) in {dest} are not part of this selection "
                f"(e.g. {extras[0]}); COLMAP will use them too"
            )
    return len(todo)


def convert_done(scene_dir: Path) -> bool:
    """Return True if COLMAP sparse/0 camera files exist."""
    model = scene_dir / "sparse" / "0"
    return (model / "cameras.bin").is_file() or (model / "cameras.txt").is_file()


def clean_convert_outputs(scene_dir: Path) -> None:
    """Remove generated COLMAP outputs (preserving input/ and model/) for a clean rerun."""
    print(f"[convert] clearing previous COLMAP outputs in {scene_dir}")
    for name in ("distorted", "images", "sparse", "stereo"):
        shutil.rmtree(str(scene_dir / name), ignore_errors=True)
    for script in scene_dir.glob("run-colmap-*.sh"):
        script.unlink()


def adopt_old(scene: Scene, scene_dir: Path, args: argparse.Namespace) -> None:
    """Move a scene/model created by an earlier flat layout into the mirrored results tree."""
    old_scene = args.old_scenes_dir / scene.name
    old_model = args.old_output_dir / scene.name
    model_dir = scene_dir / "model"

    if old_scene.is_dir() and not scene_dir.exists():
        print(f"[adopt] {old_scene} -> {scene_dir}")
        if not args.dry_run:
            scene_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_scene), str(scene_dir))

    if old_model.is_dir() and not model_dir.exists():
        print(f"[adopt] {old_model} -> {model_dir}")
        if not args.dry_run:
            model_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_model), str(model_dir))


def run_cmd(cmd: list[object], cwd: Path, env: dict[str, str], dry_run: bool) -> None:
    """Log and execute a subprocess command unless dry_run is enabled."""
    str_cmd = [str(c) for c in cmd]
    print("$", " ".join(shlex.quote(c) for c in str_cmd), flush=True)
    if not dry_run:
        subprocess.run(str_cmd, cwd=str(cwd), env=env, check=True)


def fmt_time(seconds: float) -> str:
    """Format elapsed seconds as HhMMmSSs or MmSSs."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"


# --------------------------------------------------------------------------- #
# Scene processing: copy -> convert -> train
# --------------------------------------------------------------------------- #
def process_scene(scene: Scene, args: argparse.Namespace, env: dict[str, str]) -> str:
    scene_dir = args.results_dir / KINDS[scene.kind][0] / scene.name
    model_dir = scene_dir / "model"
    ply = model_dir / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
    completed_steps: list[str] = []
    new_images = 0

    if args.adopt_old:
        adopt_old(scene, scene_dir, args)

    # 1. Copy stereo images and JSON metadata
    if "copy" in args.steps:
        images = select_images(scene.image_dir, args.sides)
        if len(images) < args.min_images:
            raise RuntimeError(
                f"only {len(images)} '{args.sides}' images found (need at least {args.min_images})"
            )
        new_images = copy_images(images, scene_dir / "input", args.dry_run)
        print(f"[copy] {len(images)} image(s) -> {scene_dir / 'input'} ({new_images} new)")
        if not args.dry_run:
            for meta in scene.src_dir.glob("*.json"):
                if not (scene_dir / meta.name).exists():
                    shutil.copy2(str(meta), str(scene_dir / meta.name))
        if new_images:
            completed_steps.append("copy")

    # 2. COLMAP SfM + undistortion (convert.py)
    if "convert" in args.steps:
        done = convert_done(scene_dir)
        stale = done and new_images > 0
        if done and not args.force and not stale:
            print("[convert] sparse/0 already exists, skipping")
        else:
            if stale:
                print(f"[convert] {new_images} new image(s) since COLMAP last ran - redoing it")
            if not args.dry_run:
                if not (scene_dir / "input").is_dir():
                    raise RuntimeError(f"{scene_dir / 'input'} not found - run the copy step first")
                if done or args.force:
                    clean_convert_outputs(scene_dir)

            cmd: list[object] = [args.python, "convert.py", "--source_path", scene_dir]
            if args.colmap_executable:
                cmd += ["--colmap_executable", args.colmap_executable]
            if args.colmap_no_gpu:
                cmd.append("--no_gpu")
            if args.resize:
                cmd.append("--resize")
            run_cmd(cmd, args.project_dir, env, args.dry_run)
            completed_steps.append("convert")

    # 3. 3DGS Training (train.py)
    if "train" in args.steps:
        if ply.is_file() and not args.force and "convert" not in completed_steps:
            print(f"[train] {ply} already exists, skipping")
        else:
            if not args.dry_run and not convert_done(scene_dir):
                raise RuntimeError(f"no COLMAP model in {scene_dir / 'sparse' / '0'} - run convert first")

            cmd = [
                args.python,
                "train.py",
                "--source_path",
                scene_dir,
                "--model_path",
                model_dir,
                "--iterations",
                args.iterations,
                "--save_iterations",
                args.iterations,
                "--test_iterations",
                args.iterations,
            ]
            if args.eval:
                cmd.append("--eval")
            if args.disable_viewer:
                cmd.append("--disable_viewer")
            run_cmd(cmd, args.project_dir, env, args.dry_run)
            completed_steps.append("train")

    return "ran: " + ", ".join(completed_steps) if completed_steps else "nothing to do (already complete)"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_DIR,
        help="dataset root containing hemispherical_lightfields/ and survey_scans/ (default: %(default)s)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="output root mirroring the dataset layout (default: %(default)s)",
    )
    parser.add_argument(
        "--kind",
        choices=["lightfields", "surveys", "both"],
        default="both",
        help="which dataset category to process (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="PATTERN",
        default=[],
        help="only process scenes whose folder name matches (substring or glob)",
    )
    parser.add_argument(
        "--sides",
        choices=["left", "right", "both"],
        default="both",
        help="which stereo images to include (default: %(default)s)",
    )
    parser.add_argument(
        "--min-images",
        type=int,
        default=10,
        help="skip scenes with fewer images than this threshold (default: %(default)s)",
    )

    parser.add_argument(
        "--project-dir",
        type=Path,
        default=PROJECT_DIR,
        help="path to gaussian-splatting directory (default: %(default)s)",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=GSPLAT_PYTHON if GSPLAT_PYTHON.is_file() else Path(sys.executable),
        help="Python interpreter for convert.py and train.py (default: %(default)s)",
    )

    parser.add_argument(
        "--adopt-old",
        action="store_true",
        help="move scenes/models from an earlier flat layout into the mirrored results tree",
    )
    parser.add_argument(
        "--old-scenes-dir",
        type=Path,
        default=OLD_SCENES_DIR,
        help="old flat scenes folder for --adopt-old (default: %(default)s)",
    )
    parser.add_argument(
        "--old-output-dir",
        type=Path,
        default=OLD_OUTPUT_DIR,
        help="old flat models folder for --adopt-old (default: %(default)s)",
    )

    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["copy", "convert", "train"],
        default=["copy", "convert", "train"],
        help="pipeline steps to execute (default: copy convert train)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="number of training iterations (default: %(default)s)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="hold out every 8th image as a test set (train.py --eval)",
    )
    parser.add_argument(
        "--keep-viewer",
        action="store_true",
        help="keep the SIBR network viewer enabled during training",
    )

    parser.add_argument(
        "--colmap-executable",
        default="",
        help="path to colmap binary if not on PATH",
    )
    parser.add_argument(
        "--colmap-no-gpu",
        action="store_true",
        help="run COLMAP feature extraction/matching on CPU",
    )
    parser.add_argument(
        "--resize",
        action="store_true",
        help="also create 50%%/25%%/12.5%% resized image sets (requires ImageMagick)",
    )

    parser.add_argument("--force", action="store_true", help="redo steps even when outputs already exist")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print planned commands without copying files or running subprocesses",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.iterations < 1:
        raise SystemExit("--iterations must be at least 1")

    # Convert to absolute paths without resolving symlinks so conda/venv python keeps its environment.
    for attr in ("dataset", "results_dir", "project_dir", "python", "old_scenes_dir", "old_output_dir"):
        setattr(args, attr, getattr(args, attr).expanduser().absolute())

    if not args.dataset.is_dir():
        raise SystemExit(f"dataset directory not found: {args.dataset}")
    for script in ("convert.py", "train.py"):
        if not (args.project_dir / script).is_file():
            raise SystemExit(f"{script} not found in project dir: {args.project_dir}")
    if not args.python.is_file():
        raise SystemExit(f"python interpreter not found: {args.python}")

    env = os.environ.copy()
    env["PATH"] = str(args.python.parent) + os.pathsep + env.get("PATH", "")

    if "convert" in args.steps:
        colmap = args.colmap_executable or "colmap"
        if shutil.which(colmap, path=env["PATH"]) is None:
            print(
                f"warning: '{colmap}' not found on PATH. Pass --colmap-executable or ensure "
                "COLMAP is installed in the target environment.\n"
            )

    args.disable_viewer = not args.keep_viewer
    if args.disable_viewer and "--disable_viewer" not in (args.project_dir / "train.py").read_text():
        print("note: train.py does not expose --disable_viewer; omitting flag")
        args.disable_viewer = False

    kinds = list(KINDS) if args.kind == "both" else [args.kind]
    scenes = find_scenes(args.dataset, kinds)
    if args.only:
        available = [s.rel for s in scenes]
        scenes = [s for s in scenes if matches(s.name, args.only)]
        if not scenes:
            avail_text = "\n  ".join(available) or "(none)"
            raise SystemExit(f"no scene matches --only {' '.join(args.only)}. Available scenes:\n  {avail_text}")
    if not scenes:
        raise SystemExit(f"no scenes found under {args.dataset}")

    counts = {k: sum(1 for s in scenes if s.kind == k) for k in KINDS}
    dry_tag = "  [DRY RUN]" if args.dry_run else ""
    print(f"Python    : {args.python}")
    print(f"Project   : {args.project_dir}")
    print(f"Dataset   : {args.dataset}")
    print(f"Results   : {args.results_dir}")
    print(
        f"{len(scenes)} scene(s) ({counts['lightfields']} lightfields, {counts['surveys']} surveys), "
        f"sides={args.sides}, steps={'+'.join(args.steps)}, {args.iterations} iterations{dry_tag}\n"
    )
    if counts["surveys"]:
        print(
            "note: survey scans come from a multi-camera array (different intrinsics per camera), "
            "whereas convert.py assumes a single shared camera - expect slower matching and lower "
            "reconstruction quality on large survey scans.\n"
        )

    results: list[tuple[str, bool, str]] = []
    start = time.time()
    try:
        for idx, scene in enumerate(scenes, 1):
            print("=" * 78)
            print(f"[{idx}/{len(scenes)}] {scene.rel}", flush=True)
            t0 = time.time()
            try:
                status = process_scene(scene, args, env)
                ok = True
            except subprocess.CalledProcessError as exc:
                status = f"{Path(exc.cmd[1]).name} exited with code {exc.returncode}"
                ok = False
            except (RuntimeError, OSError) as exc:
                status = str(exc)
                ok = False
            prefix = "" if ok else "FAILED: "
            print(f"-> {prefix}{status} ({fmt_time(time.time() - t0)})\n", flush=True)
            results.append((scene.rel, ok, status))
    except KeyboardInterrupt:
        print("\ninterrupted - re-run the same command to resume")

    print("=" * 78)
    print(f"Summary ({fmt_time(time.time() - start)} total)")
    for name, ok, status in results:
        tag = "OK" if ok else "FAIL"
        print(f"  {tag:<4} {name}  {status}")
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"{len(results) - failed} ok, {failed} failed, {len(scenes) - len(results)} not reached")
    if not args.dry_run and "train" in args.steps:
        print(
            f"Models are in: {args.results_dir}/<kind>/<scene>/model/"
            f"point_cloud/iteration_{args.iterations}/point_cloud.ply"
        )
    return 1 if failed or len(results) < len(scenes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
