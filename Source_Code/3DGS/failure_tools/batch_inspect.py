#!/usr/bin/env python3
"""batch_inspect.py - run the Gaussian checks on every trained model in a folder and rank the scenes.

For each model it reports the share of needle-like, long+visible needle, large+faint (haze) and
sparse-region Gaussians (same definitions and thresholds as inspect_gaussians.py), writes one CSV row
per scene, and prints the scenes ranked by the share of long visible needles. Scenes that stand out
from the rest are marked HIGH (robust z-score > 2, needs at least 5 scenes).

Usage (original 3DGS layout  <root>/<scene>/point_cloud/iteration_<N>/point_cloud.ply):
    python batch_inspect.py <root> --csv scenes_gaussians.csv
    python batch_inspect.py <root> --iteration 30000
    python batch_inspect.py <root> --pattern "*/splat.ply"        # other layouts: a glob relative to <root>

Same threshold options as inspect_gaussians.py (--erank-thresh, --long-factor, ...).
These are rankings for deciding which scenes to open in a viewer first, not pass/fail limits.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_gaussians as ig  # noqa: E402


def find_models(root, pattern, iteration):
    root = Path(root)
    if root.is_file():
        return [(root.parent.name, None, root)]
    cands = sorted(root.glob(pattern))
    if not cands:
        sys.exit(f"error: no files match {pattern!r} under {root}")
    groups = {}
    for p in cands:
        m = re.search(r"iteration_(\d+)", str(p))
        it = int(m.group(1)) if m else None
        # model folder = the folder above 'point_cloud' (original layout), else the file's own folder
        model_dir = p.parent.parent.parent if (m and p.parent.parent.name == "point_cloud") else p.parent
        groups.setdefault(model_dir, []).append((it, p))
    out = []
    for model_dir, items in sorted(groups.items()):
        if iteration is not None:
            items = [x for x in items if x[0] == iteration]
            if not items:
                continue
        it, p = max(items, key=lambda x: (x[0] is not None, x[0] or 0))
        out.append((model_dir.name, it, p))
    names = [o[0] for o in out]
    if len(set(names)) != len(names):  # duplicate folder names -> use the path relative to root
        out = [(str(p.relative_to(root)).replace("/", "__"), it, p) for _, it, p in out]
    if not out:
        sys.exit("error: no models left after applying --iteration")
    return out


def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-12:
        mad = x.std() if x.std() > 1e-12 else 1.0
    return (x - med) / mad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder that holds the trained models (or one .ply file)")
    ap.add_argument("--pattern", default="**/point_cloud/iteration_*/point_cloud.ply")
    ap.add_argument("--iteration", type=int, default=None, help="use this iteration (default: the highest found per model)")
    ap.add_argument("--csv", default="scenes_gaussians.csv")
    ig.add_threshold_args(ap)
    args = ap.parse_args()

    models = find_models(args.root, args.pattern, args.iteration)
    print(f"found {len(models)} model(s)")
    rows = []
    for scene, it, path in models:
        try:
            _, arr = ig.read_ply(path)
        except SystemExit as e:
            print(f"  skipping {scene}: {e}")
            continue
        r = ig.compute(arr, args)
        n = r["n"]
        pc = lambda m: 100.0 * float(m.sum()) / max(n, 1)  # noqa: E731
        rows.append(dict(
            scene=scene, iteration=it if it is not None else "", gaussians=n,
            median_size=r["med_smax"], median_erank=float(np.median(r["erank"])),
            pct_invisible=pc(r["opacity"] < args.invisible_opacity),
            pct_faint=pc(r["opacity"] < args.visible_opacity),
            pct_needle=pc(r["needle"]), pct_long_needle=pc(r["needle"] & r["long_"]),
            pct_visible_long_needle=pc(r["vis_long_needle"]),
            pct_big_faint=pc(r["big_faint"]), pct_sparse=pc(r["isolated"]), ply=str(path)))
        print(f"  {scene}: {n:,} Gaussians")
        del arr, r
    if not rows:
        sys.exit("error: nothing could be read")

    key = "pct_visible_long_needle"
    z = robust_z([r[key] for r in rows]) if len(rows) >= 5 else np.zeros(len(rows))
    for r, zz in zip(rows, z):
        r["needle_z"] = float(zz)
        r["flag"] = "HIGH" if (len(rows) >= 5 and zz > 2) else ""

    cols = list(rows[0].keys())
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: -r[key]):
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"\n{'scene':28s} {'Gaussians':>11s} {'needle%':>8s} {'long+vis':>9s} {'bigfaint%':>10s} {'sparse%':>8s}")
    for r in sorted(rows, key=lambda r: -r[key]):
        print(f"{r['scene'][:28]:28s} {r['gaussians']:>11,d} {r['pct_needle']:8.2f} {r[key]:9.2f} "
              f"{r['pct_big_faint']:10.2f} {r['pct_sparse']:8.2f}  {r['flag']}")
    print(f"\nwrote {args.csv}")
    print("Next: open the HIGH scenes (and the lowest ones, for contrast) with inspect_gaussians.py --export-flagged "
          "and check in a viewer that the red Gaussians really are spikes.")


if __name__ == "__main__":
    main()
