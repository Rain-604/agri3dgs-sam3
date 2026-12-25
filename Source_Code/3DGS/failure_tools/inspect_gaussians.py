#!/usr/bin/env python3
"""inspect_gaussians.py - look inside a trained 3DGS model (.ply) for needles, haze and floater candidates.

Reads the standard uncompressed 3DGS point_cloud.ply (original 3DGS, nerfstudio splatfacto export,
gsplat exports) and reports:
  * needle-like Gaussians, using the effective-rank measure from "Effective Rank Analysis and
    Regularization for Enhanced 3D Gaussian Splatting" (Hyung et al.): with scales s1>=s2>=s3,
    q_i = s_i^2 / sum(s_j^2) and erank = exp(-sum q_i ln q_i). erank is ~1 for a needle (one long axis),
    ~2 for a flat disk, 3 for a sphere. That paper uses erank < 1.04 to count needles
    (and < 1.02 for its red visualisation).
  * low-opacity share, and large + faint Gaussians (candidates for transparent haze)
  * sparse-region Gaussians far from their neighbours (candidates for small floaters; this is a density
    test, so it also flags the thin outer edges of the scene - the needle count is the more reliable number)
and can export a copy of the model with those Gaussians coloured, so you can fly to them in a
viewer such as SuperSplat (needles = red, large+faint = blue, sparse-region = green).

The thresholds are heuristics for ranking and visual inspection, not validated pass/fail limits.
Tune them with the options below and always confirm by looking at the viewer.

Usage:
    python inspect_gaussians.py <model>/point_cloud/iteration_30000/point_cloud.ply
    python inspect_gaussians.py model.ply --export-flagged flagged.ply          # full model, flagged ones recoloured
    python inspect_gaussians.py model.ply --export-flagged only.ply --only-flagged
    python inspect_gaussians.py model.ply --plot stats.png

Dependencies: numpy. Optional: scipy (isolated-Gaussian check), matplotlib (--plot).
SuperSplat's "compressed.ply" is NOT supported; export an uncompressed .ply instead.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

C0 = 0.28209479177387814  # spherical-harmonic DC constant: rgb = 0.5 + C0 * f_dc
PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
             "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2",
             "int32": "<i4", "uint32": "<u4", "float32": "<f4", "float64": "<f8"}


def read_ply(path):
    with open(path, "rb") as f:
        header = b""
        while True:
            line = f.readline()
            if not line:
                sys.exit("error: no end_header found - this is not a binary PLY file")
            header += line
            if line.strip() == b"end_header":
                break
        offset = f.tell()
    lines = header.decode("ascii", errors="replace").splitlines()
    if not lines or lines[0].strip() != "ply":
        sys.exit("error: not a PLY file")
    if not any("binary_little_endian" in l for l in lines if l.startswith("format")):
        sys.exit("error: only binary_little_endian PLY files are supported")
    n, props, in_vertex, others = None, [], False, []
    for l in lines:
        t = l.split()
        if t[:1] == ["element"]:
            in_vertex = t[1] == "vertex"
            if in_vertex:
                n = int(t[2])
            else:
                others.append(t[1])
        elif t[:1] == ["property"] and in_vertex:
            if t[1] == "list" or t[1] not in PLY_TYPES:
                sys.exit(f"error: unsupported PLY property: {l}")
            props.append((t[2], PLY_TYPES[t[1]]))
    if n is None or others:
        sys.exit("error: unexpected PLY layout (extra elements: {}). If this is a compressed SuperSplat .ply, "
                 "export an uncompressed one.".format(others or "no vertex element"))
    arr = np.fromfile(path, dtype=np.dtype(props), count=n, offset=offset)
    need = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"]
    missing = [k for k in need if k not in arr.dtype.names]
    if missing:
        sys.exit(f"error: this does not look like a standard 3DGS ply (missing fields {missing})")
    return header, arr


def write_ply(path, header, arr):
    hdr = re.sub(r"element vertex \d+", f"element vertex {len(arr)}", header.decode("ascii"))
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(arr.tobytes())


def effective_rank(scales_desc):
    q = scales_desc ** 2
    q = q / q.sum(axis=1, keepdims=True)
    return np.exp(-(q * np.log(np.clip(q, 1e-30, None))).sum(axis=1))


def pct(a, n):
    return f"{int(a):>10,d}  ({100.0 * a / max(n, 1):5.2f}%)"


def add_threshold_args(ap):
    """Options shared with batch_inspect.py."""
    ap.add_argument("--erank-thresh", type=float, default=1.04, help="needle if effective rank below this (paper: 1.04 count, 1.02 plot)")
    ap.add_argument("--long-factor", type=float, default=3.0, help="a needle is 'long' if its longest axis > this x the median longest axis")
    ap.add_argument("--visible-opacity", type=float, default=0.2, help="opacity at/above which a Gaussian counts as visible")
    ap.add_argument("--invisible-opacity", type=float, default=0.05, help="opacity below which a Gaussian is practically invisible")
    ap.add_argument("--big-factor", type=float, default=5.0, help="'big' = longest axis > this x the median longest axis")
    ap.add_argument("--knn", type=int, default=8, help="neighbours used for the isolation test")
    ap.add_argument("--iso-factor", type=float, default=5.0, help="isolated if mean kNN distance > this x the median")
    ap.add_argument("--no-isolated", action="store_true", help="skip the isolated-Gaussian test (needs scipy; slow on huge models)")


def compute(arr, args):
    """Per-Gaussian measurements and flags for one loaded model. Returns a dict of arrays and numbers."""
    n = len(arr)
    pos = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    scales = np.exp(np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float64))  # stored as log
    scales = -np.sort(-scales, axis=1)                                                                       # s1 >= s2 >= s3
    opacity = 1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float64)))                                        # stored as logit
    smax = scales[:, 0]
    erank = effective_rank(scales)
    med_smax = float(np.median(smax))

    needle = erank < args.erank_thresh
    long_ = smax > args.long_factor * med_smax
    visible = opacity >= args.visible_opacity
    vis_long_needle = needle & long_ & visible
    big_faint = (smax > args.big_factor * med_smax) & (opacity < args.visible_opacity)

    isolated = np.zeros(n, bool)
    iso_note = "skipped"
    if not args.no_isolated:
        try:
            from scipy.spatial import cKDTree
            t0 = time.time()
            idx = np.flatnonzero(visible)
            if len(idx) > args.knn + 1:
                d, _ = cKDTree(pos[idx]).query(pos[idx], k=args.knn + 1, workers=-1)
                dm = d[:, 1:].mean(axis=1)
                isolated[idx[dm > args.iso_factor * np.median(dm)]] = True
                iso_note = f"{time.time() - t0:.1f}s"
        except ImportError:
            iso_note = "scipy not installed - skipped"
    return dict(n=n, pos=pos, smax=smax, erank=erank, opacity=opacity, med_smax=med_smax, needle=needle,
                long_=long_, visible=visible, vis_long_needle=vis_long_needle, big_faint=big_faint,
                isolated=isolated, iso_note=iso_note)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    add_threshold_args(ap)
    ap.add_argument("--export-flagged", default="", help="write a recoloured copy of the model here")
    ap.add_argument("--only-flagged", action="store_true", help="with --export-flagged: keep only the flagged Gaussians")
    ap.add_argument("--export-pruned", default="",
                    help="write a copy of the model WITHOUT the flagged Gaussians (to test whether they really hurt: "
                         "re-render with it and compare held-out metrics)")
    ap.add_argument("--plot", default="", help="save histograms to this PNG")
    args = ap.parse_args()

    header, arr = read_ply(args.ply)
    r = compute(arr, args)
    n, pos, smax, erank, opacity = r["n"], r["pos"], r["smax"], r["erank"], r["opacity"]
    needle, long_, vis_long_needle = r["needle"], r["long_"], r["vis_long_needle"]
    big_faint, isolated, med_smax, iso_note = r["big_faint"], r["isolated"], r["med_smax"], r["iso_note"]

    lo, hi = np.percentile(pos, 1, axis=0), np.percentile(pos, 99, axis=0)
    print(f"file: {args.ply}\nGaussians: {n:,}")
    print("position range, 1st-99th percentile:  " + "  ".join(f"{a}[{l:.2f}, {h:.2f}]" for a, l, h in zip("xyz", lo, hi)))
    print(f"longest-axis size (scene units): median {med_smax:.4g}, 99th pct {np.percentile(smax, 99):.4g}, max {smax.max():.4g}")
    print("  (sanity check: these should be small compared with the position range above; if they look huge, "
          "the file may not store log-scales)")
    print(f"opacity: median {np.median(opacity):.3f}")
    print(f"  practically invisible (< {args.invisible_opacity:g}):  {pct((opacity < args.invisible_opacity).sum(), n)}")
    print(f"  faint (< {args.visible_opacity:g}):                   {pct((opacity < args.visible_opacity).sum(), n)}")
    print(f"effective rank: median {np.median(erank):.2f}")
    print(f"  needle-like (erank < {args.erank_thresh:g}):          {pct(needle.sum(), n)}")
    print(f"  ... of which long (> {args.long_factor:g}x median size): {pct((needle & long_).sum(), n)}")
    print(f"  ... long AND visible (opacity >= {args.visible_opacity:g}): {pct(vis_long_needle.sum(), n)}   <- the ones that draw spikes")
    print(f"big + faint (haze candidates):            {pct(big_faint.sum(), n)}")
    print(f"sparse-region (floater / sparse-edge candidates) [{iso_note}]:  {pct(isolated.sum(), n)}")
    print("  (a density test: it catches isolated floaters but also the thin outer edges of the scene - check them in the viewer)")

    if args.export_flagged:
        if "f_dc_0" not in arr.dtype.names:
            sys.exit("error: model has no f_dc_* colour fields, cannot recolour")
        out = arr.copy()
        colour = np.zeros((n, 3))
        flagged = vis_long_needle | big_faint | isolated
        for mask, rgb in ((isolated, (0, 1, 0)), (big_faint, (0, 0.4, 1)), (vis_long_needle, (1, 0, 0))):  # needles win ties
            colour[mask] = rgb
        for c in range(3):
            out[f"f_dc_{c}"][flagged] = ((colour[flagged, c] - 0.5) / C0).astype(out[f"f_dc_{c}"].dtype)
        for name in out.dtype.names:
            if name.startswith("f_rest_"):
                out[name][flagged] = 0
        if args.only_flagged:
            out = out[flagged]
        write_ply(args.export_flagged, header, out)
        print(f"\nwrote {args.export_flagged} ({len(out):,} Gaussians). red = long visible needles, "
              "blue = big+faint, green = sparse-region")

    if args.export_pruned:
        flagged = vis_long_needle | big_faint | isolated
        write_ply(args.export_pruned, header, arr[~flagged])
        print(f"wrote {args.export_pruned} ({int((~flagged).sum()):,} Gaussians kept, {int(flagged.sum()):,} removed). "
              "Put it in a COPY of the model folder as point_cloud.ply, re-run render.py and compare_renders.py, "
              "and check that held-out metrics improve and the spikes are gone.")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
            ax[0].hist(erank, bins=80, range=(1, 3)); ax[0].set_yscale("log"); ax[0].axvline(args.erank_thresh, color="r")
            ax[0].set_title("effective rank (1 = needle, 2 = disk, 3 = sphere)", fontsize=9)
            ax[1].hist(opacity, bins=80, range=(0, 1)); ax[1].set_yscale("log"); ax[1].set_title("opacity", fontsize=9)
            ax[2].hist(np.log10(smax), bins=80); ax[2].set_yscale("log"); ax[2].set_title("log10 longest axis (scene units)", fontsize=9)
            fig.tight_layout(); fig.savefig(args.plot, dpi=130)
            print(f"wrote {args.plot}")
        except ImportError:
            print("matplotlib not installed - skipped --plot")


if __name__ == "__main__":
    main()
