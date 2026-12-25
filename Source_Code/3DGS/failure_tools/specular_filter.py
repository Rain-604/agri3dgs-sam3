#!/usr/bin/env python3
"""specular_filter.py - soften blown-out highlights in a TRAINED 3DGS .ply and restore the fruit's own colour.

An APPEARANCE tool: it edits stored colours, it does not refit. Expect PSNR against the saturated ground truth to fall;
judge it by looking at the fruit and by the before/after numbers it prints (highlight/body ratio, hue distance).

What it does, inside one region only (--center/--radius, e.g. one strawberry):
  Stage 1  SH low-pass      higher bands of f_rest are multiplied by exp(-sigma*l*(l+1))   (view-dependent glare)
  Stage 2  highlight soft-knee   Gaussians brighter than ref*(1+margin) are compressed smoothly towards ref*ceiling
           hue recovery     the compressed (washed-out) Gaussians are blended towards the unlit hue of the fruit
The reference ("what this surface looks like unlit") comes only from OPAQUE Gaussians of the region.

  # 1. find where the highlights are (prints candidate centres and a radius)
  python specular_filter.py IN.ply --find_highlights
  # 2. look at what a setting would do, nothing written
  python specular_filter.py IN.ply OUT.ply --center X Y Z --radius R --dry_run
  # 3. write it
  python specular_filter.py IN.ply OUT.ply --center X Y Z --radius R --margin 0.2 --ceiling 1.6

Same .ply schema out as in. No plyfile needed. scipy is only needed for --mode knn.
"""
from __future__ import annotations
import argparse
import math
import numpy as np
from prune_gaussians import read_ply, write_ply, C0

W = np.array([0.2126, 0.7152, 0.0722])


def lum(rgb):
    return np.clip(rgb, 0, None) @ W


def sat(rgb):
    p = np.clip(rgb, 0, None)
    v = p.max(1)
    return (v - p.min(1)) / np.maximum(v, 1e-6)


def pcts(x):
    return f"p50={np.percentile(x, 50):.3f} p90={np.percentile(x, 90):.3f} p99={np.percentile(x, 99):.3f} max={x.max():.3f}"


def reference(y, rgb, opq_ok, xyz, args):
    """Per-Gaussian reference luminance (n,) and reference rgb (n,3) from opaque Gaussians only."""
    n = len(y)
    pool = np.flatnonzero(opq_ok)
    if len(pool) < 50:
        print(f"  warning: only {len(pool)} opaque Gaussians in the region; using all of them for the reference")
        pool = np.arange(n)
    if args.mode == "object":
        ys = y[pool]
        y_ref = float(np.percentile(ys, args.ref_percentile))
        lo = np.percentile(ys, max(args.ref_percentile - 15, 5))
        hi = np.percentile(ys, min(args.ref_percentile + 15, 95))
        sel = pool[(ys >= lo) & (ys <= hi)]
        rgb_ref = np.median(np.clip(rgb[sel], 0, None), axis=0)
        print(f"  reference (object): luma {y_ref:.3f}, rgb ({rgb_ref[0]:.2f}, {rgb_ref[1]:.2f}, {rgb_ref[2]:.2f}), "
              f"from {len(pool)} opaque Gaussians")
        return np.full(n, y_ref), np.tile(rgb_ref, (n, 1))
    from scipy.spatial import cKDTree
    k = min(args.knn_k, len(pool))
    tree = cKDTree(xyz[pool])
    y_ref = np.empty(n)
    rgb_ref = np.empty((n, 3))
    for s in range(0, n, 50000):
        _, nb = tree.query(xyz[s:s + 50000], k=k, workers=-1)
        nb = pool[nb.reshape(-1, k)]
        ny, nr = y[nb], np.clip(rgb[nb], 0, None)
        yr = np.percentile(ny, args.ref_percentile, axis=1)
        dark = ny <= yr[:, None]
        cnt = np.maximum(dark.sum(1, keepdims=True), 1)
        y_ref[s:s + 50000] = yr
        rgb_ref[s:s + 50000] = (nr * dark[:, :, None]).sum(1) / cnt
    return y_ref, rgb_ref


def find_highlights(xyz, rgb, op, args):
    y = lum(rgb)
    ok = op >= 0.3
    thr = np.percentile(y[ok], 99)
    cand = np.flatnonzero(ok & (y >= thr))
    ext = float(np.percentile(xyz, 99, axis=0).max() - np.percentile(xyz, 1, axis=0).min())
    vox = args.voxel if args.voxel else ext / 100
    key = np.floor(xyz[cand] / vox).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)[:10]
    print(f"{len(cand)} very bright opaque Gaussians (luma >= {thr:.2f}); voxel {vox:.4g}. Densest spots:")
    print(f"{'#':>2} {'count':>6}   centre (x y z)                 suggested --radius")
    for r, o in enumerate(order):
        c = xyz[cand[inv.ravel() == o]].mean(0)
        print(f"{r:>2} {cnt[o]:>6}   {c[0]:>9.3f} {c[1]:>9.3f} {c[2]:>9.3f}      {4 * vox:.3g}")
    print("\nOpen the .ply in a viewer, check which spot is a fruit, then use its centre and a radius that just covers that fruit.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--find_highlights", action="store_true")
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"))
    ap.add_argument("--radius", type=float)
    ap.add_argument("--region_all", action="store_true", help="apply to the whole scene (flattens everything; use with care)")
    ap.add_argument("--mode", choices=["object", "knn"], default="object")
    ap.add_argument("--knn_k", type=int, default=64)
    ap.add_argument("--ref_percentile", type=float, default=40.0, help="luminance percentile taken as 'unlit surface' (30-50)")
    ap.add_argument("--ref_min_opacity", type=float, default=0.3, help="only Gaussians this opaque define the reference")
    ap.add_argument("--margin", type=float, default=0.2, help="knee: compress above ref*(1+margin)")
    ap.add_argument("--ceiling", type=float, default=1.6, help="highlights end up below ref*ceiling (must exceed 1+margin)")
    ap.add_argument("--chroma", type=float, default=0.85, help="0..1 how much unlit hue to restore on compressed Gaussians")
    ap.add_argument("--all_hues", action="store_true", help="also tint Gaussians that are already as saturated as the reference")
    ap.add_argument("--sigma", type=float, default=0.25, help="SH low-pass on f_rest, 0 = off")
    ap.add_argument("--no_scale_rest", action="store_true", help="do not scale f_rest of compressed Gaussians")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    header, d = read_ply(args.input)
    n = len(d)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    dc = np.stack([d[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64)
    rgb = 0.5 + C0 * dc                                        # unclipped
    op = 1 / (1 + np.exp(-d["opacity"].astype(np.float64)))
    if args.find_highlights:
        find_highlights(xyz, rgb, op, args)
        return
    if args.output is None and not args.dry_run:
        raise SystemExit("error: give an output path (or --dry_run)")
    if args.ceiling <= 1 + args.margin:
        raise SystemExit("error: --ceiling must be larger than 1 + --margin")
    if (args.center is None) != (args.radius is None):
        raise SystemExit("error: give --center and --radius together")
    if args.center is None and not args.region_all:
        raise SystemExit("error: no region. Use --center X Y Z --radius R (see --find_highlights), or --region_all to\n"
                         "       process the whole scene (it will flatten every bright surface, not just fruit highlights).")
    if args.center is not None:
        mask = np.linalg.norm(xyz - np.array(args.center), axis=1) <= args.radius
        print(f"region: {mask.sum()} of {n} Gaussians inside radius {args.radius}")
        if mask.sum() < 50:
            raise SystemExit("error: fewer than 50 Gaussians in the region; check --center/--radius (scene units)")
    else:
        mask = np.ones(n, bool)
        print("warning: --region_all, the whole scene is the region")
    idx = np.flatnonzero(mask)

    y = lum(rgb[idx])
    y_ref, rgb_ref = reference(y, rgb[idx], op[idx] >= args.ref_min_opacity, xyz[idx], args)
    y_ref = np.maximum(y_ref, 1e-4)
    yt = y_ref * (1 + args.margin)
    L = np.maximum(y_ref * args.ceiling - yt, 1e-6)
    over = y > yt
    yn = y.copy()
    e = y[over] - yt[over]
    yn[over] = yt[over] + L[over] * (1 - np.exp(-e / L[over]))        # slope 1 at the knee, ceiling ref*ceiling
    ratio = np.where(y > 1e-6, yn / np.maximum(y, 1e-6), 1.0)

    pos = np.clip(rgb[idx], 0, None)
    chroma_cur = pos / np.maximum(y, 1e-6)[:, None]
    yr_rgb = np.maximum(lum(rgb_ref), 1e-4)
    chroma_ref = np.clip(rgb_ref, 0, None) / yr_rgb[:, None]
    pull = np.clip((y - yn) / np.maximum(y, 1e-6), 0, 1)
    blend = args.chroma * np.clip(pull / 0.3, 0, 1)                    # >= 30% luminance cut = full hue restoration
    if not args.all_hues:
        blend = blend * (sat(rgb[idx]) < sat(rgb_ref) * 0.9)           # only washed-out Gaussians are re-tinted
    chroma_new = (1 - blend[:, None]) * chroma_cur + blend[:, None] * chroma_ref
    rgb_new = rgb[idx].copy()
    rgb_new[over] = (chroma_new * yn[:, None])[over]
    ynew = lum(rgb_new)

    dist0 = np.linalg.norm(chroma_cur - chroma_ref, axis=1)
    dist1 = np.linalg.norm(rgb_new / np.maximum(ynew, 1e-6)[:, None] - chroma_ref, axis=1)
    print(f"\nluminance of region Gaussians before: {pcts(y)}")
    print(f"luminance of region Gaussians after : {pcts(ynew)}")
    print(f"highlight/body ratio (p99/p50): {np.percentile(y, 99) / np.percentile(y, 50):.2f} -> "
          f"{np.percentile(ynew, 99) / np.percentile(ynew, 50):.2f}")
    if over.any():
        print(f"hue distance to unlit fruit (over-bright Gaussians, median): {np.median(dist0[over]):.3f} -> {np.median(dist1[over]):.3f}")
    frac = over.mean()
    print(f"compressed {over.sum()} of {len(idx)} region Gaussians ({frac * 100:.1f}%), re-tinted {(blend > 0).sum()}")
    if frac > 0.4:
        print("warning: more than 40% of the region was compressed: the reference is too low or the margin too small "
              "(raise --ref_percentile or --margin), otherwise the fruit's shading will be flattened.")
    if args.dry_run:
        print("dry run: nothing written")
        return

    # write: only rows that changed, so untouched Gaussians stay bit-identical
    rows = idx[over]
    for i in range(3):
        d[f"f_dc_{i}"][rows] = ((rgb_new[over][:, i] - 0.5) / C0).astype(d[f"f_dc_{i}"].dtype)
    rest = [k for k in d.dtype.names if k.startswith("f_rest_")]
    if rest and (args.sigma > 0 or not args.no_scale_rest):
        r3 = np.stack([d[k] for k in rest], 1).astype(np.float64).reshape(n, 3, -1)
        cpc = r3.shape[2]
        deg = int(round(math.sqrt(cpc + 1))) - 1
        if 3 * ((deg + 1) ** 2 - 1) != len(rest):
            raise SystemExit(f"unexpected f_rest count {len(rest)}")
        if args.sigma > 0:
            for l in range(1, deg + 1):
                r3[idx, :, l * l - 1:(l + 1) ** 2 - 1] *= math.exp(-args.sigma * l * (l + 1))
        if not args.no_scale_rest:
            r3[idx[over]] *= ratio[over][:, None, None]
        flat = r3.reshape(n, len(rest))
        for j, k in enumerate(rest):
            d[k] = flat[:, j].astype(d[k].dtype)
    write_ply(args.output, header, d)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
