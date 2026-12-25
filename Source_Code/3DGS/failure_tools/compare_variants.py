#!/usr/bin/env python3
"""compare_variants.py - did a change (deblur layer, highlight masking, ...) actually help? Paired, frame by frame.

You train the SAME scene several times (baseline, +mask, +defocus, ...), render the SAME frames from each, and give this
script the folders. For every frame it measures every variant against the ground truth, then compares each variant with
the baseline FRAME BY FRAME (paired), with a bootstrap 95% confidence interval, so luck is not mistaken for improvement.

Measured per frame
  psnr_all      PSNR over the valid image area (black undistortion border ignored)
  psnr_nohl     PSNR with bright zones removed (saturated blobs + 'dilate' px around them, taken from the GT).
                If a change only improves psnr_all, it fixed the highlights and nothing else.
  err_hl        mean absolute error inside the small-highlight zones only
  sharp_gap     |1 - edge_p99(render)/edge_p99(GT)|  (0 = as sharp as the photo; lower is better)
  psnr_fruit    PSNR inside fruit masks (only with --fruit-masks DIR, files named like the frames)

Per variant vs baseline: mean difference, 95% CI, share of frames improved ("win rate").
  'IMPROVED'  = CI entirely on the better side AND win rate >= 60%
  'WORSE'     = CI entirely on the worse side
  otherwise   = 'no clear difference'  (this is the usual honest answer)
  'IMPROVED' means CONSISTENT across frames, not necessarily LARGE: always read the size of the mean difference too
  (rule of thumb: under ~0.2 dB PSNR or ~0.02 sharp_gap is rarely worth the extra complexity).

Usage
  python compare_variants.py --gt <gt dir> \\
        --variant baseline=<renders dir A> --variant mask=<renders dir B> --variant defocus=<renders dir C> \\
        --out <dir> [--baseline baseline] [--split test|train] [--fruit-masks <dir>] [--limit N]

IMPORTANT
  * Compare on HELD-OUT frames (train every variant with --eval and render the 'test' split). On training frames a
    variant that overfits looks better.
  * A defocus model is trained against blurry photos; its sharp test render will be penalised by PSNR if the photo is blurry.
    Judge it by sharp_gap on held-out frames AND by the geometry measures (map_error_to_3d.py, clearance), not PSNR alone.
  * Same frames, same resolution, same split for every variant. The script refuses anything else.
Needs numpy and opencv only.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blur_specular_diagnose as bs  # noqa: E402  (same folder)


def masked_psnr(a, b, keep):
    if keep is None:
        return bs.psnr(a, b)
    if keep.sum() < 50:
        return float("nan")
    d = ((a - b) ** 2).mean(axis=2)[keep]
    mse = float(d.mean())
    return 99.0 if mse < 1e-10 else float(10 * np.log10(1.0 / mse))


def bootstrap_ci(d, n_boot, rng):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(d, better_is_higher, n_boot, rng):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), "n/a"
    gain = d if better_is_higher else -d             # positive gain = better
    lo, hi = bootstrap_ci(gain, n_boot, rng)
    win = float((gain > 0).mean())
    if lo > 0 and win >= 0.6:
        v = "IMPROVED"
    elif hi < 0:
        v = "WORSE"
    else:
        v = "no clear difference"
    # report the mean/CI in the metric's own sign
    mean = float(d.mean())
    clo, chi = (lo, hi) if better_is_higher else (-hi, -lo)
    return mean, clo, chi, win, v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--variant", action="append", required=True, help="name=folder_with_renders (repeat)")
    ap.add_argument("--baseline", default=None, help="name of the baseline variant (default: the first one given)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="", help="label only, e.g. test or train; a 'train' label triggers a warning")
    ap.add_argument("--fruit-masks", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-width", type=int, default=1024)
    ap.add_argument("--hl-v", type=float, default=0.92)
    ap.add_argument("--hl-small", type=float, default=0.002)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--montage", type=int, default=6, help="write this many example montages (largest differences)")
    args = ap.parse_args()

    variants = {}
    for v in args.variant:
        if "=" not in v:
            sys.exit(f"error: --variant must look like name=folder, got {v!r}")
        name, folder = v.split("=", 1)
        if name in variants:
            sys.exit(f"error: variant name {name!r} given twice")
        variants[name] = {p.name: p for p in bs.list_images(folder)}
        if not variants[name]:
            sys.exit(f"error: no images in {folder}")
    base = args.baseline or list(variants)[0]
    if base not in variants:
        sys.exit(f"error: baseline {base!r} is not one of {list(variants)}")
    gts = {p.name: p for p in bs.list_images(args.gt)}
    names = sorted(set(gts).intersection(*[set(v) for v in variants.values()]))
    if not names:
        sys.exit("error: the GT folder and all variant folders share no file names - are these the same frames?")
    dropped = len(gts) - len(names)
    if dropped:
        print(f"note: using the {len(names)} frames present in every folder ({dropped} GT frames skipped)")
    if args.limit:
        names = names[: args.limit]
    if len(names) < 10:
        print(f"WARNING: only {len(names)} frames - confidence intervals will be very wide.")
    if args.split.lower().startswith("train"):
        print("WARNING: these are TRAINING frames; a variant that overfits will look better. Use held-out frames to decide.")
    fruit = {p.name: p for p in bs.list_images(args.fruit_masks)} if args.fruit_masks else {}

    out = Path(args.out)
    (out / "montage").mkdir(parents=True, exist_ok=True)
    k = max(1, args.dilate)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1))
    metrics = ["psnr_all", "psnr_nohl", "err_hl", "sharp_gap"] + (["psnr_fruit"] if fruit else [])
    rows, cache = [], {}
    for i, n in enumerate(names):
        gt_full = bs.load_rgb(gts[n], args.max_width)
        rect = bs.valid_rect(gt_full)
        gt = bs.crop(gt_full, rect)
        g_edge = bs.laplacian_stats(gt)[0]
        small, large, _ = bs.bright_blobs(gt, args.hl_v, args.hl_small)
        zone_all = cv2.dilate((small | large).astype(np.uint8), kern).astype(bool)
        zone_hl = cv2.dilate(small.astype(np.uint8), kern).astype(bool)
        fm = None
        if fruit:
            if n in fruit:
                m = cv2.imread(str(fruit[n]), cv2.IMREAD_GRAYSCALE)
                m = cv2.resize(m, (gt_full.shape[1], gt_full.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
                fm = bs.crop(m[..., None], rect)[..., 0]
        for vname, files in variants.items():
            rd = bs.load_rgb(files[n], args.max_width)
            if rd.shape != gt_full.shape:
                rd = cv2.resize(rd, (gt_full.shape[1], gt_full.shape[0]), interpolation=cv2.INTER_AREA)
            rd = bs.crop(rd, rect)
            err = np.abs(gt - rd).mean(axis=2)
            r_edge = bs.laplacian_stats(rd)[0]
            row = dict(frame=n, variant=vname, psnr_all=bs.psnr(gt, rd),
                       psnr_nohl=masked_psnr(gt, rd, ~zone_all),
                       err_hl=float(err[zone_hl].mean()) if zone_hl.any() else float("nan"),
                       sharp_gap=abs(1.0 - r_edge / (g_edge + 1e-9)))
            if fruit:
                row["psnr_fruit"] = masked_psnr(gt, rd, fm) if fm is not None and fm.any() else float("nan")
            rows.append(row)
            if vname in (base,) or len(variants) <= 4:
                cache[(n, vname)] = (rd, err)
        cache[(n, "_gt")] = (gt, None)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(names)}")
        # keep memory bounded: only retain the frames we may need for montage later
        if len(cache) > 400:
            for key in list(cache)[:120]:
                cache.pop(key, None)

    with open(out / "variants_per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by = {v: {r["frame"]: r for r in rows if r["variant"] == v} for v in variants}
    rng = np.random.default_rng(args.seed)
    higher_better = {"psnr_all": True, "psnr_nohl": True, "psnr_fruit": True, "err_hl": False, "sharp_gap": False}
    summary = []
    print("\n=== variant comparison (paired, frame by frame) ===")
    print(f"frames: {len(names)}   baseline: {base}   split: {args.split or 'unlabelled'}")
    print(f"\n{'variant':<14}" + "".join(f"{m:>13}" for m in metrics) + "   (mean over frames)")
    for v in variants:
        print(f"{v:<14}" + "".join(f"{np.nanmean([by[v][n][m] for n in names]):>13.4f}" for m in metrics))
    for v in variants:
        if v == base:
            continue
        print(f"\n{v}  vs  {base}")
        print(f"  {'metric':<12}{'mean diff':>11}{'95% CI':>22}{'frames better':>15}   verdict")
        for m in metrics:
            d = np.array([by[v][n][m] - by[base][n][m] for n in names], float)
            mean, lo, hi, win, ver = verdict(d, higher_better[m], args.boot, rng)
            arrow = "(higher is better)" if higher_better[m] else "(lower is better)"
            print(f"  {m:<12}{mean:>+11.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}{100*win:>14.0f}%   {ver}  {arrow}")
            summary.append(dict(variant=v, baseline=base, metric=m, mean_diff=mean, ci_lo=lo, ci_hi=hi, win_rate=win, verdict=ver))
    with open(out / "variants_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "baseline", "metric", "mean_diff", "ci_lo", "ci_hi", "win_rate", "verdict"])
        w.writeheader()
        w.writerows(summary)

    # montage of the frames where the variants differ most (by psnr_all)
    if len(variants) > 1 and args.montage:
        spread = []
        for n in names:
            vals = [by[v][n]["psnr_all"] for v in variants]
            spread.append((max(vals) - min(vals), n))
        spread.sort(reverse=True)
        vlist = list(variants)[:4]
        for _, n in spread[: args.montage]:
            if (n, "_gt") not in cache or any((n, v) not in cache for v in vlist):
                continue
            gt = cache[(n, "_gt")][0]
            tiles_top = [(np.clip(gt, 0, 1) * 255).astype(np.uint8)]
            tiles_bot = [np.zeros_like(tiles_top[0])]
            for v in vlist:
                rd, err = cache[(n, v)]
                tiles_top.append((np.clip(rd, 0, 1) * 255).astype(np.uint8))
                heat = cv2.applyColorMap((np.clip(err / 0.25, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                tiles_bot.append(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))
            for t, label in zip(tiles_top, ["ground truth"] + [f"{v}  PSNR {by[v][n]['psnr_all']:.1f}" for v in vlist]):
                cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            img = np.concatenate([np.concatenate(tiles_top, 1), np.concatenate(tiles_bot, 1)], 0)
            cv2.imwrite(str(out / "montage" / f"{Path(n).stem}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nwrote {out/'variants_summary.csv'}, {out/'variants_per_frame.csv'} and montages in {out/'montage'}")
    print("Reminder: PSNR is photometric. For the robot also compare geometry (map_error_to_3d.py report, clearance / phantom rates).")


if __name__ == "__main__":
    main()
