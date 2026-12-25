#!/usr/bin/env python3
"""failure_regions.py - find WHERE a render fails, from the error map, and measure how much.

For every (real frame, render) pair it
  * builds an error map  (abs: blurred mean absolute colour error, or dssim: (1 - SSIM map) / 2),
  * marks pixels above a threshold, removes specks, and groups the rest into failure regions,
  * writes per-frame numbers (failed-area fraction, number of regions, largest region, fruit coverage...),
    per-region numbers (box, size, error, overlap with fruit, elongation) and an overlay image.

It also records the failed-pixel fraction at several thresholds (fail_frac_t0.05 ...). Those columns are
what calibrate_thresholds.py uses to pick the threshold that best matches YOUR hand labels, so the
default thresholds here are only a starting point, not validated limits.

Elongation (long thin region ~ streak / needle / thin stem; blob ~ floater / occlusion) is a hint, not a diagnosis.

Usage (put the output next to compare_renders.py's output so calibrate_thresholds.py finds both):
    python failure_regions.py --gt <gt_dir> --render <render_dir> --out reports/scene01_test \
        [--gt-masks <dir> --map abs --thresh 0.10 --blur 2]

Outputs in <out>: failure_frames.csv, failure_regions.csv, overlay/NNNNN.jpg
Dependencies: numpy, opencv-python, scikit-image (only for --map dssim). Needs compare_renders.py in the same folder.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_renders as cr  # noqa: E402


def error_map(gt, rd, kind, blur):
    """gt, rd: float32 RGB in [0,1]. Returns an HxW error map in [0,1]."""
    if kind == "dssim":
        from skimage.metrics import structural_similarity
        _, smap = structural_similarity(gt, rd, channel_axis=2, data_range=1.0, win_size=11,
                                        gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True)
        e = (1.0 - smap.mean(axis=2)) / 2.0
    else:
        e = np.abs(gt - rd).mean(axis=2)
    if blur > 0:
        e = cv2.GaussianBlur(e, (0, 0), blur)
    return np.clip(e, 0, 1).astype(np.float32)


def regions_from(e, thresh, min_area_frac, open_px):
    """Return (cleaned boolean mask, label image, list of kept component ids with stats)."""
    b = (e > thresh).astype(np.uint8)
    if open_px > 1:
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    min_area = max(1, int(min_area_frac * e.size))
    keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
    keep = sorted(keep, key=lambda k: -stats[k, cv2.CC_STAT_AREA])[:200]
    clean = np.isin(lab, keep) if keep else np.zeros(e.shape, bool)
    return clean, lab, keep, stats


def elongation(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return 1.0
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]).astype(np.float64))))
    return float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--render", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", choices=["abs", "dssim"], default="abs", help="error map type (dssim is less brightness-dependent)")
    ap.add_argument("--blur", type=float, default=2.0, help="Gaussian blur (pixels, at working resolution) to tolerate tiny misalignment")
    ap.add_argument("--thresh", type=float, default=0.05,
                    help="error above this = failed pixel (used for the regions). 0.05 suits dark scenes such as night/flash "
                         "images; bright scenes usually need more. Calibrate with your labels.")
    ap.add_argument("--thresholds", default="0.03,0.05,0.08,0.10,0.15,0.20,0.30",
                    help="extra thresholds recorded as fail_frac_t<thr> columns, for calibration")
    ap.add_argument("--min-area", type=float, default=0.001, help="smallest region kept, as a fraction of the image")
    ap.add_argument("--open", type=int, default=3, help="morphological opening size in pixels (removes specks)")
    ap.add_argument("--max-side", type=int, default=1024, help="downscale so the longest side is at most this (0 = off)")
    ap.add_argument("--frame-fail-area", type=float, default=0.03,
                    help="convenience: frame_fail=1 if failed area fraction >= this (calibrate it with your labels)")
    ap.add_argument("--gt-masks", default="", help="optional fruit masks for the real frames (PNG, non-zero = fruit)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "overlay").mkdir(parents=True, exist_ok=True)
    pairs = cr.pair_files(args.gt, args.render)
    if args.limit:
        pairs = pairs[: args.limit]
    gtm = cr.index_dir(args.gt_masks)
    thrs = sorted({float(t) for t in args.thresholds.split(",") if t.strip()} | {args.thresh})

    frame_rows, region_rows = [], []
    for i, (gp, rp) in enumerate(pairs):
        gt_u8, rd_u8 = cr.load_rgb(gp), cr.load_rgb(rp)
        if gt_u8.shape != rd_u8.shape:
            gt_u8 = cv2.resize(gt_u8, (rd_u8.shape[1], rd_u8.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = rd_u8.shape[:2]
        if args.max_side and max(h, w) > args.max_side:
            s = args.max_side / max(h, w)
            size = (int(w * s), int(h * s))
            gt_u8 = cv2.resize(gt_u8, size, interpolation=cv2.INTER_AREA)
            rd_u8 = cv2.resize(rd_u8, size, interpolation=cv2.INTER_AREA)
        size = (rd_u8.shape[1], rd_u8.shape[0])
        gt, rd = gt_u8.astype(np.float32) / 255.0, rd_u8.astype(np.float32) / 255.0
        e = error_map(gt, rd, args.map, args.blur)
        clean, lab, keep, stats = regions_from(e, args.thresh, args.min_area, args.open)
        gm = cr.load_mask(gtm.get(gp.stem), size) if gtm else None

        areas = [int(stats[k, cv2.CC_STAT_AREA]) for k in keep]
        row = dict(name=gp.name, err_mean=float(e.mean()), err_p95=float(np.percentile(e, 95)),
                   fail_area_frac=float(clean.mean()), n_regions=len(keep),
                   largest_region_frac=(max(areas) / e.size) if areas else 0.0,
                   fruit_fail_frac=float("nan"), fruit_err_mean=float("nan"))
        for t in thrs:
            row[f"fail_frac_t{t:g}"] = float((e > t).mean())
        if gm is not None and gm.any():
            row["fruit_fail_frac"] = float((gm & clean).sum() / gm.sum())  # share of real fruit pixels inside a failed region
            row["fruit_err_mean"] = float(e[gm].mean())
        row["frame_fail"] = int(row["fail_area_frac"] >= args.frame_fail_area)
        frame_rows.append(row)

        for rid, k in enumerate(keep, 1):
            m = lab == k
            region_rows.append(dict(
                name=gp.name, region=rid, x=int(stats[k, cv2.CC_STAT_LEFT]), y=int(stats[k, cv2.CC_STAT_TOP]),
                w=int(stats[k, cv2.CC_STAT_WIDTH]), h=int(stats[k, cv2.CC_STAT_HEIGHT]),
                area_frac=float(m.sum() / e.size), mean_err=float(e[m].mean()), max_err=float(e[m].max()),
                fruit_overlap=float((gm & m).sum() / m.sum()) if gm is not None else float("nan"),
                elongation=elongation(m)))

        if not args.no_overlay:
            panels = []
            for img in (gt_u8, rd_u8):
                p = img.copy()
                cnts, _ = cv2.findContours(clean.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(p, cnts, -1, (255, 40, 40), 2)
                panels.append(p)
            head = np.zeros((26, size[0] * 2, 3), np.uint8)
            cv2.putText(head, f"{gp.name}  regions {len(keep)}  failed area {100 * row['fail_area_frac']:.1f}%"
                              f"   (left: real, right: render; red = failed regions)",
                        (6, 18), cr.FONT, 0.5, (255, 220, 120), 1, cv2.LINE_AA)
            sheet = np.concatenate([head, np.concatenate(panels, axis=1)], axis=0)
            cv2.imwrite(str(out / "overlay" / f"{i:05d}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} frames")

    def write(path, rows):
        with open(path, "w", newline="") as f:
            if not rows:
                f.write("")
                return
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    write(out / "failure_frames.csv", frame_rows)
    write(out / "failure_regions.csv", region_rows)

    ff = np.array([r["fail_area_frac"] for r in frame_rows])
    print(f"\nframes: {len(frame_rows)}   with at least one failed region: {int((ff > 0).sum())}   "
          f"frame_fail (>= {args.frame_fail_area:g} of image): {int(sum(r['frame_fail'] for r in frame_rows))}")
    print("largest failed-area fractions:")
    for r in sorted(frame_rows, key=lambda r: -r["fail_area_frac"])[:8]:
        print(f"  {r['name']:24s} {100 * r['fail_area_frac']:5.1f}%   regions {r['n_regions']}")
    print(f"\nwrote {out}/failure_frames.csv, failure_regions.csv" + ("" if args.no_overlay else ", overlay/"))


if __name__ == "__main__":
    main()
