#!/usr/bin/env python3
"""blur_specular_diagnose.py - is there blur / specular trouble in the data, and does it matter?

Run this BEFORE building any deblur / specular model. It answers three questions with numbers:

  1. Are the TRAINING (ground-truth) images soft?        -> input blur: a deblur model could help.
  2. Is the RENDER softer than the ground truth?         -> model blur (under-reconstruction): a deblur model will NOT help.
  3. Do bright spots (highlights / light sources) carry a disproportionate share of the render error?
                                                          -> specular handling is worth it. If not, skip it.

Per frame it measures
  edge_p99      99th percentile of |Laplacian| of the mean-normalised luminance (edge strength; robust to sensor noise)
  lapvar        variance of the same Laplacian (classic blur metric; noisy in dark frames, so read with edge_p99)
  brightness    mean luminance (sharpness is only comparable between frames with similar brightness)
  hl_frac       fraction of pixels in SMALL saturated blobs  = specular highlight candidates
  big_frac      fraction of pixels in LARGE saturated blobs  = lamps, glare OR white objects such as flower petals
                (size alone cannot tell a lamp from a white petal - look at the panels)
  and, if --render is given:
  psnr, render_sharp_ratio (edge_p99 render / GT), and two error enrichments (share of total error inside the dilated
  zone divided by the zone's share of the area; > 2 means the zone is worse than average):
     hl_error_enrichment   small blobs only  = the real specular-highlight question
     big_error_enrichment  large blobs only  = lamps / petals; high error here is usually edge or geometry trouble,
                                               NOT specular reflection

The black undistortion border is detected and ignored.

Usage
  python blur_specular_diagnose.py --gt <dir/gt> --render <dir/renders> --out <dir>
  (--render is optional; without it you only get questions 1 and the highlight statistics)
Needs numpy and opencv only.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in EXT)


def load_rgb(p, max_w):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"error: cannot read {p}")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    if w > max_w:
        im = cv2.resize(im, (max_w, int(round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32) / 255.0


def valid_rect(img, thr=3 / 255.0):
    """Bounding box of the non-black part (undistortion leaves a black border)."""
    m = img.max(axis=2) > thr
    rows = np.where(m.mean(axis=1) > 0.01)[0]
    cols = np.where(m.mean(axis=0) > 0.01)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, img.shape[0], 0, img.shape[1]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def crop(img, rect):
    y0, y1, x0, x1 = rect
    return img[y0:y1, x0:x1]


def laplacian_stats(img):
    g = img @ LUM
    bright = float(g.mean())
    g = g / (bright + 1e-3)
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3)
    a = np.abs(lap)
    return float(np.percentile(a, 99)), float(lap.var()), bright, a


def bright_blobs(img, hl_v, small_frac, min_area=4):
    """Split saturated pixels into small blobs (highlights) and large blobs (lamps / glare)."""
    mx = img.max(axis=2)
    bright = (mx >= hl_v).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    area_all = img.shape[0] * img.shape[1]
    areas = stats[:, cv2.CC_STAT_AREA]
    small_ids = (areas >= min_area) & (areas <= small_frac * area_all)
    large_ids = areas > small_frac * area_all
    small_ids[0] = False
    large_ids[0] = False
    return small_ids[lab], large_ids[lab], int(small_ids.sum())


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-10 else float(10 * np.log10(1.0 / mse))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / (mad + 1e-9)


def panel(gt, small, large, lapabs, title):
    h, w = gt.shape[:2]
    a = (np.clip(gt, 0, 1) * 255).astype(np.uint8).copy()
    b = a.copy()
    b[small] = (0, 255, 255)
    b[large] = (255, 0, 255)
    heat = np.clip(lapabs / (np.percentile(lapabs, 99.5) + 1e-6), 0, 1)
    c = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    out = np.concatenate([a, b, c], axis=1)
    bar = np.zeros((24, out.shape[1], 3), np.uint8)
    cv2.putText(bar, title + "   | cyan = small bright blob (highlight)  magenta = large bright (lamp / glare / white petal)  right = edge strength",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, out], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--render", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames")
    ap.add_argument("--max-width", type=int, default=1024, help="downscale to this width first (keeps numbers comparable)")
    ap.add_argument("--hl-v", type=float, default=0.92, help="max-channel value that counts as saturated")
    ap.add_argument("--hl-small", type=float, default=0.002,
                    help="blobs up to this fraction of the image are highlights, larger ones are lamps/glare")
    ap.add_argument("--dilate", type=int, default=9, help="grow bright zones by this many pixels before measuring error in them")
    ap.add_argument("--panels", type=int, default=6, help="write this many example panels each for 'most highlights' and 'softest'")
    ap.add_argument("--z-thresh", type=float, default=2.0)
    args = ap.parse_args()

    gts = list_images(args.gt)
    if not gts:
        sys.exit(f"error: no images in {args.gt}")
    rds = {}
    if args.render:
        rds = {p.name: p for p in list_images(args.render)}
        names = [p for p in gts if p.name in rds]
        if not names:
            sys.exit("error: --gt and --render have no file names in common")
        if len(names) != len(gts):
            print(f"note: using {len(names)} of {len(gts)} GT frames that have a render with the same name")
        gts = names
    if args.limit:
        gts = gts[: args.limit]
    out = Path(args.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    k = max(1, args.dilate)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1))

    rows, keep = [], {}
    for i, gp in enumerate(gts):
        gt_full = load_rgb(gp, args.max_width)
        rect = valid_rect(gt_full)
        gt = crop(gt_full, rect)
        edge, lapv, bright, lapabs = laplacian_stats(gt)
        small, large, n_hl = bright_blobs(gt, args.hl_v, args.hl_small)
        row = dict(name=gp.name, brightness=round(bright, 4), edge_p99=round(edge, 4), lapvar=round(lapv, 4),
                   n_highlights=n_hl, hl_frac=round(float(small.mean()), 5), big_frac=round(float(large.mean()), 5),
                   clipped_frac=round(float((gt.max(axis=2) >= args.hl_v).mean()), 5))
        if args.render:
            rd = load_rgb(rds[gp.name], args.max_width)
            if rd.shape != gt_full.shape:
                rd = cv2.resize(rd, (gt_full.shape[1], gt_full.shape[0]), interpolation=cv2.INTER_AREA)
            rd = crop(rd, rect)
            r_edge, _, _, _ = laplacian_stats(rd)
            err = np.abs(gt - rd).mean(axis=2)
            tot = float(err.sum()) + 1e-9
            row.update(psnr=round(psnr(gt, rd), 3), render_sharp_ratio=round(r_edge / (edge + 1e-9), 3),
                       err_all=round(float(err.mean()), 5))
            for tag, m in (("hl", small), ("big", large)):
                zone = cv2.dilate(m.astype(np.uint8), kern).astype(bool)
                a_sh = float(zone.mean())
                if zone.any() and a_sh > 1e-6 and (~zone).any():
                    sh = float(err[zone].sum()) / tot
                    row[f"{tag}_zone_area"] = round(a_sh, 5)
                    row[f"{tag}_err_in"] = round(float(err[zone].mean()), 5)
                    row[f"{tag}_err_out"] = round(float(err[~zone].mean()), 5)
                    row[f"{tag}_error_enrichment"] = round(sh / a_sh, 3)
                    row[f"{tag}_err_share"] = round(sh, 4)
                else:
                    row[f"{tag}_zone_area"] = round(a_sh, 5)
                    row[f"{tag}_err_in"] = row[f"{tag}_err_out"] = row[f"{tag}_error_enrichment"] = float("nan")
                    row[f"{tag}_err_share"] = float("nan")
        rows.append(row)
        keep[gp.name] = (gt, small, large, lapabs)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(gts)}")

    n = len(rows)
    edge = np.array([r["edge_p99"] for r in rows])
    z = robust_z(edge) if n >= 5 else np.zeros(n)
    for r, zz in zip(rows, z):
        r["soft_gt_z"] = round(float(zz), 2)
        r["soft_gt"] = bool(n >= 5 and zz < -args.z_thresh)
    with open(out / "blur_specular_frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # example panels
    by_hl = sorted(rows, key=lambda r: -(r["hl_frac"] + r["big_frac"]))[: args.panels]
    by_soft = sorted(rows, key=lambda r: r["edge_p99"])[: args.panels]
    for tag, sel in (("highlights", by_hl), ("softest", by_soft)):
        for r in sel:
            gt, small, large, lapabs = keep[r["name"]]
            cv2.imwrite(str(out / "panels" / f"{tag}_{Path(r['name']).stem}.jpg"),
                        cv2.cvtColor(panel(gt, small, large, lapabs,
                                           f"{r['name']}  edge={r['edge_p99']:.3f} bright={r['brightness']:.3f} "
                                           f"hl={r['hl_frac']*100:.2f}% big={r['big_frac']*100:.2f}%"), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

    # ---- summary
    def q(key):
        v = np.array([r[key] for r in rows], float)
        return np.nanpercentile(v, [10, 50, 90])
    print("\n=== blur / specular diagnosis ===")
    print(f"frames: {n}   (black undistortion border ignored; images scaled to max width {args.max_width})")
    e10, e50, e90 = q("edge_p99")
    b10, b50, b90 = q("brightness")
    print(f"GT edge strength   p10/p50/p90 = {e10:.3f} / {e50:.3f} / {e90:.3f}   (brightness {b10:.3f} / {b50:.3f} / {b90:.3f})")
    soft = [r["name"] for r in rows if r["soft_gt"]]
    print(f"soft GT frames (robust z < -{args.z_thresh}): {len(soft)}" + (f"  e.g. {soft[:5]}" if soft else ""))
    c_b = spearman(edge, [r["brightness"] for r in rows])
    print(f"Spearman(edge strength, brightness) = {c_b:+.2f}   (strongly positive => 'softness' may just be dark frames)")
    hl = np.array([r["hl_frac"] for r in rows]); gl = np.array([r["big_frac"] for r in rows])
    print(f"small highlights: median {np.median(hl)*100:.3f}% of pixels, max {hl.max()*100:.3f}%;  large bright regions: median {np.median(gl)*100:.3f}%, max {gl.max()*100:.3f}%")
    if args.render:
        ps = np.array([r["psnr"] for r in rows]); rs = np.array([r["render_sharp_ratio"] for r in rows])
        en = np.array([r["hl_error_enrichment"] for r in rows], float)
        eb = np.array([r["big_error_enrichment"] for r in rows], float)
        print(f"render/GT edge ratio  p10/p50/p90 = {np.nanpercentile(rs,10):.2f} / {np.nanmedian(rs):.2f} / {np.nanpercentile(rs,90):.2f}")
        sh_hl = np.array([r["hl_err_share"] for r in rows], float)
        sh_bg = np.array([r["big_err_share"] for r in rows], float)
        print(f"error enrichment (share of error / share of area):  small highlights median {np.nanmedian(en):.2f}   large bright regions median {np.nanmedian(eb):.2f}")
        print(f"share of ALL error inside the zones:  small highlights median {100*np.nanmedian(sh_hl):.1f}%   large bright regions median {100*np.nanmedian(sh_bg):.1f}%")
        print("  (enrichment says 'worse than average'; the share says 'how much there is to gain'. Both matter.)")
        print(f"Spearman(PSNR, GT edge strength) = {spearman(ps, edge):+.2f}   Spearman(PSNR, highlight area) = {spearman(ps, hl + gl):+.2f}")
        print("\nHow to read it (hints, not verdicts):")
        med_ratio = float(np.nanmedian(rs)); med_en = float(np.nanmedian(en))
        if med_ratio < 0.7:
            print(f"  - Renders are clearly softer than the GT (ratio {med_ratio:.2f}): MODEL blur / under-reconstruction.")
            print("    A deblur model will not fix this; look at coverage, densification, needle/dilation Gaussians.")
        else:
            print(f"  - Renders are about as sharp as the GT (ratio {med_ratio:.2f}): no general model blur at this scale.")
        if len(soft) >= max(2, 0.1 * n):
            print(f"  - {len(soft)} GT frames ({100*len(soft)/n:.0f}%) are soft: INPUT blur is plausible; look at them and decide.")
        else:
            print("  - Few GT frames are soft: an input-deblur model has little to learn here.")
        if med_en > 2.0:
            print(f"  - Small highlights hold {med_en:.1f}x their share of the error: specular handling is worth trying (mask them out of the loss first).")
        else:
            print(f"  - Small highlights are not an error hotspot (x{med_en:.1f}): specular modelling is unlikely to be the best use of time.")
        med_eb = float(np.nanmedian(eb))
        if med_eb > 2.0:
            print(f"  - Large bright regions hold {med_eb:.1f}x their share of the error: lamps/petals have high-contrast edges;")
            print("    that is often geometry / thin-structure error rather than reflection. Check the panels before blaming specular light.")
    print("  - Caution: PSNR/error here is on TRAINING frames only; use held-out frames before concluding anything general.")
    print(f"\nwrote {out/'blur_specular_frames.csv'} and example panels in {out/'panels'}")


if __name__ == "__main__":
    main()
