#!/usr/bin/env python3
"""triptych.py - one picture per frame: GT | render | error map | sharpness of the render.

Same frames as compare_variants' montage (the ones where the variants differ most; with a single variant, the
lowest-PSNR frames). One row per variant, so you can read across rows to compare them.

  python triptych.py --gt .../gt --variant baseline=.../renders --variant dens=.../renders --out OUT [--n 6]
  python triptych.py ... --frames 00003 00011      # choose frames yourself (file name stems)

Columns
  GT        ground truth
  render    what the model produced
  error     |render - GT| (inferno; bright = large error; same scale in every row)
  sharp     edge strength of the RENDER (inferno), scaled by the GT's own 99.5th percentile in that frame, so
            'as bright as the GT would be' = same sharpness. The label gives render/GT sharpness ratio (1.0 = as sharp,
            < 0.8 = clearly softer than the ground truth).
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from blur_specular_diagnose import list_images, load_rgb, valid_rect, crop, laplacian_stats, psnr


def heat(x, hi):
    h = cv2.applyColorMap((np.clip(x / (hi + 1e-9), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(h, cv2.COLOR_BGR2RGB)


def label(t, text):
    cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--variant", action="append", required=True, help="name=render_dir (repeat)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", nargs="*", default=None, help="file name stems to draw instead of auto-picking")
    ap.add_argument("--max-width", type=int, default=700, help="width of each tile")
    ap.add_argument("--err-scale", type=float, default=0.25)
    a = ap.parse_args()

    var = {}
    for v in a.variant:
        if "=" not in v:
            raise SystemExit("--variant needs name=dir")
        k, d = v.split("=", 1)
        var[k] = {p.stem: p for p in list_images(d)}
    gts = {p.stem: p for p in list_images(a.gt)}
    stems = [s for s in gts if all(s in d for d in var.values())]
    if not stems:
        raise SystemExit("no frame names shared by --gt and all variants")

    if a.frames:
        miss = [s for s in a.frames if s not in stems]
        if miss:
            raise SystemExit(f"frames not found: {miss}; example names: {stems[:3]}")
        pick = a.frames
    else:
        score = {}
        for s in stems:
            gt = load_rgb(gts[s], a.max_width)
            ps = []
            for d in var.values():
                r = load_rgb(d[s], a.max_width)
                if r.shape != gt.shape:
                    r = cv2.resize(r, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
                rect = valid_rect(gt)
                ps.append(psnr(crop(gt, rect), crop(r, rect)))
            score[s] = (max(ps) - min(ps)) if len(ps) > 1 else -ps[0]
        pick = sorted(stems, key=lambda s: -score[s])[: a.n]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in pick:
        gt = load_rgb(gts[s], a.max_width)
        rect = valid_rect(gt)
        gtc = crop(gt, rect)
        _, _, _, gt_lap = laplacian_stats(gtc)
        hi = float(np.percentile(gt_lap, 99.5))
        rows = []
        for name, d in var.items():
            r = load_rgb(d[s], a.max_width)
            if r.shape != gt.shape:
                r = cv2.resize(r, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            rc = crop(r, rect)
            err = np.abs(rc - gtc).mean(axis=2)
            e99, _, _, r_lap = laplacian_stats(rc)
            g99 = laplacian_stats(gtc)[0]
            ratio = e99 / (g99 + 1e-9)
            t = [(np.clip(x, 0, 1) * 255).astype(np.uint8).copy() for x in (gtc, rc)]
            t += [heat(err, a.err_scale), heat(r_lap, hi)]
            label(t[0], "GT" if len(rows) == 0 else "GT")
            label(t[1], f"{name} render  PSNR {psnr(gtc, rc):.1f}")
            label(t[2], "error")
            label(t[3], f"render sharpness  {ratio:.2f} x GT")
            rows.append(np.concatenate(t, axis=1))
        img = np.concatenate(rows, axis=0)
        cv2.imwrite(str(out / f"{s}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {len(pick)} images to {out}: {', '.join(pick)}")


if __name__ == "__main__":
    main()
