#!/usr/bin/env python3
"""compare_renders.py - compare real (ground-truth) frames with 3DGS renders.

What it does, for every frame pair:
  * PSNR, SSIM and (optionally) LPIPS
  * optional fruit-mask checks: IoU, recall, precision, and PSNR/MAE inside the fruit
  * capture-side statistics of the real frame (brightness, sharpness, brightness jump
    from the previous frame) so you can see whether bad frames are also blurry/dark/flickery
  * a side-by-side image  [ground truth | render | error map]  per frame, plus an mp4 video
  * a CSV with one row per frame, a plot of the metrics against frame index,
    and a list of flagged frames (robust outliers within each split)

Typical use with the original 3DGS code base (graphdeco-inria/gaussian-splatting):
    python train.py -s <scene> -m <model_dir> --eval      # holds out every 8th image
    python render.py -m <model_dir>                       # writes train/ and test/ renders + gt
    python compare_renders.py --gt  <model_dir>/train/ours_30000/gt \
                              --render <model_dir>/train/ours_30000/renders \
                              --out  report_train --split-label train
    python compare_renders.py --gt  <model_dir>/test/ours_30000/gt \
                              --render <model_dir>/test/ours_30000/renders \
                              --out  report_test --split-label test

Any other code base works too, as long as you can save the renders and the matching real
frames as image files (same file names, or the same number of files in the same order).

Fruit masks (optional): run your SAM prompt on the real frames and on the renders, save the
masks as PNG (non-zero = fruit) with the same file stems as the images, then pass
--gt-masks and --render-masks.

Dependencies: numpy, opencv-python, scikit-image, matplotlib. Optional: torch + lpips (LPIPS),
imageio + imageio-ffmpeg (H.264 video; otherwise falls back to OpenCV mp4v).
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------- file handling
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_images(d):
    d = Path(d)
    if not d.is_dir():
        sys.exit(f"error: {d} is not a folder")
    files = [p for p in d.iterdir() if p.suffix.lower() in IMG_EXT]
    return sorted(files, key=lambda p: natural_key(p.name))


def pair_files(gt_dir, rd_dir):
    gt, rd = list_images(gt_dir), list_images(rd_dir)
    if not gt or not rd:
        sys.exit("error: no images found in one of the folders")
    rd_by = {p.stem: p for p in rd}
    pairs = [(g, rd_by[g.stem]) for g in gt if g.stem in rd_by]
    if pairs:
        if len(pairs) < min(len(gt), len(rd)):
            print(f"warning: {len(gt)} GT files, {len(rd)} renders, but only {len(pairs)} share a file name; "
                  f"using those {len(pairs)}.")
        return pairs
    if len(gt) == len(rd):
        print("warning: no file names match; pairing by sorted order. Check that this is correct!")
        return list(zip(gt, rd))
    sys.exit(f"error: no matching file names and different counts ({len(gt)} GT vs {len(rd)} renders)")


def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"error: cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def index_dir(d):
    return {p.stem: p for p in list_images(d)} if d else {}


def load_mask(path, size):
    if path is None:
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if (m.shape[1], m.shape[0]) != size:
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    return m > 0


# ----------------------------------------------------------------------------- metrics
def psnr(a, b, mask=None):
    d = (a - b) ** 2
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        mse = float(d[mask].mean())
    else:
        mse = float(d.mean())
    return 99.0 if mse <= 1e-10 else float(-10.0 * np.log10(mse))


def ssim(a, b):
    from skimage.metrics import structural_similarity
    # Gaussian window 11x11, sigma 1.5: the usual definition used in NeRF/3DGS papers
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0, win_size=11,
                                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


class Lpips:
    def __init__(self, enabled):
        self.fn = None
        if not enabled:
            return
        try:
            import torch
            import lpips
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.fn = lpips.LPIPS(net="vgg").to(self.dev).eval()  # same backbone as 3DGS metrics.py
        except Exception as e:  # noqa: BLE001
            print(f"note: LPIPS disabled ({type(e).__name__}: {e})")
            self.fn = None

    def __call__(self, a, b):
        if self.fn is None:
            return float("nan")
        t = lambda x: self.torch.from_numpy(x).permute(2, 0, 1)[None].float().to(self.dev) * 2 - 1  # noqa: E731
        with self.torch.no_grad():
            return float(self.fn(t(a), t(b)).item())


def mask_stats(gm, rm):
    inter = float((gm & rm).sum())
    union = float((gm | rm).sum())
    g, r = float(gm.sum()), float(rm.sum())
    nan = float("nan")
    return (inter / union if union > 0 else nan,   # IoU
            inter / g if g > 0 else nan,           # recall: how much real fruit survives in the render
            inter / r if r > 0 else nan)           # precision: how much rendered "fruit" is real


def robust_z(x):
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    z = np.zeros_like(x)
    if ok.sum() < 3:
        return z
    med = np.median(x[ok])
    mad = np.median(np.abs(x[ok] - med)) * 1.4826
    if mad < 1e-9:
        mad = x[ok].std() if x[ok].std() > 1e-9 else 1.0
    z[ok] = (x[ok] - med) / mad
    return z


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5:
        return float("nan")
    ra, rb = a[ok].argsort().argsort(), b[ok].argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- drawing / video
def make_panel(gt, rd, err_max, line2, max_width):
    h, w = gt.shape[:2]
    scale = min(1.0, max_width / (3.0 * w))
    nw, nh = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
    err = np.abs(gt.astype(np.float32) - rd.astype(np.float32)).mean(axis=2) / 255.0
    vis = (np.clip(err / err_max, 0, 1) * 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    parts = [cv2.resize(x, (nw, nh), interpolation=cv2.INTER_AREA) for x in (gt, rd, vis)]
    body = np.concatenate(parts, axis=1)
    head = np.zeros((44, body.shape[1], 3), np.uint8)
    for k, lab in enumerate(("ground truth", "render", f"abs error (dark = 0, bright = {err_max:g}+)")):
        cv2.putText(head, lab, (k * nw + 8, 18), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(head, line2, (8, 38), FONT, 0.55, (255, 220, 120), 1, cv2.LINE_AA)
    return np.concatenate([head, body], axis=0)


class VideoOut:
    """Write H.264 through imageio-ffmpeg if available, otherwise OpenCV mp4v."""

    def __init__(self, path, fps):
        self.path, self.fps, self.w, self.kind = str(path), fps, None, None

    def _open_cv(self, rgb):
        h, w = rgb.shape[:2]
        self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.kind = "cv2"

    def write(self, rgb):
        if self.w is None:
            try:
                import imageio.v2 as iio
                self.w = iio.get_writer(self.path, fps=self.fps, codec="libx264", quality=8,
                                        macro_block_size=2, pixelformat="yuv420p")
                self.kind = "imageio"
                self.w.append_data(rgb)
                return
            except Exception:  # noqa: BLE001
                self.w = None
                self._open_cv(rgb)
        if self.kind == "imageio":
            self.w.append_data(rgb)
        else:
            self.w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.w is not None:
            self.w.close() if self.kind == "imageio" else self.w.release()


# ----------------------------------------------------------------------------- plotting
def make_plot(rows, path, z_thresh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("psnr", "PSNR (dB), higher = better"), ("ssim", "SSIM, higher = better")]
    if any(not np.isnan(r["lpips"]) for r in rows):
        panels.append(("lpips", "LPIPS, lower = better"))
    if any(not np.isnan(r["fruit_iou"]) for r in rows):
        panels.append(("fruit_iou", "Fruit mask IoU, higher = better"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.6 * len(panels)), sharex=True, squeeze=False)
    colors = {"train": "tab:blue", "test": "tab:orange", "all": "tab:blue"}
    x = np.array([r["idx"] for r in rows])
    for ax, (key, label) in zip(axes[:, 0], panels):
        y = np.array([r[key] for r in rows], float)
        ax.plot(x, y, lw=0.7, color="0.65")
        for sp in sorted({r["split"] for r in rows}):
            sel = np.array([r["split"] == sp for r in rows])
            ax.scatter(x[sel], y[sel], s=14, color=colors.get(sp, "tab:green"), label=sp, zorder=3)
        fl = np.array([r["flag"] == "FLAG" for r in rows])
        if fl.any():
            ax.scatter(x[fl], y[fl], s=60, marker="x", color="red", label=f"flagged (|z|>{z_thresh:g})", zorder=4)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, ncol=4, loc="lower left")
    axes[-1, 0].set_xlabel("frame index (order along the trajectory)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="folder with the real (ground-truth) frames")
    ap.add_argument("--render", required=True, help="folder with the 3DGS renders of the same camera poses")
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--split-label", default="", help="label every frame, e.g. train or test")
    ap.add_argument("--test-every", type=int, default=0,
                    help="if the folder holds ALL frames in order, mark every Nth (idx %% N == 0) as test, as 3DGS --eval does")
    ap.add_argument("--gt-masks", default="", help="folder of fruit masks for the real frames (PNG, non-zero = fruit)")
    ap.add_argument("--render-masks", default="", help="folder of fruit masks for the renders")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs torch + lpips)")
    ap.add_argument("--err-max", type=float, default=0.25, help="abs error value shown as brightest in the error map")
    ap.add_argument("--z-thresh", type=float, default=2.0, help="flag frames whose robust z-score is beyond this")
    ap.add_argument("--worst", type=int, default=10, help="copy this many worst frames to <out>/worst")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-width", type=int, default=1800, help="max width of one side-by-side image")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N frames (quick test)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--blind", action="store_true",
                    help="leave the metric numbers off the side-by-side images, so you can label frames by eye "
                         "without being influenced by the scores (use before calibrate_thresholds.py)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "sidebyside").mkdir(parents=True, exist_ok=True)
    pairs = pair_files(args.gt, args.render)
    if args.limit:
        pairs = pairs[: args.limit]
    gt_masks, rd_masks = index_dir(args.gt_masks), index_dir(args.render_masks)
    use_masks = bool(gt_masks and rd_masks)
    if (args.gt_masks or args.render_masks) and not use_masks:
        print("warning: need both --gt-masks and --render-masks (and non-empty folders); skipping mask metrics")
    lp = Lpips(args.lpips)
    video = None if args.no_video else VideoOut(out / "sidebyside.mp4", args.fps)

    rows, prev_bright, warned = [], None, False
    for i, (gp, rp) in enumerate(pairs):
        rd_u8, gt_u8 = load_rgb(rp), load_rgb(gp)
        if gt_u8.shape != rd_u8.shape:
            if not warned:
                print(f"note: GT is {gt_u8.shape[1]}x{gt_u8.shape[0]}, render is {rd_u8.shape[1]}x{rd_u8.shape[0]}; "
                      "resizing the GT to the render size.")
                warned = True
            gt_u8 = cv2.resize(gt_u8, (rd_u8.shape[1], rd_u8.shape[0]), interpolation=cv2.INTER_AREA)
        gt, rd = gt_u8.astype(np.float32) / 255.0, rd_u8.astype(np.float32) / 255.0
        size = (rd_u8.shape[1], rd_u8.shape[0])

        gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY)
        bright = float(gray.mean() / 255.0)
        row = dict(idx=i, name=gp.name, render=rp.name,
                   split=args.split_label or (("test" if i % args.test_every == 0 else "train") if args.test_every > 0 else "all"),
                   psnr=psnr(gt, rd), ssim=ssim(gt, rd), lpips=lp(gt, rd),
                   fruit_iou=float("nan"), fruit_recall=float("nan"), fruit_precision=float("nan"),
                   fruit_psnr=float("nan"), fruit_mae=float("nan"),
                   gt_brightness=bright,
                   gt_brightness_jump=abs(bright - prev_bright) if prev_bright is not None else 0.0,
                   gt_sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                   flag="", psnr_z=0.0)
        prev_bright = bright
        if use_masks:
            gm = load_mask(gt_masks.get(gp.stem), size)
            rm = load_mask(rd_masks.get(rp.stem), size)
            if gm is not None and rm is not None:
                row["fruit_iou"], row["fruit_recall"], row["fruit_precision"] = mask_stats(gm, rm)
                row["fruit_psnr"] = psnr(gt, rd, gm)
                row["fruit_mae"] = float(np.abs(gt - rd)[gm].mean()) if gm.any() else float("nan")
        line2 = f"frame {i} [{row['split']}] {gp.name}"
        if not args.blind:
            line2 += f"   PSNR {row['psnr']:.2f}  SSIM {row['ssim']:.3f}"
            if not np.isnan(row["lpips"]):
                line2 += f"  LPIPS {row['lpips']:.3f}"
            if not np.isnan(row["fruit_iou"]):
                line2 += f"  fruitIoU {row['fruit_iou']:.2f}"
        panel = make_panel(gt_u8, rd_u8, args.err_max, line2, args.max_width)
        cv2.imwrite(str(out / "sidebyside" / f"{i:05d}.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if video:
            video.write(panel)
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} frames")
    if video:
        video.close()

    # ---- flag outliers within each split (test frames are normally worse than train frames)
    for sp in {r["split"] for r in rows}:
        idxs = [k for k, r in enumerate(rows) if r["split"] == sp]
        z = robust_z([rows[k]["psnr"] for k in idxs])
        zl = robust_z([rows[k]["lpips"] for k in idxs]) if not np.isnan(rows[idxs[0]]["lpips"]) else np.zeros(len(idxs))
        for k, zk, zlk in zip(idxs, z, zl):
            rows[k]["psnr_z"] = float(zk)
            if len(idxs) >= 5 and (zk < -args.z_thresh or zlk > args.z_thresh):
                rows[k]["flag"] = "FLAG"

    # ---- write outputs
    cols = list(rows[0].keys())
    with open(out / "per_frame_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    make_plot(rows, out / "per_frame_metrics.png", args.z_thresh)

    worst = sorted(rows, key=lambda r: r["psnr_z"])[: args.worst]
    (out / "worst").mkdir(exist_ok=True)
    for rank, r in enumerate(worst, 1):
        shutil.copy(out / "sidebyside" / f"{r['idx']:05d}.jpg",
                    out / "worst" / f"{rank:02d}_frame{r['idx']:05d}_psnr{r['psnr']:.1f}.jpg")

    # ---- console summary
    def mean(rs, k):
        v = np.array([r[k] for r in rs], float)
        return float(np.nanmean(v)) if (~np.isnan(v)).any() else float("nan")

    print("\nsplit      n    PSNR   SSIM   LPIPS  fruitIoU  fruitRecall  fruitPrecision")
    for sp in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == sp]
        print(f"{sp:8s} {len(rs):4d}  {mean(rs, 'psnr'):6.2f} {mean(rs, 'ssim'):6.3f} {mean(rs, 'lpips'):7.3f} "
              f"{mean(rs, 'fruit_iou'):8.3f} {mean(rs, 'fruit_recall'):11.3f} {mean(rs, 'fruit_precision'):14.3f}")
    print(f"\nflagged frames: {[r['idx'] for r in rows if r['flag']] or 'none'}")
    print("worst frames (by within-split PSNR z-score):")
    for r in worst:
        print(f"  frame {r['idx']:5d} [{r['split']}] {r['name']}  PSNR {r['psnr']:.2f}  z {r['psnr_z']:.1f}")
    z_all = [r["psnr_z"] for r in rows]
    print("\nrough Spearman correlation of PSNR z-score with capture statistics (hints only, not proof):")
    for k, label in (("gt_brightness", "brightness"), ("gt_brightness_jump", "brightness jump vs previous frame"),
                     ("gt_sharpness", "sharpness (variance of Laplacian)")):
        print(f"  {label:36s} {spearman(z_all, [r[k] for r in rows]):+.2f}")
    print(f"\nwrote {out}/ : per_frame_metrics.csv, per_frame_metrics.png, sidebyside/, worst/"
          + ("" if args.no_video else ", sidebyside.mp4"))


if __name__ == "__main__":
    main()
