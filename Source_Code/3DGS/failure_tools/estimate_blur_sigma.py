import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blur_specular_diagnose as bs  # noqa: E402


def blur(img, s):
    return img if s < 1e-3 else cv2.GaussianBlur(img, (0, 0), s, borderType=cv2.BORDER_REPLICATE)


def best_sigma(gt, rd, max_sigma, step=0.1):
    """Grid + refinement search. Brightness mismatch is removed with a per-patch gain before comparing."""
    def err(s):
        b = blur(gt, s)
        g = float((b * rd).sum() / ((b * b).sum() + 1e-9))      # least-squares gain
        g = min(max(g, 0.5), 2.0)
        return float(np.mean((g * b - rd) ** 2))
    grid = np.arange(0.0, max_sigma + 1e-6, step)
    errs = np.array([err(s) for s in grid])
    i = int(errs.argmin())
    return float(grid[i]), errs[i], errs[0]


def wiener(img, sigma, k=0.01):
    """Wiener deconvolution with a Gaussian PSF, per channel (frequency domain)."""
    if sigma < 0.3:
        return img
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    y = np.minimum(y, h - y); x = np.minimum(x, w - x)
    psf = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)); psf /= psf.sum()
    H = np.fft.fft2(psf)
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        G = np.fft.fft2(img[..., c])
        out[..., c] = np.real(np.fft.ifft2(G * np.conj(H) / (np.abs(H) ** 2 + k)))
    return np.clip(out, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--render", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tiles", type=int, default=4, help="tiles per side for the local sigma map")
    ap.add_argument("--max-sigma", type=float, default=6.0)
    ap.add_argument("--max-width", type=int, default=1024)
    ap.add_argument("--wiener-k", type=float, default=0.01)
    ap.add_argument("--save-visuals", action="store_true", help="Save visual comparison panels for top blurred frames")
    args = ap.parse_args()

    rds = {p.name: p for p in bs.list_images(args.render)}
    gts = [p for p in bs.list_images(args.gt) if p.name in rds]
    if not gts:
        sys.exit("error: no frame names in common between --gt and --render")
    if args.limit:
        gts = gts[: args.limit]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, tile_rows = [], []

    # Store processed image visual data if requested
    visual_cache = {}

    for gp in gts:
        gt_full = bs.load_rgb(gp, args.max_width)
        rect = bs.valid_rect(gt_full)
        gt = bs.crop(gt_full, rect)
        rd = bs.load_rgb(rds[gp.name], args.max_width)
        if rd.shape != gt_full.shape:
            rd = cv2.resize(rd, (gt_full.shape[1], gt_full.shape[0]), interpolation=cv2.INTER_AREA)
        rd = bs.crop(rd, rect)
        s, e_best, e0 = best_sigma(gt, rd, args.max_sigma)
        p0, p1 = bs.psnr(gt, rd), bs.psnr(blur(gt, s), rd)
        dbl = wiener(rd, s, args.wiener_k)

        row = dict(name=gp.name, sigma=round(s, 2), psnr_gt_vs_render=round(p0, 2), psnr_blurgt_vs_render=round(p1, 2),
                   gain_db=round(p1 - p0, 2), resid_mse=round(e_best, 6), deblur_db=round(bs.psnr(dbl, gt) - p0, 2))
        rows.append(row)

        if args.save_visuals:
            # Stash the cropped images and blurred result to save the top blurred ones later
            visual_cache[gp.name] = (gt, rd, s)

        h, w = gt.shape[:2]; T = args.tiles
        smap = np.zeros((T, T), np.float32)
        for i in range(T):
            for j in range(T):
                ys, ye, xs, xe = i * h // T, (i + 1) * h // T, j * w // T, (j + 1) * w // T
                smap[i, j] = best_sigma(gt[ys:ye, xs:xe], rd[ys:ye, xs:xe], args.max_sigma, step=0.2)[0]
        tile_rows.append(smap)

    with open(out / "blur_sigma.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Visual Output Processing (saved directly into `out` alongside blur_sigma.csv)
    if args.save_visuals and visual_cache:
        top_blurred = sorted(rows, key=lambda r: r["sigma"], reverse=True)[:5]

        for r in top_blurred:
            name = r["name"]
            gt, rd, s = visual_cache[name]

            gt_bgr = cv2.cvtColor((gt * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            rd_bgr = cv2.cvtColor((rd * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            blurred_gt = cv2.cvtColor((blur(gt, s) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            diff = cv2.applyColorMap(np.clip(np.abs(gt - rd).mean(axis=2) * 4 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)

            panel = np.hstack([gt_bgr, rd_bgr, blurred_gt, diff])
            cv2.putText(panel, f"GT | Render | Blurred GT (s={s:.1f}px) | Diff Heatmap (x4) - {name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imwrite(str(out / f"blur_{s:.2f}px_{name}"), panel)
        print(f"saved 5 comparison panel images to: {out}")

    sig = np.array([r["sigma"] for r in rows]); gain = np.array([r["gain_db"] for r in rows]); dd = np.array([r["deblur_db"] for r in rows])
    tm = np.mean(tile_rows, axis=0)
    print("\n=== is the render a Gaussian-blurred version of the photo? ===")
    print(f"frames {len(rows)}   sigma p10/p50/p90 = {np.percentile(sig,10):.2f} / {np.median(sig):.2f} / {np.percentile(sig,90):.2f} px")
    print(f"gain from blurring the GT: median {np.median(gain):+.2f} dB   |   Wiener deblur of the render: median {np.median(dd):+.2f} dB")
    print(f"mean sigma per tile ({args.tiles}x{args.tiles}, top-left first):")
    for row in tm:
        print("   " + "  ".join(f"{v:4.1f}" for v in row))
    if np.median(sig) < 0.5:
        print("-> median sigma < 0.5 px: the render is about as sharp as the photo; nothing to deblur at this scale.")
    elif np.median(dd) <= 0:
        print("-> deconvolution did not help: do not post-sharpen. The softness is not a clean Gaussian, or noise dominates.")
    else:
        print("-> deblurring helped on average; still check the images, and prefer fixing it in training.")
    if tm.max() > 2 * max(tm.min(), 0.1):
        print("-> sigma varies a lot across the frame: the softness is local (under-observed regions), not a global lens blur.")
    print(f"\nwrote {out/'blur_sigma.csv'}")


if __name__ == "__main__":
    main()