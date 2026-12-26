#!/usr/bin/env python3
"""before_after.py - unified visual & quantitative evaluation of 3DGS failure-mitigation methods.

Compares baseline renders (--a) and modified/method renders (--b) against ground truth (--gt)
and writes a 3x4 diagnostic figure per top-changed frame plus a per-frame metrics CSV
(before_after.csv):

  Row 1 (RGB & Edit Delta):
    [ground truth | original (PSNR) | modified (PSNR, dPSNR) | difference x6 (|mod-orig|)]
  Row 2 (Brightness Mask Detection & Targeting):
    [GT brightness mask | original brightness mask | modified brightness mask | GT bright vs edited]
  Row 3 (Error Masks vs GT & Change Evaluation):
    [GT bright contour + edited region | original error vs GT x6 | modified error vs GT x6 | error change (orig - mod)]

When --gt is omitted, falls back to a 2x3 layout without GT-dependent error panels.

Usage:
  python before_after.py --a RENDERS_ORIG --b RENDERS_NEW --gt GT_DIR --out OUT [--label-b edit_sh] [--n 6]
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from blur_specular_diagnose import bright_blobs, list_images, load_rgb, psnr

LUM = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def label_panel(im: np.ndarray, text: str, color=(255, 255, 110)) -> np.ndarray:
    """Draw a semi-transparent top bar with crisp text on an RGB uint8 image."""
    out = im.copy()
    h, w = out.shape[:2]
    scale = max(0.38, min(0.62, w / 950.0))
    thickness = 1
    bar_h = max(22, int(round(32 * scale)) + 8)
    out[:bar_h] = (out[:bar_h].astype(np.float32) * 0.35).astype(np.uint8)
    y_text = int(round(bar_h * 0.72))
    cv2.putText(out, text, (6, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(out, text, (6, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return out


def render_inferno(val: np.ndarray, scale: float) -> np.ndarray:
    u8 = np.clip(val * scale * 255.0, 0.0, 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def render_bright_mask(img: np.ndarray, valid: np.ndarray, hl_v: float, hl_small: float) -> np.ndarray:
    """Overlay detected brightness mask on dimmed RGB: cyan = small specular, magenta = large bright."""
    base = (to_u8(img).astype(np.float32) * 0.50).astype(np.uint8)
    small, large, _ = bright_blobs(img, hl_v, hl_small)
    bright_all = (img.max(axis=2) >= hl_v) & valid
    small_v = (small | (bright_all & ~large)) & valid
    large_v = large & valid
    base[small_v] = (0, 255, 255)
    base[large_v] = (255, 0, 255)
    base[~valid] = 0
    return base


def render_overlap_eval(
    gt_bright: np.ndarray,
    edit_mask: np.ndarray,
    valid: np.ndarray,
    gt_img: np.ndarray,
) -> np.ndarray:
    """Evaluate edit targeting against GT brightness mask:
    Green = TP (bright & edited), Red = FN (bright & unedited), Blue = FP (non-bright & edited).
    """
    gray = np.clip(gt_img @ LUM, 0.0, 1.0)
    bg = np.repeat((gray * 75.0).astype(np.uint8)[:, :, None], 3, axis=2)
    tp = gt_bright & edit_mask & valid
    fn = gt_bright & (~edit_mask) & valid
    fp = (~gt_bright) & edit_mask & valid
    bg[fp] = (60, 150, 255)
    bg[fn] = (245, 65, 65)
    bg[tp] = (45, 235, 90)
    bg[~valid] = 0
    return bg


def render_gt_contour_and_edit(
    gt_img: np.ndarray,
    gt_bright: np.ndarray,
    edit_mask: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Show edited region (amber fill) overlaid on dimmed GT with cyan GT-brightness-mask contour."""
    vis = (to_u8(gt_img).astype(np.float32) * 0.48).astype(np.uint8)
    ed = edit_mask & valid
    if ed.any():
        amber = np.array([255.0, 185.0, 25.0], dtype=np.float32)
        vis[ed] = np.clip(vis[ed].astype(np.float32) * 0.35 + amber * 0.65, 0, 255).astype(np.uint8)
    mask_u8 = (gt_bright & valid).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)
    vis[~valid] = 0
    return vis


def render_error_delta(
    err_orig: np.ndarray,
    err_mod: np.ndarray,
    valid: np.ndarray,
    amp: float,
) -> np.ndarray:
    """Diverging map of (orig_err - mod_err): Green = closer to GT (improved), Red = further from GT."""
    h, w = err_orig.shape
    out = np.full((h, w, 3), (18, 18, 22), dtype=np.uint8)
    diff = (err_orig - err_mod) * valid.astype(np.float32)
    pos = np.clip(diff * amp, 0.0, 1.0)
    neg = np.clip(-diff * amp, 0.0, 1.0)
    out[:, :, 0] = np.clip(18.0 + 237.0 * neg, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(18.0 + 237.0 * pos, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(22.0 + 70.0 * pos + 25.0 * neg, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def assemble_grid(rows_of_panels, footer_lines, sep: int = 3) -> np.ndarray:
    sep_col = np.full((rows_of_panels[0][0].shape[0], sep, 3), (50, 50, 56), dtype=np.uint8)
    rendered_rows = []
    for row in rows_of_panels:
        parts = []
        for idx, p in enumerate(row):
            if idx > 0:
                parts.append(sep_col)
            parts.append(p)
        rendered_rows.append(np.concatenate(parts, axis=1))
    total_w = rendered_rows[0].shape[1]
    sep_row = np.full((sep, total_w, 3), (50, 50, 56), dtype=np.uint8)
    grid_parts = []
    for idx, r in enumerate(rendered_rows):
        if idx > 0:
            grid_parts.append(sep_row)
        grid_parts.append(r)
    grid = np.concatenate(grid_parts, axis=0)

    if footer_lines:
        line_h = 26
        footer = np.full((len(footer_lines) * line_h + 14, total_w, 3), (22, 22, 26), dtype=np.uint8)
        scale = max(0.45, min(0.66, total_w / 2200.0))
        for i, line in enumerate(footer_lines):
            y = 22 + i * line_h
            cv2.putText(footer, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (225, 230, 235), 1, cv2.LINE_AA)
        grid = np.concatenate([grid, sep_row, footer], axis=0)
    return grid


def fmt_opt(val, fmt: str = ".3f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="renders of the original / baseline model")
    ap.add_argument("--b", required=True, help="renders of the modified / method model")
    ap.add_argument("--gt", default=None, help="ground-truth dir (enables full 3x4 mask & GT error grid)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-b", default="modified", help="method name shown in Row 1 Col 3 label")
    ap.add_argument("--n", type=int, default=6, help="number of top-changed frames to render (ignored if --all-frames)")
    ap.add_argument("--all-frames", action="store_true", help="write visual panels for every shared frame")
    ap.add_argument("--max-width", type=int, default=800)
    ap.add_argument("--hl-v", type=float, default=0.92, help="max(R,G,B) >= this counts as bright / blown out")
    ap.add_argument("--hl-small", type=float, default=0.002, help="max area fraction for small specular highlight blobs")
    ap.add_argument("--white", type=float, default=0.8, help="min(R,G,B) >= this counts as washed to white")
    ap.add_argument("--edit-thr", type=float, default=8.0 / 255.0, help="mean |mod - orig| threshold for edited region")
    ap.add_argument("--amp", type=float, default=6.0, help="amplification factor for difference & error heatmaps")
    a = ap.parse_args()

    A = {p.stem: p for p in list_images(a.a)}
    B = {p.stem: p for p in list_images(a.b)}
    G = {p.stem: p for p in list_images(a.gt)} if a.gt else {}
    stems = [s for s in A if s in B]
    if not stems:
        raise SystemExit("no common frame names")

    rows = []
    cache = {}
    for s in stems:
        x = load_rgb(A[s], a.max_width)
        y = load_rgb(B[s], a.max_width)
        if y.shape != x.shape:
            y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)

        g = None
        if s in G:
            g = load_rgb(G[s], a.max_width)
            if g.shape != x.shape:
                g = cv2.resize(g, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
            valid = g.max(axis=2) > (3.0 / 255.0)
            if not valid.any():
                valid = np.ones(x.shape[:2], dtype=bool)
        else:
            valid = np.ones(x.shape[:2], dtype=bool)

        d = np.abs(x - y).mean(axis=2)
        edit_mask = (d > a.edit_thr) & valid
        bl_a = (x.max(axis=2) >= a.hl_v) & valid
        bl_b = (y.max(axis=2) >= a.hl_v) & valid
        wh_a = (x.min(axis=2) >= a.white) & valid
        wh_b = (y.min(axis=2) >= a.white) & valid
        ya = (x @ LUM)[valid]
        yb = (y @ LUM)[valid]
        n_valid = max(int(valid.sum()), 1)

        r = dict(
            frame=s,
            mean_change=float(d[valid].mean()),
            changed_px=float(edit_mask.sum() / n_valid),
            blown_before=float(bl_a.sum() / n_valid),
            blown_after=float(bl_b.sum() / n_valid),
            white_before=float(wh_a.sum() / n_valid),
            white_after=float(wh_b.sum() / n_valid),
            p99_over_p50_before=float(np.percentile(ya, 99) / (np.percentile(ya, 50) + 1e-6)),
            p99_over_p50_after=float(np.percentile(yb, 99) / (np.percentile(yb, 50) + 1e-6)),
        )
        if bl_a.sum() > 20:
            r["blown_rgb_before"] = "(%.2f, %.2f, %.2f)" % tuple(x[bl_a].mean(0))
            r["blown_rgb_after"] = "(%.2f, %.2f, %.2f)" % tuple(y[bl_a].mean(0))

        gt_bright = err_orig = err_mod = None
        if g is not None:
            gt_bright = (g.max(axis=2) >= a.hl_v) & valid
            non_bright = (~gt_bright) & valid
            err_orig = np.abs(x - g).mean(axis=2)
            err_mod = np.abs(y - g).mean(axis=2)

            p_orig = psnr(g[valid], x[valid])
            p_mod = psnr(g[valid], y[valid])
            mae_orig = float(err_orig[valid].mean())
            mae_mod = float(err_mod[valid].mean())

            n_gtb = int(gt_bright.sum())
            n_ed = int(edit_mask.sum())
            n_tp = int((gt_bright & edit_mask).sum())
            n_union = int((gt_bright | edit_mask).sum())

            r["gt_bright_pct"] = float(n_gtb / n_valid)
            r["orig_bright_pct"] = r["blown_before"]
            r["mod_bright_pct"] = r["blown_after"]
            r["psnr_orig"] = round(p_orig, 4)
            r["psnr_mod"] = round(p_mod, 4)
            r["delta_psnr"] = round(p_mod - p_orig, 4)
            r["mae_orig"] = round(mae_orig, 5)
            r["mae_mod"] = round(mae_mod, 5)
            r["delta_mae"] = round(mae_mod - mae_orig, 5)

            if n_gtb > 0:
                mi_o = float(err_orig[gt_bright].mean())
                mi_m = float(err_mod[gt_bright].mean())
                r["mae_in_bright_orig"] = round(mi_o, 5)
                r["mae_in_bright_mod"] = round(mi_m, 5)
                r["delta_mae_in_bright"] = round(mi_m - mi_o, 5)
                r["edit_in_bright_recall"] = round(n_tp / n_gtb, 4)
                r["mean_change_in_bright"] = round(float(d[gt_bright].mean()), 5)
            else:
                r["mae_in_bright_orig"] = float("nan")
                r["mae_in_bright_mod"] = float("nan")
                r["delta_mae_in_bright"] = float("nan")
                r["edit_in_bright_recall"] = float("nan")
                r["mean_change_in_bright"] = float("nan")

            if non_bright.any():
                mo_o = float(err_orig[non_bright].mean())
                mo_m = float(err_mod[non_bright].mean())
                r["mae_out_bright_orig"] = round(mo_o, 5)
                r["mae_out_bright_mod"] = round(mo_m, 5)
                r["delta_mae_out_bright"] = round(mo_m - mo_o, 5)
                r["mean_change_out_bright"] = round(float(d[non_bright].mean()), 5)
            else:
                r["mae_out_bright_orig"] = float("nan")
                r["mae_out_bright_mod"] = float("nan")
                r["delta_mae_out_bright"] = float("nan")
                r["mean_change_out_bright"] = float("nan")

            r["edit_in_bright_precision"] = round(n_tp / n_ed, 4) if n_ed > 0 else float("nan")
            r["edit_vs_bright_iou"] = round(n_tp / n_union, 4) if n_union > 0 else float("nan")

        rows.append(r)
        cache[s] = (x, y, g, d, valid, edit_mask, gt_bright, err_orig, err_mod)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = [
        "frame", "mean_change", "changed_px",
        "blown_before", "blown_after", "white_before", "white_after",
        "p99_over_p50_before", "p99_over_p50_after",
        "blown_rgb_before", "blown_rgb_after",
        "gt_bright_pct", "orig_bright_pct", "mod_bright_pct",
        "psnr_orig", "psnr_mod", "delta_psnr",
        "mae_orig", "mae_mod", "delta_mae",
        "mae_in_bright_orig", "mae_in_bright_mod", "delta_mae_in_bright",
        "mae_out_bright_orig", "mae_out_bright_mod", "delta_mae_out_bright",
        "edit_in_bright_recall", "edit_in_bright_precision", "edit_vs_bright_iou",
        "mean_change_in_bright", "mean_change_out_bright",
    ]
    with open(out / "before_after.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean_r = {
                k: ("" if isinstance(v, float) and math.isnan(v) else v)
                for k, v in r.items()
            }
            w.writerow(clean_r)

    rows_sorted = sorted(rows, key=lambda r: -r["changed_px"])
    top = rows_sorted if a.all_frames else rows_sorted[: a.n]
    mod_tag = "modified" if a.label_b == "modified" else f"modified ({a.label_b})"

    for r in top:
        x, y, g, d, valid, edit_mask, gt_bright, err_orig, err_mod = cache[r["frame"]]
        diff_vis = render_inferno(d * valid.astype(np.float32), a.amp)

        if g is not None:
            # Row 1: exact 4-column RGB & Edit structure
            r1c1 = label_panel(to_u8(g), f"ground truth ({r['frame']})")
            r1c2 = label_panel(to_u8(x), f"original | PSNR {r['psnr_orig']:.2f} dB")
            r1c3 = label_panel(to_u8(y), f"{mod_tag} | PSNR {r['psnr_mod']:.2f} ({r['delta_psnr']:+.2f})")
            r1c4 = label_panel(diff_vis, f"difference x{a.amp:g} | edited {r['changed_px']*100:.1f}%")

            # Row 2: Brightness Mask Detection (GT, Original, Modified) & GT-Bright vs Edited Evaluation
            d_br = (r["mod_bright_pct"] - r["orig_bright_pct"]) * 100.0
            r2c1 = label_panel(
                render_bright_mask(g, valid, a.hl_v, a.hl_small),
                f"GT bright mask (>={a.hl_v:.2f}) | {r['gt_bright_pct']*100:.2f}%",
                color=(120, 255, 255),
            )
            r2c2 = label_panel(
                render_bright_mask(x, valid, a.hl_v, a.hl_small),
                f"original bright mask | {r['orig_bright_pct']*100:.2f}%",
                color=(120, 255, 255),
            )
            r2c3 = label_panel(
                render_bright_mask(y, valid, a.hl_v, a.hl_small),
                f"modified bright mask | {r['mod_bright_pct']*100:.2f}% ({d_br:+.2f}%)",
                color=(120, 255, 255),
            )
            rec_s = fmt_opt(r["edit_in_bright_recall"] * 100.0 if not math.isnan(r["edit_in_bright_recall"]) else float("nan"), ".0f", "%")
            prec_s = fmt_opt(r["edit_in_bright_precision"] * 100.0 if not math.isnan(r["edit_in_bright_precision"]) else float("nan"), ".0f", "%")
            iou_s = fmt_opt(r["edit_vs_bright_iou"], ".2f")
            r2c4 = label_panel(
                render_overlap_eval(gt_bright, edit_mask, valid, g),
                f"GT bright vs edited | Rec {rec_s} Prec {prec_s} IoU {iou_s}",
                color=(130, 255, 160),
            )

            # Row 3: Edited Region on GT Bright Contour + Error Masks vs GT + Error Change Map
            r3c1 = label_panel(
                render_gt_contour_and_edit(g, gt_bright, edit_mask, valid),
                "GT bright contour (cyan) + edited region (amber)",
                color=(255, 215, 110),
            )
            r3c2 = label_panel(
                render_inferno(err_orig * valid.astype(np.float32), a.amp),
                f"orig error vs GT x{a.amp:g} | MAE {r['mae_orig']:.3f} (in {fmt_opt(r['mae_in_bright_orig'], '.3f')})",
                color=(255, 190, 120),
            )
            r3c3 = label_panel(
                render_inferno(err_mod * valid.astype(np.float32), a.amp),
                f"mod error vs GT x{a.amp:g} | MAE {r['mae_mod']:.3f} (in {fmt_opt(r['mae_in_bright_mod'], '.3f')})",
                color=(255, 190, 120),
            )
            r3c4 = label_panel(
                render_error_delta(err_orig, err_mod, valid, a.amp),
                f"err change (orig-mod) | in {fmt_opt(r['delta_mae_in_bright'], '+.3f')} out {fmt_opt(r['delta_mae_out_bright'], '+.3f')}",
                color=(130, 255, 160),
            )

            footer = [
                f"Legend | Row 2 masks (max RGB >= {a.hl_v:.2f}): Cyan = small specular highlight, Magenta = large bright/glare blob",
                f"         Row 2 Col 4 (GT Bright vs Edited, |mod-orig| > {a.edit_thr:.3f}): Green = bright & edited (TP) | Red = bright missed (FN) | Blue = non-bright edited (FP)",
                "         Row 3 Col 4 (Orig Err - Mod Err): Green = closer to GT (improved) | Red = further from GT (worse); negative 'in/out' delta = lower MAE",
            ]
            grid = assemble_grid([[r1c1, r1c2, r1c3, r1c4], [r2c1, r2c2, r2c3, r2c4], [r3c1, r3c2, r3c3, r3c4]], footer)
        else:
            r1c1 = label_panel(to_u8(x), f"original ({r['frame']})")
            r1c2 = label_panel(to_u8(y), mod_tag)
            r1c3 = label_panel(diff_vis, f"difference x{a.amp:g} | edited {r['changed_px']*100:.1f}%")
            r2c1 = label_panel(render_bright_mask(x, valid, a.hl_v, a.hl_small), f"orig bright mask | {r['blown_before']*100:.2f}%", (120, 255, 255))
            r2c2 = label_panel(render_bright_mask(y, valid, a.hl_v, a.hl_small), f"mod bright mask | {r['blown_after']*100:.2f}%", (120, 255, 255))
            r2c3 = label_panel(render_gt_contour_and_edit(x, (x.max(2) >= a.hl_v) & valid, edit_mask, valid), "orig bright contour + edited region", (255, 215, 110))
            grid = assemble_grid([[r1c1, r1c2, r1c3], [r2c1, r2c2, r2c3]], [])

        cv2.imwrite(str(out / f"{r['frame']}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

    def mean_key(k):
        vals = [r[k] for r in rows if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    print(
        f"{len(rows)} frames. Over ALL frames:  blown-out pixels {mean_key('blown_before')*100:.2f}% -> {mean_key('blown_after')*100:.2f}%   "
        f"white-washed {mean_key('white_before')*100:.2f}% -> {mean_key('white_after')*100:.2f}%   "
        f"p99/p50 luminance {mean_key('p99_over_p50_before'):.2f} -> {mean_key('p99_over_p50_after'):.2f}"
    )
    if G:
        print(
            f"  GT bright mask: {mean_key('gt_bright_pct')*100:.2f}%  |  PSNR {mean_key('psnr_orig'):.2f} -> {mean_key('psnr_mod'):.2f} dB ({mean_key('delta_psnr'):+.2f})  |  "
            f"MAE in-bright {mean_key('mae_in_bright_orig'):.4f} -> {mean_key('mae_in_bright_mod'):.4f}  |  "
            f"MAE out-bright {mean_key('mae_out_bright_orig'):.4f} -> {mean_key('mae_out_bright_mod'):.4f}  |  "
            f"Edit-vs-GT-bright Rec={fmt_opt(mean_key('edit_in_bright_recall')*100, '.1f', '%')} "
            f"Prec={fmt_opt(mean_key('edit_in_bright_precision')*100, '.1f', '%')} IoU={fmt_opt(mean_key('edit_vs_bright_iou'), '.3f')}"
        )
    print(f"\nframes that changed most:")
    print(f"{'frame':<12}{'changed px':>11}{'blown %':>16}{'white %':>16}{'p99/p50':>14}   colour of the originally blown-out pixels")
    for r in top[: a.n]:
        print(
            f"{r['frame']:<12}{r['changed_px']*100:>10.1f}%{r['blown_before']*100:>8.2f}->{r['blown_after']*100:<6.2f}"
            f"{r['white_before']*100:>8.2f}->{r['white_after']*100:<6.2f}{r['p99_over_p50_before']:>7.2f}->{r['p99_over_p50_after']:<5.2f}"
            f"   {r.get('blown_rgb_before', '-')} -> {r.get('blown_rgb_after', '-')}"
        )
    print(f"\nwrote {len(top)} 3x4 diagnostic images and before_after.csv to {out}")


if __name__ == "__main__":
    main()
