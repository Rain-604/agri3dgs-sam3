#!/usr/bin/env python3
"""Generate colour-coded side-by-side comparison strips and a contact sheet.

Ranks held-out test frames by PSNR, samples evenly across the range, and builds
comparison rows showing:
  1. Ground Truth (blue)
  2. Optional Baseline 3DGS render (orange)
  3. Ours render (green)
  4. 4x amplified L1 error heatmap (purple)

Example:
    python compare_renders.py \
      --ours /path/to/variants/scene/mask_sharp \
      --baseline /path/to/variants/scene/baseline_eval \
      --out-dir /path/to/comparisons \
      --num-samples 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {
    "gt": (30, 100, 200),
    "base": (210, 80, 35),
    "ours": (25, 145, 65),
    "err": (125, 45, 165),
}


def get_font(size: int = 26):
    """Load a bold TrueType font if available, falling back to Pillow's default."""
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_cropped_pred(pred_path: Path, gt_size: tuple[int, int]) -> Image.Image:
    """Load a rendered image, cropping the right half if saved side-by-side."""
    img = Image.open(pred_path).convert("RGB")
    if img.width == 2 * gt_size[0] and img.height == gt_size[1]:
        img = img.crop((gt_size[0], 0, img.width, gt_size[1]))
    return img


def psnr_np(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt - pred) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)


def error_heatmap(gt: np.ndarray, pred: np.ndarray, gain: float = 4.0) -> Image.Image:
    """Create a false-colour heatmap of mean absolute RGB error scaled by gain."""
    err = np.clip(np.mean(np.abs(gt - pred), axis=-1) * gain, 0.0, 1.0)
    r = np.clip(2.0 * err - 0.5, 0.0, 1.0)
    g = np.clip(2.0 * err - 1.2, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(2.0 * err - 0.6), 0.0, 1.0) * (err > 0.02)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def style_panel(
    img: Image.Image,
    text: str,
    color: tuple[int, int, int],
    font,
    border: int = 8,
) -> Image.Image:
    banner_h = 46
    w = img.width + 2 * border
    h = img.height + banner_h + border
    canvas = Image.new("RGB", (w, h), color)
    canvas.paste(img, (border, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((border + 10, 9), text, fill=(255, 255, 255), font=font)
    return canvas


def build_legend(width: int, has_baseline: bool, ours_name: str, font) -> Image.Image:
    items = [("BLUE = Ground Truth (GT)", COLORS["gt"])]
    if has_baseline:
        items.append(("ORANGE = Baseline 3DGS", COLORS["base"]))
    items.append((f"GREEN = {ours_name} (Ours)", COLORS["ours"]))
    items.append(("PURPLE = 4x Error Map (Black=0, Yellow=High)", COLORS["err"]))

    bar_h = 54
    bar = Image.new("RGB", (width, bar_h), (18, 18, 18))
    draw = ImageDraw.Draw(bar)
    x = 16
    for label, col in items:
        draw.rectangle([x, 12, x + 28, 40], fill=col, outline=(255, 255, 255), width=2)
        x += 38
        draw.text((x, 13), label, fill=(245, 245, 245), font=font)
        bbox = draw.textbbox((x, 13), label, font=font)
        x = bbox[2] + 36
    return bar


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ours", type=Path, required=True, help="variant 3DGS model output directory")
    parser.add_argument("--baseline", type=Path, default=None, help="optional baseline 3DGS model output directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="output folder for comparison PNGs")
    parser.add_argument("--iteration", type=int, default=30_000, help="render iteration folder (default: %(default)s)")
    parser.add_argument("--num-samples", type=int, default=6, help="number of frames to sample across PSNR range (default: %(default)s)")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    font = get_font(24)
    legend_font = get_font(20)

    sub = Path("test") / f"ours_{args.iteration}"
    gt_dir = args.ours / sub / "gt"
    ours_dir = args.ours / sub / "renders"
    base_dir = (args.baseline / sub / "renders") if args.baseline else None
    has_baseline = bool(base_dir and base_dir.is_dir())

    if not gt_dir.is_dir():
        raise SystemExit(f"Ground-truth directory not found: {gt_dir}")

    frames = sorted(p.name for p in gt_dir.glob("*.png"))
    if not frames:
        raise SystemExit(f"No PNG frames found in {gt_dir}")

    scored: list[tuple[float, str]] = []
    for name in frames:
        gt_img = Image.open(gt_dir / name).convert("RGB")
        ours_img = load_cropped_pred(ours_dir / name, gt_img.size)
        gt_arr = np.asarray(gt_img, dtype=np.float32) / 255.0
        ours_arr = np.asarray(ours_img, dtype=np.float32) / 255.0
        scored.append((psnr_np(gt_arr, ours_arr), name))
    scored.sort(key=lambda item: item[0])

    sample_count = max(1, min(args.num_samples, len(scored)))
    picks = [scored[i] for i in np.linspace(0, len(scored) - 1, sample_count, dtype=int)]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[Image.Image] = []
    used_baseline = False
    for score, name in picks:
        gt_img = Image.open(gt_dir / name).convert("RGB")
        ours_img = load_cropped_pred(ours_dir / name, gt_img.size)
        gt_arr = np.asarray(gt_img, dtype=np.float32) / 255.0
        ours_arr = np.asarray(ours_img, dtype=np.float32) / 255.0

        panels = [style_panel(gt_img, f"1. GT ({name})", COLORS["gt"], font)]

        if has_baseline and base_dir and (base_dir / name).is_file():
            base_img = load_cropped_pred(base_dir / name, gt_img.size)
            if base_img.size == gt_img.size:
                base_arr = np.asarray(base_img, dtype=np.float32) / 255.0
                panels.append(
                    style_panel(base_img, f"2. Baseline ({psnr_np(gt_arr, base_arr):.2f} dB)", COLORS["base"], font)
                )
                used_baseline = True

        ours_idx = "3" if len(panels) == 2 else "2"
        err_idx = "4" if len(panels) == 2 else "3"
        panels.append(style_panel(ours_img, f"{ours_idx}. Ours ({score:.2f} dB)", COLORS["ours"], font))
        panels.append(style_panel(error_heatmap(gt_arr, ours_arr), f"{err_idx}. 4x Error Map", COLORS["err"], font))

        gap = 8
        row_w = sum(im.width for im in panels) + gap * (len(panels) - 1)
        row = Image.new("RGB", (row_w, panels[0].height), (18, 18, 18))
        x = 0
        for im in panels:
            row.paste(im, (x, 0))
            x += im.width + gap

        row.save(args.out_dir / f"compare_{name}")
        rows.append(row)
        print(f"Saved compare_{name} (PSNR: {score:.2f} dB)")

    legend = build_legend(rows[0].width, used_baseline, args.ours.name, legend_font)
    sheet_h = legend.height + sum(r.height for r in rows) + 8 * len(rows)
    sheet = Image.new("RGB", (rows[0].width, sheet_h), (18, 18, 18))
    sheet.paste(legend, (0, 0))
    y = legend.height + 8
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + 8

    sheet_path = args.out_dir / "summary_contact_sheet.png"
    sheet.save(sheet_path)
    print(f"\nSaved color-coded contact sheet -> {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
