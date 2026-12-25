import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "gt": (30, 100, 200),       # Blue
    "base": (210, 80, 35),      # Orange-Red
    "ours": (25, 145, 65),      # Green
    "err": (125, 45, 165),      # Purple
}


def get_font(size: int = 26):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def psnr_np(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt - pred) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)


def error_heatmap(gt: np.ndarray, pred: np.ndarray, gain: float = 4.0) -> Image.Image:
    err = np.clip(np.mean(np.abs(gt - pred), axis=-1) * gain, 0.0, 1.0)
    r = np.clip(2.0 * err - 0.5, 0.0, 1.0)
    g = np.clip(2.0 * err - 1.2, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(2.0 * err - 0.6), 0.0, 1.0) * (err > 0.02)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def style_panel(img: Image.Image, text: str, color: tuple, font, border: int = 8) -> Image.Image:
    banner_h = 46
    w = img.width + 2 * border
    h = img.height + banner_h + border
    canvas = Image.new("RGB", (w, h), color)
    canvas.paste(img, (border, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((border + 10, 9), text, fill=(255, 255, 255), font=font)
    return canvas


def build_legend(width: int, has_baseline: bool, font) -> Image.Image:
    items = [("BLUE = Ground Truth (GT)", COLORS["gt"])]
    if has_baseline:
        items.append(("ORANGE = Unmodified 3DGS", COLORS["base"]))
    items.append(("GREEN = clean_mask_sharp (Ours)", COLORS["ours"]))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ours", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-samples", type=int, default=6)
    args = p.parse_args()

    font = get_font(24)
    legend_font = get_font(20)

    gt_dir = args.ours / "test" / "ours_30000" / "gt"
    ours_dir = args.ours / "test" / "ours_30000" / "renders"
    base_dir = (args.baseline / "test" / "ours_30000" / "renders") if args.baseline else None
    has_baseline = bool(base_dir and base_dir.is_dir())
    if not has_baseline:
        print(f"[Note] Baseline renders not found at {base_dir}; generating 3-column comparison.")

    frames = sorted(p.name for p in gt_dir.glob("*.png"))
    scored = []
    for name in frames:
        gt_arr = np.asarray(Image.open(gt_dir / name).convert("RGB"), dtype=np.float32) / 255.0
        ours_arr = np.asarray(Image.open(ours_dir / name).convert("RGB"), dtype=np.float32) / 255.0
        scored.append((psnr_np(gt_arr, ours_arr), name))
    scored.sort(key=lambda x: x[0])

    picks = [scored[i] for i in np.linspace(0, len(scored) - 1, min(args.num_samples, len(scored)), dtype=int)]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for score, name in picks:
        gt_img = Image.open(gt_dir / name).convert("RGB")
        ours_img = Image.open(ours_dir / name).convert("RGB")
        gt_arr = np.asarray(gt_img, dtype=np.float32) / 255.0
        ours_arr = np.asarray(ours_img, dtype=np.float32) / 255.0

        panels = [style_panel(gt_img, f"1. GT ({name})", COLORS["gt"], font)]

        if has_baseline and (base_dir / name).is_file():
            base_img = Image.open(base_dir / name).convert("RGB")
            if base_img.width == 2 * gt_img.width and base_img.height == gt_img.height:
                base_img = base_img.crop((gt_img.width, 0, base_img.width, gt_img.height))
            if base_img.size == gt_img.size:
                base_arr = np.asarray(base_img, dtype=np.float32) / 255.0
                panels.append(style_panel(base_img, f"2. Unmodified ({psnr_np(gt_arr, base_arr):.2f} dB)", COLORS["base"], font))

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

    legend = build_legend(rows[0].width, len(panels) == 4, legend_font)
    sheet_h = legend.height + sum(r.height for r in rows) + 8 * len(rows)
    sheet = Image.new("RGB", (rows[0].width, sheet_h), (18, 18, 18))
    sheet.paste(legend, (0, 0))
    y = legend.height + 8
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8

    sheet_path = args.out_dir / "summary_contact_sheet.png"
    sheet.save(sheet_path)
    print(f"\nSaved color-coded contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
