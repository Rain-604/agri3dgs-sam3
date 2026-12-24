#!/usr/bin/env python3
"""Segment a single rendered image (e.g. a 3DGS render) with tiled SAM 3 text prompts.

SAM 3 resizes inputs to a square, which can shrink small fruit in wide renders.
This script divides the image into overlapping square tiles, unions per-tile
instance masks for each prompt, and saves binary masks, a colour overlay, and
an RGBA cutout.

Examples:
    python segment_render.py render.png --checkpoint /path/to/sam3.pt
    python segment_render.py render.png --load-from-hf --out-dir ./seg_out
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

DEFAULT_PROMPTS = [
    "ripe red strawberry",
    "unripe green strawberry",
    "strawberry flower",
    "leaf",
]
COLORS = [
    (255, 50, 50),
    (50, 255, 50),
    (255, 255, 50),
    (50, 150, 255),
    (255, 128, 0),
    (200, 80, 255),
]


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Return start offsets covering `length`, always including the far edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def segment_tile(processor: Sam3Processor, tile_img: Image.Image, prompt: str) -> np.ndarray | None:
    """Run SAM 3 on one tile and return the boolean union mask (H x W) or None."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(tile_img)
        out = processor.set_text_prompt(state=state, prompt=prompt)

    masks = out["masks"]
    if masks.numel() == 0 or masks.shape[0] == 0:
        return None

    mask = (masks > 0).any(dim=0).squeeze().cpu().numpy()
    tw, th = tile_img.size
    if mask.shape != (th, tw):
        mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((tw, th), Image.NEAREST)) > 127
    return mask


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("image", nargs="?", type=Path, default=Path("render.png"), help="input RGB image (default: render.png)")
    parser.add_argument(
        "--checkpoint",
        "--ckpt",
        type=Path,
        default=Path(os.environ["SAM3_CKPT"]) if os.environ.get("SAM3_CKPT") else None,
        help="path to local sam3.pt checkpoint (or set SAM3_CKPT env var)",
    )
    parser.add_argument(
        "--load-from-hf",
        action="store_true",
        help="download SAM 3 checkpoint from Hugging Face instead of using --checkpoint",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=DEFAULT_PROMPTS,
        help="list of text prompts to segment (default: %(default)s)",
    )
    parser.add_argument("--tile-size", type=int, default=512, help="square tile size in pixels (default: %(default)s)")
    parser.add_argument("--overlap", type=float, default=0.25, help="fractional overlap between tiles in [0, 1) (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="output directory for masks, overlay, and cutout (default: .)")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required to run SAM 3 image segmentation.")
    if not (0.0 <= args.overlap < 1.0):
        raise SystemExit("--overlap must be in [0.0, 1.0)")
    if not args.image.is_file():
        raise SystemExit(f"Input image not found: {args.image}")
    if not args.load_from_hf and (args.checkpoint is None or not args.checkpoint.is_file()):
        raise SystemExit(
            "Provide --checkpoint /path/to/sam3.pt (or set SAM3_CKPT), or pass --load-from-hf."
        )

    image = Image.open(args.image).convert("RGB")
    width, height = image.size
    rgb = np.array(image)

    tile = min(args.tile_size, height, width)
    stride = max(1, int(tile * (1.0 - args.overlap)))
    xs = tile_starts(width, tile, stride)
    ys = tile_starts(height, tile, stride)
    print(f"Image {width}x{height}: {len(xs) * len(ys)} tiles of {tile}px per prompt")

    model = build_sam3_image_model(
        checkpoint_path=None if args.load_from_hf else str(args.checkpoint),
        load_from_HF=args.load_from_hf,
    )
    processor = Sam3Processor(model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay = rgb.astype(np.float32)
    union = np.zeros((height, width), dtype=bool)

    with torch.inference_mode():
        for p_idx, prompt in enumerate(args.prompts):
            full = np.zeros((height, width), dtype=bool)
            for y in ys:
                for x in xs:
                    crop = image.crop((x, y, x + tile, y + tile))
                    tile_mask = segment_tile(processor, crop, prompt)
                    if tile_mask is not None:
                        full[y : y + tile, x : x + tile] |= tile_mask

            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", prompt.strip()).strip("_") or f"prompt_{p_idx}"
            Image.fromarray(full.astype(np.uint8) * 255).save(args.out_dir / f"mask_{slug}.png")

            color = np.array(COLORS[p_idx % len(COLORS)], dtype=np.float32)
            overlay[full] = overlay[full] * 0.45 + color * 0.55
            union |= full
            print(f"'{prompt}': {100.0 * full.mean():.2f}% of pixels")

    Image.fromarray(overlay.astype(np.uint8)).save(args.out_dir / "overlay.png")
    cutout = np.dstack([rgb, union.astype(np.uint8) * 255])
    Image.fromarray(cutout, "RGBA").save(args.out_dir / "cutout.png")
    print(f"Saved overlay.png, cutout.png, and {len(args.prompts)} prompt mask(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
