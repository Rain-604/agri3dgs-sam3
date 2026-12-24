#!/usr/bin/env python3
"""Audit point-cloud counts, train/test splits, and held-out rendering metrics.

Compares a baseline 3DGS model against a variant model on held-out test views,
reporting Raw PSNR, Non-Glare PSNR (excluding saturated pixels), SSIM, and
VGG LPIPS, and optionally writes a JSON manifest of the train/test split.

Example:
    python compare.py \
      --source-dir /path/to/scene \
      --baseline /path/to/variants/scene/baseline_eval \
      --ours /path/to/variants/scene/clean_mask_sharp \
      --keep-frames /path/to/keep_clean.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from plyfile import PlyData

from lpipsPyTorch import lpips
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.read_write_model import read_points3D_binary, read_points3D_text

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def count_ply(path: Path) -> int:
    """Return the vertex count of a .ply file, or -1 if missing."""
    return len(PlyData.read(str(path))["vertex"]) if path.is_file() else -1


def count_colmap_points(sparse_dir: Path) -> tuple[int, Path | None]:
    """Count initial 3D points in COLMAP sparse/0/points3D.{bin,txt}."""
    bin_path = sparse_dir / "points3D.bin"
    if bin_path.is_file():
        return len(read_points3D_binary(str(bin_path))), bin_path
    txt_path = sparse_dir / "points3D.txt"
    if txt_path.is_file():
        return len(read_points3D_text(str(txt_path))), txt_path
    return -1, None


def evaluate_renders(
    gt_dir: Path,
    pred_dir: Path,
    glare_threshold: float,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Compute mean Raw PSNR, Non-Glare PSNR, SSIM, and VGG LPIPS across test frames."""
    gt_paths = sorted(gt_dir.glob("*.png"))
    if not gt_paths:
        raise FileNotFoundError(f"No ground-truth PNG files found in {gt_dir}")

    raw_psnrs: list[float] = []
    clean_psnrs: list[float] = []
    ssims: list[float] = []
    lpipss: list[float] = []

    for gt_path in gt_paths:
        pred_path = pred_dir / gt_path.name
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction image: {pred_path}")

        gt = TF.to_tensor(Image.open(gt_path).convert("RGB")).unsqueeze(0).to(device)
        pr = TF.to_tensor(Image.open(pred_path).convert("RGB")).unsqueeze(0).to(device)
        if pr.shape[-1] == 2 * gt.shape[-1]:
            pr = pr[..., gt.shape[-1] :]

        raw_psnrs.append(psnr(pr, gt).item())
        ssims.append(ssim(pr, gt).item())
        lpipss.append(lpips(pr, gt, net_type="vgg").item())

        valid = (gt.max(dim=1, keepdim=True)[0] < glare_threshold).expand_as(gt)
        if valid.any():
            mse_clean = ((pr[valid] - gt[valid]) ** 2).mean().item()
        else:
            mse_clean = ((pr - gt) ** 2).mean().item()
        clean_psnrs.append(10.0 * torch.log10(torch.tensor(1.0 / max(mse_clean, 1e-8))).item())

    n = len(raw_psnrs)
    return sum(raw_psnrs) / n, sum(clean_psnrs) / n, sum(ssims) / n, sum(lpipss) / n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source-dir", type=Path, required=True, help="COLMAP scene directory (images/ and sparse/0/)")
    parser.add_argument("--baseline", type=Path, required=True, help="baseline 3DGS model output directory")
    parser.add_argument("--ours", type=Path, required=True, help="variant 3DGS model output directory")
    parser.add_argument("--iteration", type=int, default=30_000, help="checkpoint iteration to audit (default: %(default)s)")
    parser.add_argument("--keep-frames", type=Path, default=None, help="optional KEEP_FRAMES whitelist file to audit")
    parser.add_argument(
        "--glare-threshold",
        type=float,
        default=0.92,
        help="exclude pixels with max RGB >= threshold from Non-Glare PSNR (default: %(default)s)",
    )
    parser.add_argument(
        "--save-manifest",
        action="store_true",
        help="save dataset_split_manifest.json inside --ours when --keep-frames is provided",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ply_rel = Path("point_cloud") / f"iteration_{args.iteration}" / "point_cloud.ply"
    init_count, init_path = count_colmap_points(args.source_dir / "sparse" / "0")

    print("=== 1. POINT CLOUD AUDIT ===")
    if init_path is not None:
        print(f"Initial COLMAP points3D     : {init_count:,} points ({init_path})")
    else:
        print(f"Initial COLMAP points3D     : not found under {args.source_dir / 'sparse' / '0'}")
    print(f"Baseline final Gaussians    : {count_ply(args.baseline / ply_rel):,} splats")
    print(f"Ours final Gaussians        : {count_ply(args.ours / ply_rel):,} splats")

    print("\n=== 2. TRAINING & TEST IMAGE AUDIT ===")
    base_cfg_path = args.baseline / "cfg_args"
    base_cfg = base_cfg_path.read_text(encoding="utf-8") if base_cfg_path.is_file() else ""
    all_imgs = sorted(
        p.name for p in (args.source_dir / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    test_imgs = [all_imgs[i] for i in range(0, len(all_imgs), 8)]
    train_pool = [all_imgs[i] for i in range(len(all_imgs)) if i % 8 != 0]

    if "eval=True" in base_cfg:
        print(f"Baseline eval split         : eval=True ({len(train_pool)} train / {len(test_imgs)} test)")
    else:
        print(f"Baseline eval split         : eval=False (all {len(all_imgs)} frames used in training)")

    if args.keep_frames and args.keep_frames.is_file():
        keep_stems = set(args.keep_frames.read_text(encoding="utf-8").split())
        idx_to_name = {f"{i:05d}": name for i, name in enumerate(all_imgs)}
        allowed = keep_stems | {idx_to_name[s] for s in keep_stems if s in idx_to_name}
        used_train = [n for n in train_pool if Path(n).stem in allowed or n in allowed]
        dropped_train = [n for n in train_pool if n not in used_train]
        print(
            f"Ours training images used   : {len(used_train)} / {len(train_pool)} "
            f"(dropped {len(dropped_train)} outlier frames)"
        )
        print(f"Ours held-out test images   : {len(test_imgs)} / {len(all_imgs)} (every 8th frame)")
        print(f"Sample used train files     : {used_train[:5]}")
        print(f"Sample dropped train files  : {dropped_train[:5]}")
        print(f"Sample held-out test files  : {test_imgs[:5]}")

        if args.save_manifest:
            manifest = args.ours / "dataset_split_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "source_images_dir": str(args.source_dir / "images"),
                        "initial_point_cloud": str(init_path) if init_path else None,
                        "final_point_cloud": str(args.ours / ply_rel),
                        "used_train_images": used_train,
                        "dropped_outlier_images": dropped_train,
                        "held_out_test_images": test_imgs,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Saved split manifest        -> {manifest}")

    render_sub = Path("test") / f"ours_{args.iteration}"
    gt_dir = args.ours / render_sub / "gt"
    base_raw, base_clean, base_ssim, base_lpips = evaluate_renders(
        gt_dir, args.baseline / render_sub / "renders", args.glare_threshold, device
    )
    ours_raw, ours_clean, ours_ssim, ours_lpips = evaluate_renders(
        gt_dir, args.ours / render_sub / "renders", args.glare_threshold, device
    )

    print(f"\n=== 3. HELD-OUT TEST ACCURACY COMPARISON (ITERATION {args.iteration}) ===")
    print(f"{'Method':<22} {'Raw PSNR ↑':>11} {'Non-Glare PSNR ↑':>17} {'SSIM ↑':>9} {'LPIPS ↓':>9}")
    print("-" * 72)
    print(f"{'Baseline':<22} {base_raw:>11.4f} {base_clean:>17.4f} {base_ssim:>9.4f} {base_lpips:>9.4f}")
    print(f"{args.ours.name:<22} {ours_raw:>11.4f} {ours_clean:>17.4f} {ours_ssim:>9.4f} {ours_lpips:>9.4f}")
    print(
        f"{'Delta (Ours - Base)':<22} {ours_raw - base_raw:>+11.4f} "
        f"{ours_clean - base_clean:>+17.4f} {ours_ssim - base_ssim:>+9.4f} {ours_lpips - base_lpips:>+9.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
