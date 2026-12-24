#!/usr/bin/env python3
"""Segment a trained 3DGS point cloud (.ply) using multi-view SAM 3 masks.

Projects every 3D Gaussian into strided scene cameras, performs a GPU depth-buffer
surface visibility check so occluded background Gaussians do not accumulate votes,
runs open-vocabulary SAM 3 text prompting on each view, and exports a filtered
binary 3DGS .ply containing only Gaussians passing the multi-view vote threshold.

Examples:
    python segment_3dgs.py \
      --model-dir /path/to/scene/model \
      --checkpoint /path/to/sam3.pt \
      --prompt "strawberry"

    # Using Hugging Face weights instead of a local checkpoint:
    python segment_3dgs.py --model-dir /path/to/scene/model --load-from-hf --prompt "leaf"
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

PLY_TYPES = {
    "float": "<f4",
    "double": "<f8",
    "uchar": "u1",
    "int": "<i4",
    "short": "<i2",
}


def load_3dgs_ply(path: Path) -> tuple[list[str], np.ndarray]:
    """Read a binary 3DGS .ply file, returning ASCII header lines and structured vertex data."""
    header_lines: list[str] = []
    num_vertices = 0
    props: list[tuple[str, str]] = []
    with open(path, "rb") as fp:
        while True:
            line = fp.readline().decode("ascii")
            header_lines.append(line)
            parts = line.strip().split()
            if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
                num_vertices = int(parts[2])
            elif len(parts) == 3 and parts[0] == "property":
                props.append((parts[2], PLY_TYPES[parts[1]]))
            if line.strip() == "end_header":
                break
        data = np.fromfile(fp, dtype=np.dtype(props), count=num_vertices)
    return header_lines, data


def save_3dgs_ply(path: Path, header_lines: list[str], data: np.ndarray) -> None:
    """Write a filtered binary 3DGS .ply file while preserving all vertex properties."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fp:
        for line in header_lines:
            if line.startswith("element vertex "):
                fp.write(f"element vertex {len(data)}\n".encode("ascii"))
            else:
                fp.write(line.encode("ascii"))
        data.tofile(fp)


def resolve_images_dir(model_dir: Path, sample_name: str, override: Path | None) -> Path:
    """Locate the scene images directory from --images-dir or the model's cfg_args."""
    if override is not None:
        if not (override / sample_name).is_file():
            raise FileNotFoundError(f"Sample image '{sample_name}' not found in {override}")
        return override

    cfg_path = model_dir / "cfg_args"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"cfg_args not found in {model_dir}; pass --images-dir explicitly.")

    cfg_text = cfg_path.read_text(encoding="utf-8")
    src_match = re.search(r"source_path='([^']+)'", cfg_text)
    img_match = re.search(r"images='([^']+)'", cfg_text)
    candidate = Path(src_match.group(1) if src_match else "") / (img_match.group(1) if img_match else "images")
    if (candidate / sample_name).is_file():
        return candidate

    raise FileNotFoundError(
        f"Image '{sample_name}' not found in '{candidate}' (from cfg_args). "
        "Pass --images-dir /path/to/scene/images explicitly."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("."),
        help="trained 3DGS model directory containing cameras.json, cfg_args, and point_cloud/ (default: .)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="override path to the COLMAP undistorted images/ folder",
    )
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
    parser.add_argument("--prompt", type=str, default="strawberry", help="SAM 3 text prompt (default: %(default)s)")
    parser.add_argument("--iteration", type=int, default=30_000, help="3DGS iteration to segment (default: %(default)s)")
    parser.add_argument("--view-stride", type=int, default=2, help="process every Nth camera (default: %(default)s)")
    parser.add_argument(
        "--vote-threshold",
        type=float,
        default=0.60,
        help="minimum fraction of visible views masked to keep a Gaussian (default: %(default)s)",
    )
    parser.add_argument(
        "--rel-depth-margin",
        type=float,
        default=0.015,
        help="surface depth tolerance as a fraction of median scene radius (default: %(default)s)",
    )
    parser.add_argument(
        "--min-visible-views",
        type=int,
        default=2,
        help="minimum visible views required to retain a Gaussian (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output .ply path (default: <model-dir>/point_cloud/iteration_<N>/point_cloud_<prompt>.ply)",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="2D mask preview PNG path (default: <model-dir>/sam3_preview_<prompt>.png)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required to run SAM 3 3DGS segmentation.")
    if args.view_stride < 1:
        raise SystemExit("--view-stride must be at least 1")
    if not args.load_from_hf and (args.checkpoint is None or not args.checkpoint.is_file()):
        raise SystemExit(
            "Provide --checkpoint /path/to/sam3.pt (or set SAM3_CKPT), or pass --load-from-hf."
        )

    model_dir = args.model_dir.expanduser().resolve()
    cameras_json = model_dir / "cameras.json"
    ply_path = model_dir / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    prompt_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.prompt.strip()).strip("_") or "target"
    out_ply_path = args.output or (ply_path.parent / f"point_cloud_{prompt_slug}.ply")
    preview_path = args.preview or (model_dir / f"sam3_preview_{prompt_slug}.png")

    with open(cameras_json, "r", encoding="utf-8") as fp:
        all_cameras = json.load(fp)
    if not all_cameras:
        raise SystemExit(f"No cameras found in {cameras_json}")

    images_dir = resolve_images_dir(model_dir, all_cameras[0]["img_name"], args.images_dir)
    print(f"Images directory: {images_dir} (total cameras: {len(all_cameras)})")

    header, vertices = load_3dgs_ply(ply_path)
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=-1)
    scene_radius = float(np.median(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)))
    depth_margin = args.rel_depth_margin * scene_radius
    print(f"Loaded {len(xyz):,} Gaussians (scene radius: {scene_radius:.3f}, depth margin: {depth_margin:.4f})")

    xyz_gpu = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    num_gaussians = len(xyz)
    visible_counts = torch.zeros(num_gaussians, dtype=torch.float32, device="cuda")
    masked_counts = torch.zeros(num_gaussians, dtype=torch.float32, device="cuda")

    model = build_sam3_image_model(
        checkpoint_path=None if args.load_from_hf else str(args.checkpoint),
        load_from_HF=args.load_from_hf,
    )
    processor = Sam3Processor(model)

    cameras = all_cameras[:: args.view_stride]
    saved_preview = False
    matched_views = 0

    with torch.inference_mode():
        for idx, cam in enumerate(cameras):
            img_path = images_dir / cam["img_name"]
            if not img_path.is_file():
                continue
            matched_views += 1

            image = Image.open(img_path).convert("RGB")
            cam_w, cam_h = int(cam["width"]), int(cam["height"])

            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(image)
                out = processor.set_text_prompt(state=state, prompt=args.prompt)

            masks = out["masks"]
            if masks.numel() == 0 or masks.shape[0] == 0:
                continue

            fg_mask = (masks > 0).any(dim=0).squeeze()
            if fg_mask.shape != (cam_h, cam_w):
                fg_mask = (
                    torch.nn.functional.interpolate(
                        fg_mask[None, None].float(),
                        size=(cam_h, cam_w),
                        mode="nearest",
                    )
                    .squeeze()
                    .bool()
                )

            if not saved_preview:
                vis = np.array(image.resize((cam_w, cam_h)), dtype=np.float32)
                mask_np = fg_mask.cpu().numpy()
                vis[mask_np] = vis[mask_np] * 0.45 + np.array([255, 50, 50], dtype=np.float32) * 0.55
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(vis.astype(np.uint8)).save(preview_path)
                print(f"Saved 2D prompt preview to {preview_path} (from {cam['img_name']})")
                saved_preview = True

            # Project 3D Gaussians into camera space
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, :3] = np.array(cam["rotation"], dtype=np.float32)
            c2w[:3, 3] = np.array(cam["position"], dtype=np.float32)
            w2c = torch.tensor(np.linalg.inv(c2w), device="cuda")

            p_cam = xyz_gpu @ w2c[:3, :3].T + w2c[:3, 3]
            z = p_cam[:, 2]
            in_front = z > 0.05

            u = torch.round(cam["fx"] * (p_cam[:, 0] / z) + cam_w / 2.0).long()
            v = torch.round(cam["fy"] * (p_cam[:, 1] / z) + cam_h / 2.0).long()
            in_bounds = in_front & (u >= 0) & (u < cam_w) & (v >= 0) & (v < cam_h)

            valid_idx = torch.where(in_bounds)[0]
            u_v, v_v, z_v = u[valid_idx], v[valid_idx], z[valid_idx]
            flat_pix = v_v * cam_w + u_v

            # Depth-buffer check: ignore background Gaussians occluded behind foreground surface
            min_z = torch.full((cam_h * cam_w,), float("inf"), device="cuda")
            min_z.scatter_reduce_(0, flat_pix, z_v, reduce="amin", include_self=True)
            is_surface = z_v <= (min_z[flat_pix] + depth_margin)

            surf_idx = valid_idx[is_surface]
            visible_counts[surf_idx] += 1.0

            in_fg = fg_mask[v_v[is_surface], u_v[is_surface]]
            masked_counts[surf_idx[in_fg]] += 1.0

            if (idx + 1) % 10 == 0 or (idx + 1) == len(cameras):
                print(f"Processed {idx + 1}/{len(cameras)} views")

    vote_ratio = masked_counts / torch.clamp(visible_counts, min=1.0)
    keep = ((visible_counts >= args.min_visible_views) & (vote_ratio >= args.vote_threshold)).cpu().numpy()

    print(f"Matched {matched_views}/{len(cameras)} images")
    print(f"Kept {keep.sum():,} / {num_gaussians:,} Gaussians ({100.0 * keep.mean():.1f}%)")
    save_3dgs_ply(out_ply_path, header, vertices[keep])
    print(f"Saved segmented 3DGS model to {out_ply_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
