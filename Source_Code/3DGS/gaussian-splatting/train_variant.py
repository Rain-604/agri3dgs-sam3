#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
"""Variant 3DGS training script aligned to yhyhdyb/vast-gaussian-splatting.

Extends standard ``train.py`` with:
  1. Optional ``KEEP_FRAMES`` whitelist filtering on training cameras (leaving the
     held-out test split untouched).
  2. Optional ``VARIANT`` training hooks loaded from ``variant_hooks.Variant``
     (when ``FAILURE_TOOLS_DIR`` or ``PYTHONPATH`` provides ``variant_hooks.py``).
     When ``VARIANT`` is unset or ``baseline``, runs cleanly without external hooks.
"""

from __future__ import annotations

import os
import sys
import uuid
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import network_gui, render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


class _BaselineVariant:
    """No-op fallback used when VARIANT is unset/baseline and variant_hooks is absent."""

    def setup(self) -> None:
        pass

    def pre_loss(self, image, gt_image, render_pkg, iteration):
        return image

    def add_reg(self, loss, iteration):
        return loss

    def log(self, iteration) -> None:
        pass

    def step(self) -> None:
        pass


def load_variant():
    """Load Variant from failure_tools (FAILURE_TOOLS_DIR or sibling ../failure_tools)."""
    default_tools = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "failure_tools"))
    tools_dir = os.getenv("FAILURE_TOOLS_DIR", "") or default_tools
    if tools_dir and os.path.isdir(tools_dir) and tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    variant_name = os.getenv("VARIANT", "baseline").strip() or "baseline"
    try:
        from variant_hooks import Variant  # type: ignore[import-not-found]

        return Variant.from_env()
    except ImportError:
        if variant_name.lower() == "baseline":
            return _BaselineVariant()
        raise SystemExit(
            f"VARIANT='{variant_name}' requested, but 'variant_hooks' could not be imported. "
            "Set FAILURE_TOOLS_DIR=/path/to/failure_tools (or add it to PYTHONPATH), "
            "or use VARIANT=baseline."
        )


def filter_train_cameras(scene: Scene):
    """Filter training cameras via KEEP_FRAMES whitelist while preserving test cameras."""
    train_cams = scene.getTrainCameras()
    keep_file = os.getenv("KEEP_FRAMES", "")
    if not (keep_file and os.path.isfile(keep_file)):
        return train_cams

    with open(keep_file, "r", encoding="utf-8") as fp:
        keep_stems = set(fp.read().split())

    train_sorted = sorted(train_cams, key=lambda c: c.image_name)
    all_sorted = sorted(train_cams + scene.getTestCameras(), key=lambda c: c.image_name)
    train_idx_to_name = {f"{i:05d}": c.image_name for i, c in enumerate(train_sorted)}
    all_idx_to_name = {f"{i:05d}": c.image_name for i, c in enumerate(all_sorted)}

    # Prefer direct image_name/stem matches; fall back to 0-indexed train render IDs if numeric stems are given.
    def cam_stem(cam) -> str:
        return os.path.splitext(os.path.basename(cam.image_name))[0]

    direct = [c for c in train_cams if c.image_name in keep_stems or cam_stem(c) in keep_stems]
    if direct:
        filtered = direct
    else:
        allowed_names = {train_idx_to_name[s] for s in keep_stems if s in train_idx_to_name}
        if not allowed_names:
            allowed_names = {all_idx_to_name[s] for s in keep_stems if s in all_idx_to_name}
        filtered = [c for c in train_cams if c.image_name in allowed_names]

    if filtered:
        print(
            f"[KEEP_FRAMES] Filtered training cameras: {len(filtered)}/{len(train_cams)} kept "
            f"(test cameras unchanged: {len(scene.getTestCameras())})"
        )
        return filtered

    print(
        f"[KEEP_FRAMES] Warning: 0 cameras matched {keep_file}; "
        f"falling back to all {len(train_cams)} training cameras."
    )
    return train_cams


def training(
    dataset,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    variant = load_variant()
    variant.setup()

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    train_cams = filter_train_cameras(scene)
    viewpoint_stack = train_cams.copy()
    ema_loss_for_log = 0.0

    progress_bar = tqdm(
        range(first_iter, opt.iterations),
        desc="Training progress",
        dynamic_ncols=True,
        mininterval=1.0,
        leave=True,
        file=sys.stderr,
    )
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                (
                    custom_cam,
                    do_training,
                    pipe.convert_SHs_python,
                    pipe.compute_cov3D_python,
                    keep_alive,
                    scaling_modifier,
                ) = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier)["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 iterations increase SH degree up to max_sh_degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random training camera from the filtered set
        if not viewpoint_stack:
            viewpoint_stack = train_cams.copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        # Loss + variant hooks
        gt_image = viewpoint_cam.original_image.cuda()
        image = variant.pre_loss(image, gt_image, render_pkg, iteration)
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss = variant.add_reg(loss, iteration)
        variant.log(iteration)
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                (pipe, background),
            )
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                    )

                if iteration % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and iteration == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                variant.step()
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    os.path.join(scene.model_path, f"chkpnt{iteration}.pth"),
                )


def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv("OAR_JOB_ID") or str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[:10])

    print(f"Output folder: {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w", encoding="utf-8") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    if TENSORBOARD_FOUND:
        return SummaryWriter(args.model_path)
    print("Tensorboard not available: not logging progress")
    return None


def training_report(
    tb_writer,
    iteration,
    Ll1,
    loss,
    l1_loss_fn,
    elapsed,
    testing_iterations,
    scene: Scene,
    render_func,
    render_args,
):
    if tb_writer:
        tb_writer.add_scalar("train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar("train_loss_patches/total_loss", loss.item(), iteration)
        tb_writer.add_scalar("iter_time", elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        train_cams = scene.getTrainCameras()
        validation_configs = (
            {"name": "test", "cameras": scene.getTestCameras()},
            {
                "name": "train",
                "cameras": [train_cams[idx % len(train_cams)] for idx in range(5, 30, 5)] if train_cams else [],
            },
        )

        for config in validation_configs:
            if config["cameras"]:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = torch.clamp(render_func(viewpoint, scene.gaussians, *render_args)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and idx < 5:
                        tb_writer.add_images(
                            f"{config['name']}_view_{viewpoint.image_name}/render",
                            image[None],
                            global_step=iteration,
                        )
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(
                                f"{config['name']}_view_{viewpoint.image_name}/ground_truth",
                                gt_image[None],
                                global_step=iteration,
                            )
                    l1_test += l1_loss_fn(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test} PSNR {psnr_test}")
                if tb_writer:
                    tb_writer.add_scalar(f"{config['name']}/loss_viewpoint - l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(f"{config['name']}/loss_viewpoint - psnr", psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar("total_points", scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Variant 3DGS training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_viewer", action="store_true", default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print(f"Optimizing {args.model_path}")
    safe_state(args.quiet)

    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
    )
    print("\nTraining complete.")
