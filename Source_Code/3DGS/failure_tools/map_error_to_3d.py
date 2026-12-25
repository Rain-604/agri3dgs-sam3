#!/usr/bin/env python3
"""map_error_to_3d.py - blame the 3D Gaussians for the 2D render errors, and colour the model by it.

For every training camera the script
  1. computes the error map (real frame vs render), exactly as failure_regions.py does,
  2. projects each Gaussian centre into the image using the pose in the model's cameras.json,
  3. keeps only Gaussians that are visible (a simple depth-buffer test on the Gaussian centres),
  4. reads the error around each visible Gaussian (a window as wide as the Gaussian's footprint).
Then it averages over all frames. Per Gaussian you get
  err_mean   average error where it appears            fail_frac  share of that error window above --thresh
  n_views    number of frames where it is visible       n_frustum  number of frames where it is inside the image
and a recoloured copy of the model (error heat map, or failure fraction, or view count) that you can open
in a viewer such as SuperSplat. It also tells you whether the worst Gaussians are over-represented among
the needle / haze / sparse-region Gaussians found by inspect_gaussians.py.

Approximations to keep in mind
  * only the centre of each Gaussian is projected, and occlusion is judged from Gaussian centres in coarse
    cells, so Gaussians just behind a surface can be blamed for errors on it (averaging over many views
    reduces this; it does not remove it). Tune --cell and --depth-tol, or use the renderer-based method
    if you need exact attribution.
  * colour / exposure errors are mapped too, not only geometry errors.
  * with a model trained without a held-out set you only see where it fails to fit its own training frames.

STEP 1 - always run the projection check first (it tells you whether the cameras line up with the model):
    python map_error_to_3d.py --ply <model>/point_cloud/iteration_30000/point_cloud.ply \
        --cameras <model>/cameras.json --gt <model>/train/ours_30000/gt \
        --render <model>/train/ours_30000/renders --out OUT --check 2
  It writes OUT/check_00002.jpg (projected Gaussians drawn on the real frame) and prints a colour agreement
  value r: the Gaussians' own colours are compared with the real pixels they land on. Well above 0.5 means the
  projection is right; below 0.3 means the camera convention, frame order or resolution does not match.
STEP 2 - the full mapping (drop --check):
    python map_error_to_3d.py ... --out OUT [--stride 2]

Frame/camera pairing: cameras.json is sorted by img_name, and frame i of the gt/renders folders is camera i
(this is how 3DGS render.py numbers its output). If the model was trained with a held-out set, add
--test-every 8 --split train (or test) so the right cameras are used.

Outputs in OUT: gaussian_error.npz, error_by_gaussian.ply, worst_gaussians.ply, report.txt (and check_*.jpg).
Dependencies: numpy, opencv-python (scikit-image only for --map dssim); needs compare_renders.py,
failure_regions.py and inspect_gaussians.py in the same folder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_renders as cr  # noqa: E402
import failure_regions as fr  # noqa: E402
import inspect_gaussians as ig  # noqa: E402

NEAR = 1e-4


# ----------------------------------------------------------------------------- cameras
def load_cameras(path):
    cams = json.load(open(path))
    cams = sorted(cams, key=lambda c: c["img_name"])  # 3DGS orders cameras by image name; render.py numbers frames in that order
    for c in cams:
        c["_pos"] = np.array(c["position"], np.float32)
        c["_R"] = np.array(c["rotation"], np.float32)  # camera-to-world rotation; columns = camera axes (x right, y down, z forward)
    return cams


def project(pos, cam, W, H):
    """pos: (N,3) world points -> pixel u, v and depth z (camera z axis) in an image of size W x H."""
    xc = (pos - cam["_pos"]) @ cam["_R"]
    z = xc[:, 2]
    fx = np.float32(cam["fx"] * W / cam["width"])
    fy = np.float32(cam["fy"] * H / cam["height"])
    zs = np.where(z > NEAR, z, np.float32(1.0))
    u = fx * xc[:, 0] / zs + np.float32(W / 2.0)
    v = fy * xc[:, 1] / zs + np.float32(H / 2.0)
    return u, v, z, float(fx)


def visible_ids(u, v, z, opac, W, H, cell, tol, occ_opacity):
    """Indices (into the arrays) of Gaussians that are inside the image and not hidden behind the nearest surface."""
    inimg = (z > NEAR) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ids = np.flatnonzero(inimg)
    if len(ids) == 0:
        return ids, ids
    cw, ch = int(np.ceil(W / cell)), int(np.ceil(H / cell))
    ci = (v[ids] // cell).astype(np.int32) * cw + (u[ids] // cell).astype(np.int32)
    occ = opac[ids] >= occ_opacity
    zbuf = np.full(cw * ch, np.inf, np.float32)
    np.minimum.at(zbuf, ci[occ], z[ids][occ])
    vis = z[ids] <= zbuf[ci] * np.float32(1.0 + tol)
    return ids, ids[vis]


def window_mean(S, ui, vi, r, W, H):
    """Mean of the map behind integral image S over square windows of half-size r around (ui, vi)."""
    x0, x1 = np.maximum(ui - r, 0), np.minimum(ui + r + 1, W)
    y0, y1 = np.maximum(vi - r, 0), np.minimum(vi + r + 1, H)
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return (S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]) / area


def load_frame(gp, rp, max_side):
    gt_u8, rd_u8 = cr.load_rgb(gp), cr.load_rgb(rp)
    if gt_u8.shape != rd_u8.shape:
        gt_u8 = cv2.resize(gt_u8, (rd_u8.shape[1], rd_u8.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = rd_u8.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        size = (int(w * s), int(h * s))
        gt_u8 = cv2.resize(gt_u8, size, interpolation=cv2.INTER_AREA)
        rd_u8 = cv2.resize(rd_u8, size, interpolation=cv2.INTER_AREA)
    return gt_u8, rd_u8


def colormap(t, kind=cv2.COLORMAP_INFERNO):
    u8 = (np.clip(t, 0, 1) * 255).astype(np.uint8).reshape(-1, 1)
    return cv2.cvtColor(cv2.applyColorMap(u8, kind), cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float64) / 255.0


def set_colours(arr, rgb):
    out = arr.copy()
    for c in range(3):
        out[f"f_dc_{c}"] = ((rgb[:, c] - 0.5) / ig.C0).astype(out[f"f_dc_{c}"].dtype)
    for name in out.dtype.names:
        if name.startswith("f_rest_"):
            out[name] = 0
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, help="the model's point_cloud.ply")
    ap.add_argument("--cameras", required=True, help="the model's cameras.json")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--render", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=-1, help="only run the projection check on this frame index")
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame (faster)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames")
    ap.add_argument("--test-every", type=int, default=0, help="model trained with a held-out set: every Nth camera is test")
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--max-side", type=int, default=960, help="downscale images so the longest side is at most this")
    ap.add_argument("--map", choices=["abs", "dssim"], default="abs")
    ap.add_argument("--blur", type=float, default=2.0)
    ap.add_argument("--thresh", type=float, default=0.05, help="error above this counts as failed (for fail_frac)")
    ap.add_argument("--min-opacity", type=float, default=0.05, help="Gaussians fainter than this are not scored")
    ap.add_argument("--occluder-opacity", type=float, default=0.3, help="only Gaussians at least this opaque can hide others")
    ap.add_argument("--cell", type=int, default=4, help="depth-buffer cell size in pixels")
    ap.add_argument("--depth-tol", type=float, default=0.05, help="a Gaussian is visible if within this fraction of the nearest depth in its cell")
    ap.add_argument("--max-window", type=int, default=12, help="largest half-width (pixels) of the window read around a Gaussian")
    ap.add_argument("--min-views", type=int, default=3, help="Gaussians seen in fewer frames are treated as unseen")
    ap.add_argument("--colour-by", choices=["err", "fail", "views"], default="err")
    ap.add_argument("--worst-pct", type=float, default=5.0, help="export the worst this-percent of Gaussians separately")
    ig.add_threshold_args(ap)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    header, arr = ig.read_ply(args.ply)
    N = len(arr)
    pos_all = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    opac_all = (1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float64)))).astype(np.float32)
    scales = -np.sort(-np.exp(np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], 1).astype(np.float64)), axis=1)
    smid_all = scales[:, 1].astype(np.float32)  # footprint of a Gaussian ~ its middle axis (a needle is thin)
    sel = np.flatnonzero(opac_all >= args.min_opacity)
    pos, opac, smid = pos_all[sel], opac_all[sel], smid_all[sel]
    print(f"{N:,} Gaussians, {len(sel):,} scored (opacity >= {args.min_opacity:g})")

    cams = load_cameras(args.cameras)
    if args.test_every > 0:
        test_idx = {i for i in range(len(cams)) if i % args.test_every == 0}
        cams = [c for i, c in enumerate(cams) if (i in test_idx) == (args.split == "test")]
    pairs = cr.pair_files(args.gt, args.render)
    if args.limit:
        pairs, cams = pairs[: args.limit], cams[: args.limit]
    if len(pairs) != len(cams):
        sys.exit(f"error: {len(pairs)} frames but {len(cams)} cameras. If the model was trained with a held-out set "
                 f"use --test-every 8 --split train|test; otherwise check that cameras.json belongs to this model.")

    # ------------------------------------------------------------------ projection check
    if args.check >= 0:
        k = args.check
        if not 0 <= k < len(pairs):
            sys.exit(f"error: --check must be between 0 and {len(pairs) - 1}")
        gt_u8, _ = load_frame(pairs[k][0], pairs[k][1], args.max_side)
        H, W = gt_u8.shape[:2]
        cam = cams[k]
        if abs(W / H - cam["width"] / cam["height"]) / (W / H) > 0.01:
            print(f"WARNING: image aspect {W}x{H} differs from the camera's {cam['width']}x{cam['height']} - "
                  "wrong frame/camera pairing or a cropped image?")
        u, v, z, fx = project(pos, cam, W, H)
        _, vid = visible_ids(u, v, z, opac, W, H, args.cell, args.depth_tol, args.occluder_opacity)
        print(f"frame {k}: {len(vid):,} Gaussians project into the image and are visible "
              f"({100.0 * (z > NEAR).mean():.0f}% of scored Gaussians are in front of the camera)")
        sheet = gt_u8.copy()
        if len(vid):
            rng = np.random.default_rng(0)
            show = rng.permutation(vid)[:40000]
            d = z[show]
            col = (colormap((d - d.min()) / max(float(np.ptp(d)), 1e-9),
                            getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)) * 255).astype(np.uint8)
            for (x, y), c in zip(np.stack([u[show], v[show]], 1).astype(int), col):
                cv2.circle(sheet, (int(x), int(y)), 1, tuple(int(q) for q in c), -1)
        cv2.imwrite(str(out / f"check_{k:05d}.jpg"), cv2.cvtColor(np.concatenate([sheet, gt_u8], axis=1), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if "f_dc_0" in arr.dtype.names and len(vid) > 50:
            g = np.clip(0.5 + ig.C0 * np.stack([arr[f"f_dc_{c}"] for c in range(3)], 1)[sel][vid], 0, 1)
            px = gt_u8[np.clip(v[vid].astype(int), 0, H - 1), np.clip(u[vid].astype(int), 0, W - 1)].astype(np.float64) / 255.0
            lum = lambda x: x @ np.array([0.299, 0.587, 0.114])  # noqa: E731
            r = float(np.corrcoef(lum(g), lum(px))[0, 1])
            verdict = ("GOOD - projection matches the image" if r > 0.5 else
                       "DOUBTFUL - check the picture" if r > 0.3 else "BAD - cameras do not line up with the model")
            print(f"colour agreement r = {r:.2f}  ->  {verdict}")
            print("(r compares each Gaussian's own colour with the real pixel it lands on; occlusion and view-dependent "
                  "colour keep it below 1)")
        print(f"wrote {out / f'check_{k:05d}.jpg'} - left: projected Gaussians (coloured by depth) on the real frame, "
              "right: the real frame. The points should sit on the plants, with fruit points on fruit.")
        return

    # ------------------------------------------------------------------ full mapping
    pairs, cams = pairs[:: args.stride], cams[:: args.stride]
    Ns = len(sel)
    err_sum = np.zeros(Ns, np.float64)
    fail_sum = np.zeros(Ns, np.float64)
    n_views = np.zeros(Ns, np.int32)
    n_frus = np.zeros(Ns, np.int32)
    t0 = time.time()
    for k, ((gp, rp), cam) in enumerate(zip(pairs, cams)):
        gt_u8, rd_u8 = load_frame(gp, rp, args.max_side)
        H, W = gt_u8.shape[:2]
        e = fr.error_map(gt_u8.astype(np.float32) / 255.0, rd_u8.astype(np.float32) / 255.0, args.map, args.blur)
        S_e = cv2.integral(e)
        S_f = cv2.integral((e > args.thresh).astype(np.float32))
        u, v, z, fx = project(pos, cam, W, H)
        ids, vid = visible_ids(u, v, z, opac, W, H, args.cell, args.depth_tol, args.occluder_opacity)
        n_frus[ids] += 1
        if len(vid):
            ui, vi = u[vid].astype(np.int32), v[vid].astype(np.int32)
            r = np.clip(np.rint(smid[vid] * fx / z[vid]), 0, args.max_window).astype(np.int32)
            err_sum[vid] += window_mean(S_e, ui, vi, r, W, H)
            fail_sum[vid] += window_mean(S_f, ui, vi, r, W, H)
            n_views[vid] += 1
        if k == 0 or (k + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  frame {k + 1}/{len(pairs)}   {el:.0f}s elapsed, about {el / (k + 1) * (len(pairs) - k - 1):.0f}s left")

    err_mean = np.full(N, np.nan, np.float32)
    fail_frac = np.full(N, np.nan, np.float32)
    nv = np.zeros(N, np.int32)
    nf = np.zeros(N, np.int32)
    seen_s = n_views >= 1
    err_mean[sel[seen_s]] = (err_sum[seen_s] / n_views[seen_s]).astype(np.float32)
    fail_frac[sel[seen_s]] = (fail_sum[seen_s] / n_views[seen_s]).astype(np.float32)
    nv[sel], nf[sel] = n_views, n_frus
    np.savez_compressed(out / "gaussian_error.npz", err_mean=err_mean, fail_frac=fail_frac, n_views=nv, n_frustum=nf)

    seen = nv >= args.min_views
    lines = [f"model: {args.ply}", f"frames used: {len(pairs)} (stride {args.stride}); Gaussians: {N:,}",
             f"scored (opacity >= {args.min_opacity:g}): {len(sel):,};  seen in >= {args.min_views} frames: {int(seen.sum()):,} "
             f"({100.0 * seen.mean():.1f}% of all)"]
    if seen.sum() < 100:
        print("\n".join(lines))
        sys.exit("error: almost no Gaussians were seen - run --check first (cameras may not match the model)")
    q = np.percentile(err_mean[seen], [50, 90, 99])
    lines.append(f"err_mean over seen Gaussians: median {q[0]:.4f}, 90th pct {q[1]:.4f}, 99th pct {q[2]:.4f}")

    # ---- are the worst Gaussians the ones the 3D checks already flag?
    flags = ig.compute(arr, args)
    score = err_mean.copy()
    score[~seen] = -np.inf
    k_worst = max(1, int(round(args.worst_pct / 100.0 * seen.sum())))
    worst = np.zeros(N, bool)
    worst[np.argsort(-score)[:k_worst]] = True
    fewv = seen & (nv < np.percentile(nv[seen], 10))
    lines.append(f"\nworst {args.worst_pct:g}% by err_mean = {k_worst:,} Gaussians (err_mean >= {score[worst].min():.4f})")
    lines.append(f"{'property':34s} {'share of all seen':>18s} {'share of worst':>15s} {'ratio':>7s}")
    for name, m in (("long visible needles", flags["vis_long_needle"]), ("big + faint (haze candidates)", flags["big_faint"]),
                    ("sparse-region (floater/edge)", flags["isolated"]), ("fewest views (bottom 10%)", fewv)):
        a, b = float(m[seen].mean()), float(m[worst].mean())
        lines.append(f"{name:34s} {100 * a:17.2f}% {100 * b:14.2f}% {(b / a if a > 0 else float('nan')):7.1f}x")
    lines.append("ratio > 1 means that property is over-represented among the worst Gaussians (a hint, not proof).")
    print("\n".join(lines))
    open(out / "report.txt", "w").write("\n".join(lines) + "\n")

    # ---- recoloured models
    if "f_dc_0" not in arr.dtype.names:
        print("\nmodel has no f_dc_* colour fields, so no recoloured .ply was written (gaussian_error.npz and report.txt are saved)")
        return
    if args.colour_by == "views":
        t = nv / max(float(np.percentile(nv[seen], 95)), 1.0)
        rgb = colormap(t, cv2.COLORMAP_VIRIDIS)
    else:
        val = err_mean if args.colour_by == "err" else fail_frac
        lo, hi = np.percentile(val[seen], [5, 99])
        rgb = colormap((np.nan_to_num(val, nan=0.0) - lo) / max(float(hi - lo), 1e-9))
        rgb[~seen] = 0.45  # unseen / too few views: grey
    ig.write_ply(out / "error_by_gaussian.ply", header, set_colours(arr, rgb))
    red = np.tile(np.array([[1.0, 0.1, 0.1]]), (int(worst.sum()), 1))
    ig.write_ply(out / "worst_gaussians.ply", header, set_colours(arr[worst], red))
    print(f"\nwrote {out}/ : gaussian_error.npz, error_by_gaussian.ply (colour = {args.colour_by}; grey = seen in too few frames), "
          f"worst_gaussians.ply, report.txt")


if __name__ == "__main__":
    main()
