#!/usr/bin/env python3
"""prune_gaussians.py - remove bad 3D Gaussians from a trained 3DGS .ply WITHOUT touching any training image.

Filters (each reported separately, then combined):
  1  near-camera floaters   a Gaussian closer than --min_camera_distance to any (training) camera
  2  colour disagreement    an OPAQUE, VISIBLE Gaussian whose colour disagrees with the GT pixel it lands on, in more
                            than --bad_view_frac of the >= --min_views cameras that see it (CIELAB distance)
  3  over-bright outliers   fitted colour brighter than white (UNCLIPPED) AND (low opacity OR view-inconsistent OR
                            colour-disagreeing).  Saturation is OFF by default (red fruit is legitimately saturated).

Output keeps the exact .ply header and dtypes (only the vertex count changes).

  python prune_gaussians.py --ply_path M/point_cloud/iteration_30000/point_cloud.ply \
      --colmap_dir DATA/sparse/0 --images_dir DATA/images --output_path M_pruned/point_cloud.ply \
      --exclude_test llff            # do not use held-out views to decide what to delete

Approximations to know about: visibility is a centre-only z-buffer (conservative), the Gaussian colour is compared
with the GT pixel (a real pixel is a blend of several Gaussians, so only opaque Gaussians are judged), and
distortion is ignored (use undistorted images, as 3DGS does). transforms.json is not supported (COLMAP only).
"""
import argparse, json, struct
from pathlib import Path
import numpy as np
import cv2

C0 = 0.28209479177387814
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4",
             "uint": "<u4", "uint32": "<u4"}


# ----------------------------------------------------------------------------- ply (schema preserved)
def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise SystemExit("error: no end_header in ply")
            header.append(line)
            if line.strip() == b"end_header":
                break
        txt = [l.decode("ascii").strip() for l in header]
        if "format binary_little_endian 1.0" not in txt:
            raise SystemExit("error: only binary_little_endian ply files are supported")
        n, props, in_v = None, [], False
        for l in txt:
            p = l.split()
            if p[:2] == ["element", "vertex"]:
                n, in_v = int(p[2]), True
            elif p[0] == "element":
                in_v = False
            elif p[0] == "property" and in_v:
                props.append((p[2], PLY_TYPES[p[1]]))
        data = np.fromfile(f, dtype=np.dtype(props), count=n)
    return header, data


def write_ply(path, header, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for l in header:
            if l.startswith(b"element vertex"):
                l = f"element vertex {len(data)}\n".encode("ascii")
            f.write(l)
        f.write(np.ascontiguousarray(data).tobytes())


# ----------------------------------------------------------------------------- colmap
NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
NAMES = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "RADIAL": 3, "OPENCV": 4, "OPENCV_FISHEYE": 5,
         "FULL_OPENCV": 6, "FOV": 7, "SIMPLE_RADIAL_FISHEYE": 8, "RADIAL_FISHEYE": 9, "THIN_PRISM_FISHEYE": 10}
SINGLE_F = {0, 2, 3, 8, 9}


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def intr(model, params):
    p = list(params)
    if model in SINGLE_F:
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]


def read_colmap(d):
    d = Path(d)
    cams, imgs = {}, []
    if (d / "cameras.bin").exists():
        with open(d / "cameras.bin", "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
                par = struct.unpack("<" + "d" * NPARAMS[model], f.read(8 * NPARAMS[model]))
                cams[cid] = (model, w, h, par)
        with open(d / "images.bin", "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                iid = struct.unpack("<i", f.read(4))[0]
                q = struct.unpack("<4d", f.read(32))
                t = struct.unpack("<3d", f.read(24))
                cid = struct.unpack("<i", f.read(4))[0]
                name = b""
                while True:
                    c = f.read(1)
                    if c == b"\x00":
                        break
                    name += c
                npts = struct.unpack("<Q", f.read(8))[0]
                f.seek(24 * npts, 1)
                imgs.append((name.decode(), q, t, cid))
    elif (d / "cameras.txt").exists():
        for l in open(d / "cameras.txt"):
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            cams[int(p[0])] = (NAMES[p[1]], int(p[2]), int(p[3]), tuple(map(float, p[4:])))
        lines = [l for l in open(d / "images.txt") if not l.startswith("#")]
        for i in range(0, len(lines) - 1, 2):
            p = lines[i].split()
            imgs.append((p[9], tuple(map(float, p[1:5])), tuple(map(float, p[5:8])), int(p[8])))
    else:
        raise SystemExit(f"error: no cameras.bin / cameras.txt in {d}")
    out = []
    for name, q, t, cid in imgs:
        model, w, h, par = cams[cid]
        fx, fy, cx, cy = intr(model, par)
        R = qvec2rot(q)
        t = np.array(t)
        out.append(dict(name=name, R=R, t=t, C=-R.T @ t, fx=fx, fy=fy, cx=cx, cy=cy, w=w, h=h, model=model))
    out.sort(key=lambda c: c["name"])          # same order 3DGS uses to pick its test views
    return out


def split_flags(n, mode, hold=8):
    """True = a held-out view that must NOT be used to decide what to prune."""
    i = np.arange(n)
    if mode == "none":
        return np.zeros(n, bool)
    if mode == "llff":
        return i % hold == 0
    if mode == "block":                         # matches the dataset_readers patch: test 18..21, buffer 14..25 of 40
        return (i % 40 >= 14) & (i % 40 < 26)
    raise SystemExit("bad --exclude_test")


# ----------------------------------------------------------------------------- colour
def sh_to_rgb(dc, rest, dirs, deg=3):
    """3DGS convention: rest is channel-major (N, 3*15)."""
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
          -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
    res = C0 * dc
    if rest is not None and rest.shape[1] >= 9:
        r = rest.reshape(len(dc), 3, -1)
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        res = res - C1 * y * r[:, :, 0] + C1 * z * r[:, :, 1] - C1 * x * r[:, :, 2]
        if r.shape[2] >= 8:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            res = (res + C2[0] * xy * r[:, :, 3] + C2[1] * yz * r[:, :, 4] + C2[2] * (2 * zz - xx - yy) * r[:, :, 5]
                   + C2[3] * xz * r[:, :, 6] + C2[4] * (xx - yy) * r[:, :, 7])
            if r.shape[2] >= 15:
                res = (res + C3[0] * y * (3 * xx - yy) * r[:, :, 8] + C3[1] * xy * z * r[:, :, 9]
                       + C3[2] * y * (4 * zz - xx - yy) * r[:, :, 10]
                       + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * r[:, :, 11]
                       + C3[4] * x * (4 * zz - xx - yy) * r[:, :, 12] + C3[5] * z * (xx - yy) * r[:, :, 13]
                       + C3[6] * x * (xx - 3 * yy) * r[:, :, 14])
    return np.clip(res + 0.5, 0, None)


def rgb2lab(c):
    c = np.clip(c, 0, 1).astype(np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def find_image(images_dir, name):
    p = Path(images_dir) / name
    if p.exists():
        return p
    for q in Path(images_dir).glob(Path(name).stem + ".*"):
        return q
    return None


def pct(x, qs=(50, 90, 99)):
    return " ".join(f"p{q}={np.percentile(x, q):.3g}" for q in qs) if len(x) else "(none)"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply_path", required=True)
    ap.add_argument("--colmap_dir", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--exclude_test", default="llff", choices=["none", "llff", "block"],
                    help="views not used to decide pruning (default llff = every 8th, as 3DGS --eval)")
    ap.add_argument("--min_camera_distance", type=float, default=None, help="absolute, scene units (overrides the fraction)")
    ap.add_argument("--min_camera_distance_frac", type=float, default=0.02, help="fraction of scene radius (default 0.02)")
    ap.add_argument("--use_extent", action="store_true", help="subtract 3*largest scale from the distance")
    ap.add_argument("--color_mode", default="sh", choices=["dc", "sh"], help="Gaussian colour: base only, or view-dependent SH")
    ap.add_argument("--max_color_error", type=float, default=35.0, help="CIELAB distance counted as a disagreement")
    ap.add_argument("--lab_l_weight", type=float, default=0.5, help="<1 makes the test mostly about hue (robust to exposure)")
    ap.add_argument("--bad_view_frac", type=float, default=0.6)
    ap.add_argument("--min_views", type=int, default=3)
    ap.add_argument("--obs_opacity", type=float, default=0.3, help="only Gaussians this opaque are judged / occlude")
    ap.add_argument("--zbuf_tol", type=float, default=0.03, help="relative depth tolerance of the visibility test")
    ap.add_argument("--max_brightness", type=float, default=1.1, help="UNCLIPPED max(R,G,B) of the base colour")
    ap.add_argument("--max_saturation", type=float, default=None, help="OFF by default; will delete strawberries")
    ap.add_argument("--min_opacity", type=float, default=0.05)
    ap.add_argument("--max_view_var", type=float, default=0.03, help="variance of GT colour across views (sum of RGB)")
    ap.add_argument("--bright_alone", action="store_true", help="filter 3 without the second condition")
    ap.add_argument("--prune_low_view", action="store_true", help="also remove opaque Gaussians seen by < min_views cameras")
    ap.add_argument("--max_width", type=int, default=1024)
    ap.add_argument("--save_removed", default=None, help="write the removed Gaussians to this .ply for inspection")
    ap.add_argument("--dry_run", action="store_true", help="report only, write nothing")
    a = ap.parse_args()

    header, data = read_ply(a.ply_path)
    N = len(data)
    names = data.dtype.names
    for need in ("x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"):
        if need not in names:
            raise SystemExit(f"error: property {need} missing: not a 3DGS ply")
    P = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    dc = np.stack([data[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64)
    nrest = len([n for n in names if n.startswith("f_rest_")])
    rest = np.stack([data[f"f_rest_{i}"] for i in range(nrest)], 1).astype(np.float64) if nrest else None
    op = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    sc = np.exp(np.stack([data[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)).max(1)
    rgb_unc = 0.5 + C0 * dc                                   # NOT clipped: needed to see "brighter than white"
    cams = read_colmap(a.colmap_dir)
    held = split_flags(len(cams), a.exclude_test)
    used = [c for c, h in zip(cams, held) if not h]
    if len(used) < 2:
        raise SystemExit("error: fewer than 2 usable cameras")
    centres = np.array([c["C"] for c in used])
    radius = np.linalg.norm(centres - centres.mean(0), axis=1).max() * 1.1
    mind = a.min_camera_distance if a.min_camera_distance is not None else a.min_camera_distance_frac * radius
    print(f"{N} Gaussians, {len(cams)} cameras ({len(cams) - len(used)} held out, {len(used)} used), scene radius {radius:.4g}")
    if any(c["model"] not in (0, 1) for c in cams):
        print("warning: cameras have a distortion model; this script ignores distortion (use undistorted images)")

    # ---- filter 1: near-camera floaters
    dmin = np.full(N, np.inf)
    for s in range(0, N, 500000):
        d = np.linalg.norm(P[s:s + 500000, None, :] - centres[None], axis=2).min(1)
        dmin[s:s + 500000] = d
    eff = dmin - 3 * sc if a.use_extent else dmin
    f1 = eff < mind
    print(f"\n[1] distance to nearest camera: {pct(dmin, (0.1, 1, 50))}   threshold {mind:.4g}  -> {f1.sum()} flagged")

    # ---- filter 2: multi-view colour disagreement (opaque + visible only)
    n_obs = np.zeros(N, np.int32)
    n_bad = np.zeros(N, np.int32)
    sum_de = np.zeros(N)
    s1 = np.zeros((N, 3), np.float32)
    s2 = np.zeros((N, 3), np.float32)
    opaque = op >= a.obs_opacity
    used_names = 0
    for k, c in enumerate(used):
        ip = find_image(a.images_dir, c["name"])
        if ip is None:
            continue
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h0, w0 = im.shape[:2]
        if w0 > a.max_width:
            im = cv2.resize(im, (a.max_width, int(round(h0 * a.max_width / w0))), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        im = cv2.blur(im.astype(np.float32) / 255.0, (5, 5))
        sx, sy = w / c["w"], h / c["h"]
        Xc = P @ c["R"].T + c["t"]
        z = Xc[:, 2]
        ok = (z > 1e-6) & opaque
        idx = np.where(ok)[0]
        zz = z[idx]
        u = (c["fx"] * sx * Xc[idx, 0] / zz + c["cx"] * sx).astype(np.int64)
        v = (c["fy"] * sy * Xc[idx, 1] / zz + c["cy"] * sy).astype(np.int64)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx, zz, u, v = idx[inb], zz[inb], u[inb], v[inb]
        if len(idx) == 0:
            continue
        gw, gh = w // 2 + 1, h // 2 + 1
        cell = (v // 2) * gw + (u // 2)
        order = np.argsort(zz)
        uq, first = np.unique(cell[order], return_index=True)
        zg = np.full(gw * gh, 1e30, np.float32)
        zg[uq] = zz[order][first]
        zg = cv2.erode(zg.reshape(gh, gw), np.ones((3, 3), np.uint8)).ravel()   # conservative around nearer points
        vis = zz <= zg[cell] * (1 + a.zbuf_tol)
        idx, u, v = idx[vis], u[vis], v[vis]
        if len(idx) == 0:
            continue
        if a.color_mode == "sh":
            dirs = P[idx] - c["C"]
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
            gcol = sh_to_rgb(dc[idx], None if rest is None else rest[idx], dirs)
        else:
            gcol = rgb_unc[idx]
        gt = im[v, u]
        lg, lt = rgb2lab(gcol), rgb2lab(gt)
        de = np.sqrt((a.lab_l_weight * (lg[:, 0] - lt[:, 0])) ** 2 + (lg[:, 1] - lt[:, 1]) ** 2 + (lg[:, 2] - lt[:, 2]) ** 2)
        n_obs[idx] += 1
        n_bad[idx] += (de > a.max_color_error)
        sum_de[idx] += de
        s1[idx] += gt
        s2[idx] += gt * gt
        used_names += 1
        if (k + 1) % 20 == 0:
            print(f"    ... {k + 1}/{len(used)} cameras")
    if used_names == 0:
        raise SystemExit(f"error: no image from {a.images_dir} matched the COLMAP names (e.g. {used[0]['name']})")
    seen = n_obs >= a.min_views
    mean_de = np.where(n_obs > 0, sum_de / np.maximum(n_obs, 1), 0)
    frac_bad = np.where(n_obs > 0, n_bad / np.maximum(n_obs, 1), 0)
    f2 = seen & (frac_bad > a.bad_view_frac)
    var = np.where(n_obs > 0, (s2 / np.maximum(n_obs, 1)[:, None] - (s1 / np.maximum(n_obs, 1)[:, None]) ** 2).sum(1), 0)
    f2b = opaque & (n_obs < a.min_views)
    print(f"[2] judged (opaque, seen in >= {a.min_views} views): {seen.sum()} of {N}; mean colour error among them: {pct(mean_de[seen])}")
    print(f"    -> {f2.sum()} flagged (bad in > {a.bad_view_frac:.0%} of their views, error > {a.max_color_error:g})")
    print(f"    opaque Gaussians seen in < {a.min_views} views (floater-like; removed only with --prune_low_view): {f2b.sum()}")
    if a.prune_low_view:
        f2 = f2 | f2b

    # ---- filter 3: over-bright / saturated outliers (point level)
    V = np.clip(rgb_unc, 0, None).max(1)
    S = (V - np.clip(rgb_unc, 0, None).min(1)) / np.maximum(V, 1e-6)
    bright = V > a.max_brightness
    if a.max_saturation is not None:
        bright = bright | (S > a.max_saturation)
    support = (op < a.min_opacity) | f2 | (seen & (var > a.max_view_var))
    f3 = bright if a.bright_alone else (bright & support)
    print(f"[3] base colour V (unclipped): {pct(V, (50, 99, 99.9))}; candidates {bright.sum()} "
          f"({(bright & ~support).sum()} kept because opaque and consistent) -> {f3.sum()} flagged")

    rem = f1 | f2 | f3
    keep = ~rem
    print("\n==== summary ====")
    print(f"initial {N}")
    for nm, f in (("near-camera", f1), ("colour disagreement", f2), ("brightness/saturation", f3)):
        print(f"  {nm:24s}{f.sum():>9d}  ({f.mean() * 100:.2f}%)")
    print(f"  overlaps: 1&2 {(f1 & f2).sum()}, 1&3 {(f1 & f3).sum()}, 2&3 {(f2 & f3).sum()}, all three {(f1 & f2 & f3).sum()}")
    print(f"  removed (union)         {rem.sum():>9d}  ({rem.mean() * 100:.2f}%)")
    print(f"remaining {keep.sum()}")
    if rem.mean() > 0.2:
        print("warning: more than 20% removed; thresholds are probably too aggressive. Check the percentiles above.")
    report = dict(initial=int(N), near_camera=int(f1.sum()), color=int(f2.sum()), bright=int(f3.sum()),
                  removed=int(rem.sum()), remaining=int(keep.sum()), thresholds=vars(a), min_camera_distance_used=float(mind))
    if not a.dry_run:
        write_ply(a.output_path, header, data[keep])
        Path(a.output_path).with_suffix(".prune_report.json").write_text(json.dumps(report, indent=1, default=str))
        print(f"wrote {a.output_path}")
        if a.save_removed:
            write_ply(a.save_removed, header, data[rem])
            print(f"wrote removed Gaussians to {a.save_removed}")


if __name__ == "__main__":
    main()
