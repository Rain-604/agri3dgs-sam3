#!/usr/bin/env python3
"""defocus_blur.py - a Gaussian defocus (depth-dependent blur) layer for 3DGS TRAINING.

WHAT IT DOES
  Real lenses blur things that are not at the focus distance. If your training photos contain that blur, plain 3DGS
  tries to explain it with big, fuzzy Gaussians. The fix used by deblurring methods is to model the blur explicitly:

        loss = distance( Blur( render ), photo )          # training only
        at test time you render WITHOUT Blur -> sharp

  Here Blur is a spatially varying GAUSSIAN filter. Per pixel
        sigma(p) = sqrt( sigma_min^2 + ( k * | invdepth(p) - focus | )^2 )         [pixels]
  which is the thin-lens circle of confusion for a distant focus plane (blur grows with |1/z - 1/z_focus|), written for
  the INVERSE depth the 3DGS rasteriser returns. Only three scalars are learned (k, focus, sigma_min) - not an MLP -
  so the layer cannot quietly absorb geometry mistakes the way a per-Gaussian blur network can.

  Spatially varying blur is done by blurring the image with a small stack of Gaussians (sigma = 0, .75, 1.5, 3, 6, 12 px)
  and blending between the two nearest levels per pixel; that is differentiable w.r.t. sigma and needs NO CUDA changes.

  Equivalent view: adding sigma^2 to a Gaussian's 2D covariance (what the CUDA rasteriser already does with its fixed
  +0.3 px low-pass term, and what the per-Gaussian deblurring methods learn) is the same operation on a single splat.

WHEN IT IS WORTH USING
  Only if blur_specular_diagnose.py says the training photos are soft. Use mode="uniform" first: if the learned sigma
  stays below ~0.5 px the photos are sharp and this layer has nothing to learn (it will not invent blur).

HOW TO PLUG IT INTO graphdeco-inria train.py   (sketch - adapt names to your copy)
    from defocus_blur import DepthDefocus
    defocus = DepthDefocus(mode="depth").cuda()
    defocus_opt = torch.optim.Adam(defocus.parameters(), lr=5e-3)
    first = True
    ...inside the loop, after render_pkg = render(...):
        image, invdepth = render_pkg["render"], render_pkg["depth"]        # inverse depth; newer repo versions return it
        if iteration > 1000:                                               # let the geometry form first
            if first: defocus.init_from_depth(invdepth); first = False
            image = defocus(image, invdepth)                               # detaches depth by default
        loss = ...(image, gt_image)... + 0.01 * defocus.regulariser()      # keeps sigma small unless needed
        loss.backward(); ...gaussians.optimizer.step()...; defocus_opt.step(); defocus_opt.zero_grad()
    log every few hundred iterations:  defocus.report()
  Test-time renders do NOT call defocus. For fair metrics compare Blur(render) with the photo.

GUARDRAILS
  * depth is detached (detach_depth=True) so the model cannot change blur by moving geometry.
  * the regulariser stops "blur everything" from being a cheap way to lower the loss.
  * the blur is applied after compositing (gather model): a sharp foreground can leak a halo into a blurry background.
    That is acceptable for a training-time loss, not for a physical simulation.
  * the scene scale is arbitrary (COLMAP units), so k and focus only mean something relative to each other.

SELF-TEST      python defocus_blur.py --selftest
  numpy part (always): checks the stack-blend against brute-force per-pixel Gaussians, recovers known (k, focus, sigma_min),
  and checks it does NOT invent blur when the photo is sharp.
  torch part (if torch is installed): parity with the numpy reference + recovery by gradient descent.
  The torch part was NOT run by the author (no torch in the build sandbox) - run the self-test in your own environment.
"""
import argparse
import math
import sys

import numpy as np

LEVELS = (0.0, 0.75, 1.5, 3.0, 6.0, 12.0)


# ====================================================================================== numpy reference (tested)
def gaussian_kernel_1d(sigma, truncate=3.0):
    if sigma <= 1e-6:
        return np.ones(1, np.float32)
    r = int(math.ceil(truncate * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def gaussian_blur_np(img, sigma):
    """Separable Gaussian, replicate border. img: HxWxC float32."""
    import cv2
    if sigma <= 1e-6:
        return img.copy()
    k = gaussian_kernel_1d(sigma)
    return cv2.sepFilter2D(img, -1, k, k, borderType=cv2.BORDER_REPLICATE)


def sigma_map_np(invdepth, k, focus, sigma_min, sigma_max=LEVELS[-1]):
    s = np.sqrt(sigma_min ** 2 + (k * np.abs(invdepth - focus)) ** 2 + 1e-12)
    return np.clip(s, 0.0, sigma_max).astype(np.float32)


def blend_weights_np(sigma_map, levels=LEVELS):
    """(L,H,W) weights: linear interpolation between the two neighbouring sigma levels; sums to 1 per pixel."""
    lv = np.asarray(levels, np.float32)
    s = np.clip(sigma_map, 0.0, lv[-1])
    L = len(lv)
    ws = []
    for j in range(L):
        cand = []
        if j < L - 1:
            cand.append((lv[j + 1] - s) / (lv[j + 1] - lv[j]))
        if j > 0:
            cand.append((s - lv[j - 1]) / (lv[j] - lv[j - 1]))
        w = cand[0] if len(cand) == 1 else np.minimum(cand[0], cand[1])
        ws.append(np.clip(w, 0.0, 1.0))
    return np.stack(ws, 0)


def layered_blur_np(img, sigma_map, levels=LEVELS):
    stack = [gaussian_blur_np(img, float(s)) for s in levels]
    w = blend_weights_np(sigma_map, levels)
    out = np.zeros_like(img)
    for j in range(len(levels)):
        out += w[j][..., None] * stack[j]
    return out


def exact_gather_blur_np(img, sigma_map, truncate=3.0):
    """Brute force: every pixel gets its own Gaussian window. Slow - for tests on small images only."""
    H, W, C = img.shape
    R = int(math.ceil(truncate * float(sigma_map.max()))) + 1
    pad = np.pad(img, ((R, R), (R, R), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for y in range(H):
        for x in range(W):
            s = float(sigma_map[y, x])
            if s <= 1e-6:
                out[y, x] = img[y, x]
                continue
            r = int(math.ceil(truncate * s))
            g = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
            g /= g.sum()
            win = pad[y + R - r:y + R + r + 1, x + R - r:x + R + r + 1]
            out[y, x] = np.einsum("i,j,ijc->c", g, g, win)
    return out


def psnr_np(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-12 else float(10 * np.log10(1.0 / mse))


# ====================================================================================== torch module (mirrors numpy)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:  # torch is optional so the numpy self-test still runs
    HAS_TORCH = False

if HAS_TORCH:

    def gaussian_blur_t(x, sigma):
        """x: (B,C,H,W). Separable Gaussian with replicate border, same kernel/truncation as the numpy reference."""
        if sigma <= 1e-6:
            return x
        r = int(math.ceil(3.0 * sigma))
        t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (t / sigma) ** 2)
        k = k / k.sum()
        C = x.shape[1]
        kh = k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous()
        kv = k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kh, groups=C)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kv, groups=C)
        return x

    def blend_weights_t(sigma_map, levels):
        """sigma_map (B,1,H,W) -> weights (B,L,H,W); identical maths to blend_weights_np."""
        lv = [float(v) for v in levels]
        s = sigma_map.clamp(0.0, lv[-1])
        L = len(lv)
        ws = []
        for j in range(L):
            cand = []
            if j < L - 1:
                cand.append((lv[j + 1] - s) / (lv[j + 1] - lv[j]))
            if j > 0:
                cand.append((s - lv[j - 1]) / (lv[j] - lv[j - 1]))
            w = cand[0] if len(cand) == 1 else torch.minimum(cand[0], cand[1])
            ws.append(w.clamp(0.0, 1.0))
        return torch.cat(ws, dim=1)

    class DepthDefocus(nn.Module):
        """Training-time Gaussian defocus. image: (C,H,W) or (B,C,H,W) in [0,1]; invdepth: (1,H,W) or (B,1,H,W)."""

        def __init__(self, k_init=2.0, focus_init=0.5, sigma_min_init=0.3, levels=LEVELS,
                     mode="depth", detach_depth=True, gamma=1.0):
            super().__init__()
            assert mode in ("depth", "uniform")
            self.mode, self.detach_depth, self.gamma = mode, detach_depth, float(gamma)
            self.levels = tuple(float(v) for v in levels)
            self.log_k = nn.Parameter(torch.tensor(math.log(k_init)))
            self.focus = nn.Parameter(torch.tensor(float(focus_init)))
            self.log_smin = nn.Parameter(torch.tensor(math.log(sigma_min_init)))
            self._sigma = None

        @torch.no_grad()
        def init_from_depth(self, invdepth):
            valid = invdepth[invdepth > 0]
            if valid.numel():
                self.focus.fill_(float(valid.median()))

        def sigma_map(self, invdepth):
            smin = self.log_smin.exp()
            if self.mode == "uniform":
                s = smin * torch.ones_like(invdepth)
            else:
                k = self.log_k.exp()
                s = torch.sqrt(smin ** 2 + (k * (invdepth - self.focus).abs()) ** 2 + 1e-12)
            return s.clamp(max=self.levels[-1])

        def forward(self, image, invdepth=None, force=False):
            if not (self.training or force):
                return image
            single = image.dim() == 3
            x = image.unsqueeze(0) if single else image
            if invdepth is None:
                d = torch.zeros_like(x[:, :1])
            else:
                d = invdepth.unsqueeze(0) if invdepth.dim() == 3 else invdepth
                d = d.detach() if self.detach_depth else d
            sigma = self.sigma_map(d)
            self._sigma = sigma
            if self.gamma != 1.0:                       # optional: blur in (approximately) linear light
                x = x.clamp(min=0.0) ** self.gamma
            stack = torch.stack([gaussian_blur_t(x, s) for s in self.levels], dim=1)       # B,L,C,H,W
            w = blend_weights_t(sigma, self.levels).unsqueeze(2)                            # B,L,1,H,W
            out = (w * stack).sum(dim=1)
            if self.gamma != 1.0:
                out = out.clamp(min=1e-6) ** (1.0 / self.gamma)
            return out.squeeze(0) if single else out

        def regulariser(self):
            """mean sigma of the last forward pass (pixels); add a small multiple to the loss."""
            return self._sigma.mean() if self._sigma is not None else torch.zeros((), device=self.log_k.device)

        @torch.no_grad()
        def report(self):
            ms = float(self._sigma.mean()) if self._sigma is not None else float("nan")
            p9 = float(torch.quantile(self._sigma.flatten()[:1_000_000].float(), 0.95)) if self._sigma is not None else float("nan")
            print(f"[defocus] mode={self.mode} k={float(self.log_k.exp()):.3f} focus={float(self.focus):.4f} "
                  f"sigma_min={float(self.log_smin.exp()):.3f}px   mean sigma={ms:.3f}px  p95 sigma={p9:.3f}px")

    def saturation_mask_t(gt, v=0.92, dilate=9):
        """Cheap alternative for specular highlights: weight 0 on (dilated) saturated pixels, 1 elsewhere.
        gt (C,H,W) -> (1,H,W). Use:  l1 = (mask * (image - gt).abs()).sum() / (mask.sum() * 3 + 1e-6)"""
        sat = (gt.max(dim=0, keepdim=True).values >= v).float().unsqueeze(0)
        sat = F.max_pool2d(sat, kernel_size=dilate | 1, stride=1, padding=(dilate | 1) // 2)
        return (1.0 - sat).squeeze(0)


# ====================================================================================== self-tests
def _make_scene(h=64, w=96, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    tex = cv2.resize(rng.random((h // 4, w // 4, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(tex * 0.7 + 0.15, 0, 1).astype(np.float32)
    cv2.rectangle(img, (10, 10), (45, 50), (0.95, 0.2, 0.2), -1)
    cv2.circle(img, (70, 30), 16, (0.2, 0.9, 0.3), -1)
    cv2.line(img, (0, 55), (95, 40), (1, 1, 1), 1)
    inv = np.tile(np.linspace(0.15, 1.0, w, dtype=np.float32), (h, 1))
    inv[18:46, 60:85] = 0.95                                          # a near object
    return np.ascontiguousarray(img), inv


def selftest_np():
    from scipy.optimize import least_squares
    img, inv = _make_scene()
    ok = True

    print("[np] weights sum to 1:", end=" ")
    wsum = blend_weights_np(np.random.default_rng(1).random((20, 30)).astype(np.float32) * 14, LEVELS).sum(0)
    good = bool(np.allclose(wsum, 1.0, atol=1e-5)); ok &= good; print(good)

    k_t, f_t, s_t = 6.0, 0.55, 0.5
    smap = sigma_map_np(inv, k_t, f_t, s_t)
    print(f"[np] true sigma range {smap.min():.2f}..{smap.max():.2f} px")
    target = exact_gather_blur_np(img, smap)
    approx = layered_blur_np(img, smap)
    p = psnr_np(approx, target)
    print(f"[np] stack-blend vs brute-force per-pixel Gaussian: PSNR {p:.1f} dB   (sharp image vs target: {psnr_np(img, target):.1f} dB)")
    good = p > 38.0; ok &= good; print("     ->", "OK" if good else "TOO INACCURATE")

    def fit(tgt, x0):
        def res(x):
            s = sigma_map_np(inv, math.exp(x[0]), x[1], math.exp(x[2]))
            return (layered_blur_np(img, s) - tgt).ravel()
        r = least_squares(res, x0, diff_step=1e-2, max_nfev=60)
        return math.exp(r.x[0]), r.x[1], math.exp(r.x[2])

    k, f, sm = fit(target, np.array([math.log(1.0), float(np.median(inv)), math.log(0.3)]))
    print(f"[np] recover  true (k={k_t}, focus={f_t}, sigma_min={s_t})  ->  got (k={k:.2f}, focus={f:.3f}, sigma_min={sm:.2f})")
    good = abs(k - k_t) / k_t < 0.2 and abs(f - f_t) < 0.05 and abs(sm - s_t) < 0.25
    ok &= good; print("     ->", "OK" if good else "NOT RECOVERED")

    k0, f0, s0 = fit(img.copy(), np.array([math.log(2.0), float(np.median(inv)), math.log(0.5)]))
    s_null = sigma_map_np(inv, k0, f0, s0)
    print(f"[np] NULL test (photo is sharp): mean fitted sigma = {s_null.mean():.2f} px  (should be small: it must not invent blur)")
    good = s_null.mean() < 0.5; ok &= good; print("     ->", "OK" if good else "INVENTED BLUR")

    tgt_u = exact_gather_blur_np(img, np.full(inv.shape, 2.0, np.float32))
    def res_u(x):
        return (layered_blur_np(img, np.full(inv.shape, math.exp(x[0]), np.float32)) - tgt_u).ravel()
    ru = least_squares(res_u, np.array([math.log(0.7)]), diff_step=1e-2, max_nfev=40)
    print(f"[np] uniform blur true sigma 2.00 -> got {math.exp(ru.x[0]):.2f}")
    good = abs(math.exp(ru.x[0]) - 2.0) < 0.15; ok &= good; print("     ->", "OK" if good else "NOT RECOVERED")
    return ok


def selftest_torch():
    if not HAS_TORCH:
        print("[torch] not installed here - skipped. Run this self-test in your own training environment.")
        return None
    img, inv = _make_scene()
    ok = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(img).permute(2, 0, 1).to(dev)
    d = torch.from_numpy(inv)[None].to(dev)
    m = DepthDefocus(k_init=6.0, focus_init=0.55, sigma_min_init=0.5).to(dev).train()
    with torch.no_grad():
        out_t = m(x, d).permute(1, 2, 0).cpu().numpy()
    s_np = sigma_map_np(inv, 6.0, 0.55, 0.5)
    out_np = layered_blur_np(img, s_np)
    diff = float(np.abs(out_t - out_np).max())
    print(f"[torch] parity with numpy reference: max |diff| = {diff:.2e}")
    good = diff < 1e-3; ok &= good; print("        ->", "OK" if good else "MISMATCH")

    target = torch.from_numpy(exact_gather_blur_np(img, s_np)).permute(2, 0, 1).to(dev)
    m2 = DepthDefocus(k_init=1.0, focus_init=float(np.median(inv)), sigma_min_init=0.3).to(dev).train()
    opt = torch.optim.Adam(m2.parameters(), lr=3e-2)
    for it in range(400):
        opt.zero_grad()
        loss = (m2(x, d) - target).abs().mean()
        loss.backward()
        opt.step()
    k, f, sm = float(m2.log_k.exp()), float(m2.focus), float(m2.log_smin.exp())
    print(f"[torch] recover true (k=6.0, focus=0.55, sigma_min=0.5) -> got (k={k:.2f}, focus={f:.3f}, sigma_min={sm:.2f}), final L1 {float(loss):.4f}")
    good = abs(k - 6.0) / 6.0 < 0.25 and abs(f - 0.55) < 0.06
    ok &= good; print("        ->", "OK" if good else "NOT RECOVERED (try more iterations / lower lr)")
    m2.eval()
    same = bool(torch.equal(m2(x, d), x))
    print(f"[torch] eval() bypasses the blur: {same}")
    ok &= same
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if not args.selftest:
        ap.print_help()
        return
    a = selftest_np()
    b = selftest_torch()
    print("\nRESULT: numpy", "PASS" if a else "FAIL", "| torch", "skipped" if b is None else ("PASS" if b else "FAIL"))
    sys.exit(0 if a and b is not False else 1)


if __name__ == "__main__":
    main()
