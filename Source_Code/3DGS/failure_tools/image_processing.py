r"""
Selective bright- AND dark-region normalization in perceptual OKLab color space,
edge-aware bloom suppression, 3DGS-safe masking, and failure-mode grouping.

  --profile human   Natural viewing. Computes unclipped-only scene statistics (BR-1),
                    maps peaks smoothly to --max-lum via an analytically solved C1
                    soft-knee curve in OKLab (BR-2/BR-5), couples highlight dimming
                    with balanced shadow lifting (BR-3), applies two-tier bright
                    handling with optional --clip-cap and --export-inpaint-masks
                    (BR-4), suppresses optical bloom halos around clipped cores
                    (BR-6), and preserves mid-tones and black borders bit-for-bit.

  --profile 3dgs    Multi-view / 3DGS safe. Disables all spatial filtering, bloom
                    feathering, chroma fill, and inpaint mask export. Computes one
                    pooled (dark_thr, bright_thr) pair on TRAIN frames only using
                    unclipped-only statistics, applies a strictly pointwise monotone
                    OKLab curve, writes COLMAP-layout masks, preserves LLFF holdout
                    frames, and supports failure-mode triage.

Example (human viewing):
    python image_processing.py --profile human \
        --input /path/to/scene/images --out /path/to/output \
        --max-lum 0.65 --shadow-lift 0.45 --export-inpaint-masks

Example (3DGS pipeline):
    python image_processing.py --profile 3dgs \
        --input /path/to/scene/images --output /path/to/scene_norm/images \
        --holdout llff --compare 6 --write_masks --group-failures

Self-test:
    python image_processing.py --self-test
"""
import argparse
import csv
import datetime
import json
import math
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Cfg:
    profile: str = "human"

    # --- Bright-region (highlight) settings ---
    max_lum: Optional[float] = 0.65         # Explicit peak ceiling in OKLab L (human default 0.65)
    max_lum_delta: Optional[float] = None   # Dynamic ceiling: clip(median + delta, bright_thr + 0.05, 0.85)
    alpha: Optional[float] = None           # Optional explicit soft-knee slope override (0..1)
    knee: float = 0.075                     # Half-width of C1 smooth blend around bright_thr
    thr_shift: float = 0.04                 # bright_thr = auto_bright - thr_shift
    thr_floor: float = 0.50
    thr_ceil: float = 0.68                  # Unclipped-only ceiling keeping bright_thr in [0.50, 0.68]
    chroma_exp: float = 1.0                 # Bright chroma scale = gain ** chroma_exp (1.0 = exact hue lock)
    unclipped_rgb_thr: int = 250            # BR-1: min(RGB) < 250 defines unclipped statistics pixels

    # --- Dark-region (shadow) settings ---
    shadow_lift: float = 0.45               # Shadow lift strength: 0.0 = off, 0.45 = balanced, 0.85 = strong
    dark_thr_floor: float = 0.14            # Minimum dark threshold
    dark_thr_ceil: float = 0.36             # Maximum dark threshold (keeps mid-tones around 0.40+ untouched)
    dark_chroma_exp: float = 0.45           # Gentle chroma scaling when lifting shadows (avoids color noise)
    dark_chroma_cap: float = 1.35           # Saturation cap on shadow lift
    black_floor: float = 0.03               # Pixels at/below this stay untouched (pins true black)

    # --- human profile only (spatial processing, two-tier bright, bloom suppression) ---
    spatial: bool = True                    # Guided base/detail split; False = strictly pointwise
    detail_radius: int = 16
    detail_eps: float = 0.012               # Tight edge-preserving epsilon to avoid halos
    detail_boost: float = 0.35              # Local contrast preservation on unclipped bright surfaces only
    clip_core_thr: int = 254                # BR-4 Tier 2: triple-clipped cores min(RGB) >= 254
    clip_cap: Optional[float] = None        # Tier 2 target L; None => equal to effective max_lum (monotone)
    core_feather_radius: int = 12
    core_feather_eps: float = 0.02
    bloom_suppress: bool = True             # BR-6 edge-aware optical bloom suppression
    bloom_max_rgb_thr: int = 240            # max(RGB) >= 240
    bloom_min_rgb_thr: int = 250            # min(RGB) < 250
    bloom_dilate_frac: float = 0.04         # Core neighborhood dilation as fraction of min(H, W)
    bloom_radius: int = 8                   # Guided filter radius for bloom feathering
    bloom_eps: float = 0.015                # Guided filter eps for bloom feathering
    bloom_lum_blend: float = 0.35           # Smooth highlight transition weight across bloom ring
    bloom_chroma_damp: float = 0.38         # Gentle radial chroma damping across optical bloom ring
    clip_any_lo: float = 0.93
    clip_any_hi: float = 0.99
    fill_strength: float = 0.0              # Neutral Tier 2 target by default (0 = neutral, strictly 0 in 3dgs)
    max_fill_chroma: float = 0.06           # Max OKLab chroma if fill_strength > 0
    fill_downsample: int = 4
    export_inpaint_masks: bool = False      # BR-4 hook (human profile only; forbidden in 3dgs)

    # --- 3dgs profile only ---
    global_threshold: bool = False
    mask_channels: int = 0
    mask_sat: float = 0.98
    mask_dilate: int = 3
    mask_black_borders: bool = False
    jpeg_quality: int = 98


HUMAN = Cfg()
GS = Cfg(
    profile="3dgs", max_lum=None, max_lum_delta=None, alpha=0.45, thr_shift=0.0,
    shadow_lift=0.0, spatial=False, detail_boost=0.0, clip_cap=None,
    bloom_suppress=False, fill_strength=0.0, export_inpaint_masks=False,
    global_threshold=True, mask_channels=3, mask_dilate=3, mask_black_borders=True,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
IGNORED_FILES = {
    "01_input.png", "02_quadtree_grid.png",
    "03_smooth_gain_map.png", "04_normalized_output.png",
}


# ----------------------------------------------------------------------------- OKLab color math (BR-5)
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> linear-sRGB [0, 1] transfer function (float32)."""
    c = np.clip(srgb, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        c <= 0.04045,
        c * (1.0 / 12.92),
        np.power((np.maximum(c, 0.04045) + 0.055) * (1.0 / 1.055), 2.4),
    ).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear-sRGB [0, 1] -> sRGB [0, 1] transfer function (float32)."""
    c = np.clip(lin, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        c <= 0.0031308,
        c * 12.92,
        1.055 * np.power(np.maximum(c, 0.0031308), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def linear_srgb_to_oklab(
    r: np.ndarray, g: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Bjorn Ottosson linear-sRGB -> OKLab (L in [0, 1], a, b) in float32."""
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).astype(np.float32)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).astype(np.float32)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).astype(np.float32)
    L = (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_).astype(np.float32)
    a = (1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_).astype(np.float32)
    b_ch = (0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_).astype(np.float32)
    return np.clip(L, 0.0, 1.0), a, b_ch


def _oklab_to_linear_srgb_raw(
    L: np.ndarray, a: np.ndarray, b_ch: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unclamped exact OKLab -> linear-sRGB transform in float32."""
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_ch
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_ch
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_ch
    l, m, s = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = (+4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s).astype(np.float32)
    g = (-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s).astype(np.float32)
    b = (-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s).astype(np.float32)
    return r, g, b


def oklab_to_linear_srgb(
    L: np.ndarray, a: np.ndarray, b_ch: np.ndarray, preserve_hue: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OKLab -> linear-sRGB [0, 1] with pointwise hue-preserving chroma gamut clamping."""
    Lc = np.clip(L, 0.0, 1.0).astype(np.float32, copy=False)
    ac = a.astype(np.float32, copy=False)
    bc = b_ch.astype(np.float32, copy=False)
    r, g, b = _oklab_to_linear_srgb_raw(Lc, ac, bc)
    if preserve_hue:
        eps = 1e-4
        oog = (
            (r < -eps) | (g < -eps) | (b < -eps)
            | (r > 1.0 + eps) | (g > 1.0 + eps) | (b > 1.0 + eps)
        )
        if np.any(oog):
            Lo, ao, bo = Lc[oog], ac[oog], bc[oog]
            lo_t, hi_t = np.zeros_like(Lo), np.ones_like(Lo)
            for _ in range(10):
                mid = 0.5 * (lo_t + hi_t)
                rt, gt, bt = _oklab_to_linear_srgb_raw(Lo, ao * mid, bo * mid)
                ok = (
                    (rt >= -eps) & (gt >= -eps) & (bt >= -eps)
                    & (rt <= 1.0 + eps) & (gt <= 1.0 + eps) & (bt <= 1.0 + eps)
                )
                lo_t = np.where(ok, mid, lo_t)
                hi_t = np.where(ok, hi_t, mid)
            rf, gf, bf = _oklab_to_linear_srgb_raw(Lo, ao * lo_t, bo * lo_t)
            r, g, b = r.copy(), g.copy(), b.copy()
            r[oog], g[oog], b[oog] = rf, gf, bf
    return np.clip(r, 0.0, 1.0), np.clip(g, 0.0, 1.0), np.clip(b, 0.0, 1.0)


def bgr_to_oklab(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts uint8 or float32 [0, 1] BGR image to OKLab (L, a, b) float32 planes."""
    if bgr.dtype == np.uint8:
        inv255 = np.float32(1.0 / 255.0)
        b_s = bgr[..., 0].astype(np.float32) * inv255
        g_s = bgr[..., 1].astype(np.float32) * inv255
        r_s = bgr[..., 2].astype(np.float32) * inv255
    else:
        b_s = bgr[..., 0].astype(np.float32, copy=False)
        g_s = bgr[..., 1].astype(np.float32, copy=False)
        r_s = bgr[..., 2].astype(np.float32, copy=False)
    return linear_srgb_to_oklab(srgb_to_linear(r_s), srgb_to_linear(g_s), srgb_to_linear(b_s))


def oklab_to_bgr_u8(L: np.ndarray, a: np.ndarray, b_ch: np.ndarray) -> np.ndarray:
    """Converts OKLab (L, a, b) float32 planes to uint8 BGR with hue-preserving gamut mapping."""
    r_lin, g_lin, b_lin = oklab_to_linear_srgb(L, a, b_ch, preserve_hue=True)
    out = np.empty(L.shape + (3,), dtype=np.uint8)
    out[..., 0] = np.clip(np.round(linear_to_srgb(b_lin) * 255.0), 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(np.round(linear_to_srgb(g_lin) * 255.0), 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(np.round(linear_to_srgb(r_lin) * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def lightness(bgr: np.ndarray) -> np.ndarray:
    """Perceptual OKLab lightness L in [0, 1] (float32)."""
    return bgr_to_oklab(bgr)[0]


# ----------------------------------------------------------------------------- helpers
def enforce_profile_safety(cfg: Cfg) -> Cfg:
    """Strictly enforces 3DGS isolation invariants whenever profile == '3dgs'."""
    if cfg.profile == "3dgs":
        return replace(
            cfg, spatial=False, detail_boost=0.0, clip_cap=None,
            bloom_suppress=False, fill_strength=0.0,
            export_inpaint_masks=False, global_threshold=True,
        )
    return cfg


def smoothstep(x: np.ndarray, e0: float, e1: float) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def sobel_mag(lum: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter."""
    r = max(1, int(radius))
    k = (2 * r + 1, 2 * r + 1)
    mi = cv2.boxFilter(guide, cv2.CV_32F, k)
    mp = cv2.boxFilter(src, cv2.CV_32F, k)
    cov = cv2.boxFilter(guide * src, cv2.CV_32F, k) - mi * mp
    var = np.maximum(cv2.boxFilter(guide * guide, cv2.CV_32F, k) - mi * mi, 0.0)
    a = cov / (var + eps)
    b = mp - a * mi
    return cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k)


def detect_black_borders(bgr: np.ndarray, thresh: int = 2) -> np.ndarray:
    """Returns True on black border / undistortion regions connected to image edges."""
    black = bgr.max(axis=2) <= thresh
    if not black.any():
        return np.zeros(bgr.shape[:2], dtype=bool)
    if black.all():
        return np.ones(bgr.shape[:2], dtype=bool)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=4)
    edge_labels = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    edge_labels = edge_labels[edge_labels > 0]
    if edge_labels.size == 0:
        return np.zeros(bgr.shape[:2], dtype=bool)

    min_area = max(64, int(0.0005 * bgr.shape[0] * bgr.shape[1]))
    keep = [lbl for lbl in edge_labels if stats[lbl, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(labels, keep) if keep else np.zeros(bgr.shape[:2], dtype=bool)


def unclipped_valid_mask(
    bgr: np.ndarray, lum: np.ndarray, border_mask: Optional[np.ndarray], cfg: Cfg
) -> np.ndarray:
    """BR-1 valid unclipped mask: (~border_mask) & (min(RGB) < 250) & (lum > black_floor)."""
    m = (bgr.min(axis=2) < cfg.unclipped_rgb_thr) & (lum > cfg.black_floor)
    return (m & (~border_mask)) if border_mask is not None else m


def otsu_from_01(vals: np.ndarray) -> float:
    """Exact 256-bin Otsu threshold on float values in [0, 1] with O(256) memory."""
    idx = np.clip(np.round(vals * 255.0), 0, 255).astype(np.uint8)
    hist = np.bincount(idx, minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_total = float((hist * bins).sum())
    sum0 = np.cumsum(hist * bins)
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return float(idx[0]) / 255.0
    m0 = np.divide(sum0, w0, out=np.zeros_like(sum0), where=valid)
    m1 = np.divide(sum_total - sum0, w1, out=np.zeros_like(sum0), where=valid)
    between = np.where(valid, w0 * w1 * (m0 - m1) ** 2, -1.0)
    return float(np.argmax(between)) / 255.0


def soft_knee_bright(x: np.ndarray, thr: float, alpha: float, k: float) -> np.ndarray:
    """C1-smooth highlight compression: identity below thr-k, slope `alpha` above thr+k."""
    if alpha >= 0.999:
        return np.clip(x, 0.0, 1.0).astype(np.float32)
    k = max(float(k), 1e-4)
    d = x - thr
    y = np.where(
        d < -k, x,
        np.where(d <= k, x + (alpha - 1.0) * (d + k) ** 2 / (4.0 * k), thr + alpha * d),
    )
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def solve_soft_knee_alpha(bright_thr: float, knee: float, max_lum: float) -> float:
    """BR-2: Analytically solves C1 soft-knee slope `alpha` in [0, 1] so x=1.0 maps to max_lum."""
    thr, k = float(bright_thr), max(float(knee), 1e-4)
    target = float(np.clip(max_lum, 0.0, 1.0))
    if target >= 0.9999:
        return 1.0
    d1 = 1.0 - thr
    if d1 <= -k:
        return 1.0
    if d1 <= k:
        denom = (d1 + k) ** 2
        alpha = 1.0 if denom <= 1e-8 else (1.0 - 4.0 * k * (1.0 - target) / denom)
    else:
        alpha = (target - thr) / max(d1, 1e-6)
    return float(np.clip(alpha, 0.0, 1.0))


def resolve_curve_params(
    bright_thr: float, scene_median: float, cfg: Cfg, warn: bool = True
) -> Tuple[float, float]:
    """Returns (eff_alpha, eff_max_lum) honoring --alpha override, --max-lum-delta, or --max-lum."""
    one = np.array([1.0], dtype=np.float32)
    if cfg.alpha is not None:
        eff_alpha = float(np.clip(cfg.alpha, 0.0, 1.0))
        return eff_alpha, float(soft_knee_bright(one, bright_thr, eff_alpha, cfg.knee)[0])

    if cfg.max_lum_delta is not None:
        eff_max_lum = float(np.clip(scene_median + cfg.max_lum_delta, bright_thr + 0.05, 0.85))
    elif cfg.max_lum is not None:
        eff_max_lum = float(np.clip(cfg.max_lum, 0.0, 1.0))
    else:
        return 1.0, 1.0

    if warn and eff_max_lum < bright_thr - 1e-4:
        print(
            f"[WARNING] max_lum ({eff_max_lum:.3f}) < bright_thr ({bright_thr:.3f}); "
            "clamping soft-knee slope alpha to 0.0 to preserve strict monotonicity."
        )
    eff_alpha = solve_soft_knee_alpha(bright_thr, cfg.knee, eff_max_lum)
    actual_peak = float(soft_knee_bright(one, bright_thr, eff_alpha, cfg.knee)[0])
    return eff_alpha, actual_peak


def effective_dark_thr(dark_thr: float, bright_thr: float, cfg: Cfg) -> float:
    return min(float(dark_thr), float(bright_thr) - max(cfg.knee, 1e-4) - 0.02)


def dual_tone_curve(
    x: np.ndarray, dark_thr: float, bright_thr: float, alpha: float, cfg: Cfg
) -> Tuple[np.ndarray, float]:
    """
    Strictly monotone C1-smooth curve with an untouched mid-tone dead-zone:
      - x <= black_floor:                untouched (pins pure black)
      - black_floor < x < d_thr:         C1-smooth shadow lift via u^2*(1-u)^2
      - d_thr <= x <= bright_thr - k:    exact identity (untouched mid-tones)
      - x > bright_thr - k:              C1-smooth highlight compression
    """
    y = soft_knee_bright(x, bright_thr, alpha, cfg.knee)
    d_thr = effective_dark_thr(dark_thr, bright_thr, cfg)
    if cfg.shadow_lift > 1e-4 and d_thr > cfg.black_floor + 0.02:
        span = d_thr - cfg.black_floor
        u = np.clip((x - cfg.black_floor) / span, 0.0, 1.0)
        # h(u)=u^2*(1-u)^2 has h'(0)=h'(1)=0 and min(h')=-sqrt(3)/9; s<=4.2 guarantees slope >= 0.19.
        s = 4.2 * float(np.clip(cfg.shadow_lift, 0.0, 1.0))
        in_dark = (x > cfg.black_floor) & (x < d_thr)
        lift = np.where(in_dark, s * span * (u * (1.0 - u)) ** 2, 0.0)
        y = np.clip(y + lift, 0.0, 1.0).astype(np.float32)
    return y, d_thr


def auto_thresholds_from_samples(valid: np.ndarray, cfg: Cfg) -> Tuple[float, float, float]:
    """BR-1: Computes (dark_thr, bright_thr, scene_median) on pre-filtered unclipped samples."""
    if valid.size == 0:
        return 0.25, 0.56, 0.35

    med = float(np.median(valid))
    rstd = 1.4826 * float(np.median(np.abs(valid - med)))
    p25 = float(np.percentile(valid, 25))
    p75 = float(np.percentile(valid, 75))

    # Bright threshold stable in [thr_floor, thr_ceil] = [0.50, 0.68]
    eff_ceil = cfg.thr_ceil
    if cfg.alpha is None and cfg.max_lum_delta is None and cfg.max_lum is not None:
        if cfg.max_lum >= cfg.thr_floor + 0.04:
            eff_ceil = min(eff_ceil, cfg.max_lum - 0.04)

    upper = valid[valid >= med]
    otsu_hi = otsu_from_01(upper) if upper.size > 64 else (med + 0.15)
    stat_hi = med + float(np.clip(1.05 * rstd, 0.09, 0.22))
    bright_raw = min(max(otsu_hi, stat_hi, p75 + 0.04, 0.56), eff_ceil + cfg.thr_shift)
    bright_thr = float(np.clip(bright_raw - cfg.thr_shift, cfg.thr_floor, eff_ceil))

    # Dark threshold lifts dark backgrounds while keeping mid-tones untouched
    lower = valid[valid <= med]
    otsu_lo = otsu_from_01(lower) if lower.size > 64 else (med - 0.12)
    stat_lo = med - float(np.clip(0.95 * rstd, 0.08, 0.18))
    dark_raw = max(otsu_lo, stat_lo, p25 + 0.13, cfg.dark_thr_floor)
    max_dark = min(cfg.dark_thr_ceil, bright_thr - cfg.knee - 0.08)
    dark_thr = (
        max(cfg.black_floor + 0.02, max_dark)
        if max_dark <= cfg.dark_thr_floor
        else float(np.clip(dark_raw, cfg.dark_thr_floor, max_dark))
    )
    return dark_thr, bright_thr, med


def auto_thresholds(
    bgr: np.ndarray, lum: np.ndarray, border_mask: Optional[np.ndarray], cfg: Cfg
) -> Tuple[float, float, float]:
    """BR-1 auto-thresholding strictly on (~border_mask) & (min(RGB) < 250) & (lum > black_floor)."""
    valid = lum[unclipped_valid_mask(bgr, lum, border_mask, cfg)]
    if valid.size < 64:
        fb = (lum > cfg.black_floor) & (~border_mask if border_mask is not None else True)
        valid = lum[fb]
    if valid.size < 64:
        valid = lum.ravel()
    return auto_thresholds_from_samples(valid, cfg)


def fill_chroma(
    a: np.ndarray, b: np.ndarray, trust: np.ndarray, weight: np.ndarray, cfg: Cfg
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagates hue-accurate, saturation-capped OKLab chroma from bright unclipped neighbors."""
    h, w = trust.shape
    s = max(1, cfg.fill_downsample)
    small_sz = (max(1, w // s), max(1, h // s))
    small = lambda x: cv2.resize(x, small_sz, interpolation=cv2.INTER_AREA)
    short = min(h, w)
    scales = (max(2.0, short / 180.0), max(6.0, short / 52.0), max(16.0, short / 20.0))
    wts = (1.0, 0.30, 0.08)

    t = small(trust)
    den = sum(wt * cv2.GaussianBlur(t, (0, 0), g) for g, wt in zip(scales, wts))
    fills = []
    for ch in (a, b):
        num = sum(wt * cv2.GaussianBlur(small(ch) * t, (0, 0), g) for g, wt in zip(scales, wts))
        f = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0).astype(np.float32)
        fills.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR))

    cap = np.minimum(1.0, cfg.max_fill_chroma / np.maximum(np.hypot(fills[0], fills[1]), 1e-6))
    return (
        a * (1.0 - weight) + fills[0] * cap * weight,
        b * (1.0 - weight) + fills[1] * cap * weight,
    )


def detect_bloom_weight(
    bgr: np.ndarray, lum: np.ndarray, border_mask: np.ndarray, bright_thr: float, cfg: Cfg
) -> Tuple[np.ndarray, np.ndarray]:
    """
    BR-6: Detects optical bloom rings where (max(RGB) >= 240) & (min(RGB) < 250)
    spatially adjacent to clipped cores (min(RGB) >= 254), feathers with guided_filter
    guided by lightness, and gates strictly above bright_thr - knee (zero mid-tone leak).
    """
    mn_u8 = bgr.min(axis=2)
    mx_u8 = bgr.max(axis=2)
    core_mask = (mn_u8 >= cfg.clip_core_thr) & (~border_mask)
    if not cfg.bloom_suppress or not np.any(core_mask):
        return np.zeros(lum.shape, dtype=np.float32), core_mask

    h, w = lum.shape
    dilate_r = max(10, min(48, int(round(min(h, w) * cfg.bloom_dilate_frac))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
    core_neighborhood = cv2.dilate(core_mask.astype(np.uint8), k) > 0

    bloom_raw = (
        (mx_u8 >= cfg.bloom_max_rgb_thr)
        & (mn_u8 < cfg.bloom_min_rgb_thr)
        & core_neighborhood
        & (~border_mask)
        & (~core_mask)
    ).astype(np.float32)
    if not np.any(bloom_raw > 0.0):
        return np.zeros(lum.shape, dtype=np.float32), core_mask

    feathered = np.clip(guided_filter(lum, bloom_raw, cfg.bloom_radius, cfg.bloom_eps), 0.0, 1.0)
    bright_gate = smoothstep(lum, bright_thr - cfg.knee, bright_thr + cfg.knee)
    non_core = 1.0 - smoothstep(
        mn_u8.astype(np.float32) * np.float32(1.0 / 255.0),
        float(cfg.unclipped_rgb_thr) / 255.0,
        float(cfg.clip_core_thr) / 255.0,
    )
    bloom_w = (feathered * bright_gate * non_core * (~border_mask).astype(np.float32)).astype(np.float32)
    return bloom_w, core_mask


def make_mask(bgr: np.ndarray, border_mask: np.ndarray, cfg: Cfg) -> Optional[np.ndarray]:
    """Returns boolean mask where True = ignore pixel (clipped glare or black border)."""
    if cfg.mask_channels <= 0 and not cfg.mask_black_borders:
        return None
    m = np.zeros(bgr.shape[:2], dtype=bool)
    if cfg.mask_channels > 0:
        sat = (bgr >= int(round(cfg.mask_sat * 255))).sum(axis=2)
        m |= sat >= cfg.mask_channels
        if cfg.mask_dilate > 0 and m.any():
            d = cfg.mask_dilate
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            m = cv2.dilate(m.astype(np.uint8), k).astype(bool)
    if cfg.mask_black_borders:
        m |= border_mask
    return m


def make_inpaint_mask(bgr: np.ndarray, border_mask: np.ndarray, cfg: Cfg) -> np.ndarray:
    """BR-4: Binary uint8 mask (255 = triple-clipped min(RGB) >= 254, 0 = valid)."""
    return np.where((bgr.min(axis=2) >= cfg.clip_core_thr) & (~border_mask), 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------------- core
def normalize(
    bgr: np.ndarray,
    cfg: Cfg = HUMAN,
    dark_thr: Optional[float] = None,
    bright_thr: Optional[float] = None,
    scene_median: Optional[float] = None,
    warn_clip_cap: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], float, float, Dict]:
    """
    Normalizes an image in perceptual OKLab space.
    Returns (result_bgr_u8, gain_map, border_mask, 3dgs_mask_or_None, eff_dark_thr, bright_thr, aux).
    """
    cfg = enforce_profile_safety(cfg)
    border_mask = detect_black_borders(bgr)
    mask = make_mask(bgr, border_mask, cfg)

    lum, a, b = bgr_to_oklab(bgr)
    mn_u8 = bgr.min(axis=2)
    core_mask = (mn_u8 >= cfg.clip_core_thr) & (~border_mask)

    if dark_thr is None or bright_thr is None or scene_median is None:
        auto_d, auto_b, auto_med = auto_thresholds(bgr, lum, border_mask, cfg)
        d_thr = auto_d if dark_thr is None else float(dark_thr)
        b_thr = auto_b if bright_thr is None else float(bright_thr)
        s_med = auto_med if scene_median is None else float(scene_median)
    else:
        d_thr, b_thr, s_med = float(dark_thr), float(bright_thr), float(scene_median)

    eff_alpha, eff_max_lum = resolve_curve_params(b_thr, s_med, cfg, warn=warn_clip_cap)
    eff_d_thr = effective_dark_thr(d_thr, b_thr, cfg)

    if eff_alpha >= 0.999 and cfg.shadow_lift <= 1e-4:
        aux = {
            "alpha_used": 1.0, "max_lum_used": 1.0, "clip_cap_used": 1.0,
            "bloom_weight": np.zeros(lum.shape, dtype=np.float32),
            "core_mask": core_mask, "scene_median": s_med, "clip_cap_warned": False,
        }
        return bgr.copy(), np.ones(bgr.shape[:2], np.float32), border_mask, mask, float(eff_d_thr), float(b_thr), aux

    # Pointwise C1 monotone OKLab tone curve (strictly monotone anchor for both profiles)
    y_lum, eff_d_thr = dual_tone_curve(lum, d_thr, b_thr, eff_alpha, cfg)
    pin_mask = border_mask | (lum <= cfg.black_floor)
    y_lum = np.where(pin_mask, lum, y_lum).astype(np.float32)

    bloom_w = np.zeros(lum.shape, dtype=np.float32)
    core_blend = np.zeros(lum.shape, dtype=np.float32)
    fill_weight = np.zeros(lum.shape, dtype=np.float32)
    eff_clip_cap = eff_max_lum
    clip_cap_warned = False

    if cfg.spatial:
        bloom_w, core_mask = detect_bloom_weight(bgr, lum, border_mask, b_thr, cfg)

        mn = mn_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        clip_all_hard = smoothstep(mn, float(cfg.unclipped_rgb_thr) / 255.0, float(cfg.clip_core_thr) / 255.0)
        clip_all_soft = np.maximum(clip_all_hard, cv2.GaussianBlur(clip_all_hard, (0, 0), 1.5))

        above_bright = smoothstep(lum, b_thr - cfg.knee, b_thr + cfg.knee) if eff_alpha < 0.999 else 0.0
        if cfg.detail_boost > 1e-4 and eff_alpha < 0.999:
            base = guided_filter(lum, lum, cfg.detail_radius, cfg.detail_eps)
            y_base, _ = dual_tone_curve(base, d_thr, b_thr, eff_alpha, cfg)
            detail_w = cfg.detail_boost * above_bright * (1.0 - clip_all_soft) * (1.0 - bloom_w)
            detail_extra = detail_w * ((lum - base) - (y_lum - y_base))
            headroom = np.maximum(eff_max_lum - y_lum, 0.0)
            pos_safe = np.where(
                headroom > 1e-6,
                headroom * np.tanh(np.maximum(detail_extra, 0.0) / np.maximum(headroom, 1e-6)),
                0.0,
            )
            detail_safe = np.where(detail_extra > 0.0, pos_safe, detail_extra)
            lum_out = np.clip(y_lum + detail_safe, 0.0, 1.0).astype(np.float32)
        else:
            lum_out = y_lum.copy()

        # BR-6: Smooth highlight transition across optical bloom ring (zero dark edge ring)
        if cfg.bloom_suppress and float(bloom_w.max()) > 1e-4:
            lum_bloom = np.clip(guided_filter(lum, y_lum, cfg.bloom_radius, cfg.bloom_eps), 0.0, eff_max_lum)
            w_b = cfg.bloom_lum_blend * bloom_w
            lum_out = (lum_out * (1.0 - w_b) + lum_bloom * w_b).astype(np.float32)

        # BR-4: Tier 2 triple-clipped core handling & monotonicity rule
        eff_clip_cap = eff_max_lum if cfg.clip_cap is None else float(np.clip(cfg.clip_cap, 0.0, 1.0))
        if eff_alpha < 0.999 and np.any(core_mask) and abs(eff_clip_cap - eff_max_lum) > 1e-4:
            if eff_clip_cap < eff_max_lum - 1e-4 and warn_clip_cap:
                print(
                    f"[WARNING] --clip-cap ({eff_clip_cap:.3f}) < --max-lum ({eff_max_lum:.3f}); "
                    "transitioning smoothly into triple-clipped cores with guided feathering "
                    "to prevent hard rings (strict monotonicity relaxed inside clipped cores)."
                )
                clip_cap_warned = True
            core_feathered = guided_filter(lum, clip_all_hard, cfg.core_feather_radius, cfg.core_feather_eps)
            core_feathered = cv2.GaussianBlur(np.clip(core_feathered, 0.0, 1.0), (0, 0), 2.0)
            core_blend = np.where(pin_mask, 0.0, np.clip(core_feathered * above_bright, 0.0, 1.0)).astype(np.float32)
            target_core = np.minimum(lum_out, eff_clip_cap) if eff_clip_cap < eff_max_lum else np.maximum(lum_out, eff_clip_cap)
            lum_out = (lum_out * (1.0 - core_blend) + target_core * core_blend).astype(np.float32)

        if cfg.fill_strength > 1e-4 and eff_alpha < 0.999 and float(clip_all_soft.max()) > 1e-3:
            mx = bgr.max(axis=2).astype(np.float32) * np.float32(1.0 / 255.0)
            trust = (1.0 - smoothstep(mx, cfg.clip_any_lo, cfg.clip_any_hi)) * smoothstep(lum, 0.35, 0.65)
            fill_weight = clip_all_soft * cfg.fill_strength
            a, b = fill_chroma(a, b, trust, fill_weight, cfg)

        lum_out = np.where(pin_mask, lum, lum_out).astype(np.float32)
    else:
        lum_out = y_lum

    # Exact 1.0 gain on pinned blacks/borders and untouched mid-tone dead-zone
    mid_deadzone = (lum >= eff_d_thr) & (lum <= b_thr - cfg.knee) & (~pin_mask)
    gain = np.where(
        pin_mask | mid_deadzone,
        1.0,
        np.where(np.abs(lum_out - lum) > 1e-6, lum_out / np.maximum(lum, 1e-4), 1.0),
    ).astype(np.float32)

    # BR-5: Proportional OKLab chroma scaling (preserves yellow/gold hue angle)
    gain_safe = np.maximum(gain, 1e-4)
    cg = np.where(
        gain < 1.0,
        np.power(gain_safe, cfg.chroma_exp),
        np.minimum(np.power(gain_safe, cfg.dark_chroma_exp), cfg.dark_chroma_cap),
    ).astype(np.float32)

    # BR-6: Gentle radial chroma damping on optical bloom ring (hue-preserving)
    if cfg.spatial and cfg.bloom_suppress and float(bloom_w.max()) > 1e-4:
        cg = (cg * (1.0 - cfg.bloom_chroma_damp * bloom_w)).astype(np.float32)

    # BR-4: Keep Tier 2 triple-clipped cores cleanly neutral when fill_strength == 0
    if cfg.spatial and cfg.fill_strength <= 1e-4 and np.any(core_mask):
        neutral_mask = np.where(core_mask, 1.0, core_blend).astype(np.float32)
        cg = (cg * (1.0 - 0.90 * neutral_mask)).astype(np.float32)

    out_u8 = oklab_to_bgr_u8(lum_out, a * cg, b * cg)

    # BR-5: Exact bit-for-bit preservation on untouched mid-tones and pinned blacks/borders
    changed = (~pin_mask) & (~mid_deadzone) & (
        (np.abs(gain - 1.0) > 5e-4)
        | (np.abs(lum_out - lum) > 5e-4)
        | (bloom_w > 1e-4)
        | (core_blend > 1e-4)
        | (fill_weight > 1e-4)
    )
    out_u8 = np.where(changed[..., None], out_u8, bgr)

    aux = {
        "alpha_used": float(eff_alpha),
        "max_lum_used": float(eff_max_lum),
        "clip_cap_used": float(eff_clip_cap),
        "bloom_weight": bloom_w,
        "core_mask": core_mask,
        "scene_median": float(s_med),
        "clip_cap_warned": clip_cap_warned,
    }
    return out_u8, gain, border_mask, mask, float(eff_d_thr), float(b_thr), aux


# ----------------------------------------------------------------------------- failure-mode analysis
def measure_failure_metrics(bgr: np.ndarray, border_mask: np.ndarray, cfg: Cfg) -> Dict[str, float]:
    """Extracts per-image failure signals (glare, crushed shadow, blur, border coverage)."""
    lum = lightness(bgr)
    border_pct = 100.0 * float(border_mask.mean())
    valid = ~border_mask
    if not np.any(valid):
        return {
            "border_pct": border_pct, "clip3_pct": 0.0, "clip2_pct": 0.0,
            "dark_pct": 100.0, "median_lum": 0.0, "p98_gap": 0.0, "sharpness": 0.0,
        }

    sat_thr = int(round(cfg.mask_sat * 255))
    sat_ch = (bgr >= sat_thr).sum(axis=2)
    clip3_pct = 100.0 * float((sat_ch >= 3)[valid].mean())
    clip2_pct = 100.0 * float((sat_ch >= 2)[valid].mean())

    v_lum = lum[valid]
    med_lum = float(np.median(v_lum))
    p98_gap = float(np.percentile(v_lum, 98) - med_lum)
    dark_pct = 100.0 * float((v_lum < 0.22).mean())

    h, w = bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(h, w))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        gray_s = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        valid_s = cv2.resize(
            (valid & (sat_ch < 3)).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
        ) > 0
    else:
        gray_s, valid_s = gray, valid & (sat_ch < 3)

    lap = cv2.Laplacian(gray_s, cv2.CV_32F, ksize=3)
    sharpness = float(lap[valid_s].var()) if int(np.count_nonzero(valid_s)) > 64 else 0.0
    return {
        "border_pct": border_pct, "clip3_pct": clip3_pct, "clip2_pct": clip2_pct,
        "dark_pct": dark_pct, "median_lum": med_lum, "p98_gap": p98_gap, "sharpness": sharpness,
    }


def assign_failure_groups(records: List[Dict]) -> None:
    """Assigns scene-adaptive failure tags, primary group, and severity score in-place."""
    sharp_vals = [r["sharpness"] for r in records if r["border_pct"] < 50.0 and r["sharpness"] > 0]
    med_sharp = float(np.median(sharp_vals)) if sharp_vals else 1.0

    for r in records:
        r["sharpness_ratio"] = r["sharpness"] / max(med_sharp, 1e-6)
        tags: List[str] = []
        if r["border_pct"] >= 50.0:
            tags.append("corrupt_black")
        elif r["border_pct"] >= 2.0:
            tags.append("black_border")

        has_glare = (r["clip3_pct"] >= 1.5) or (r["clip2_pct"] >= 5.0) or (r["p98_gap"] >= 0.42)
        has_shadow = (r["dark_pct"] >= 25.0) or (r["median_lum"] <= 0.24)
        has_blur = (r["border_pct"] < 50.0) and (r["sharpness_ratio"] < 0.55)
        if has_glare:
            tags.append("specular_glare")
        if has_shadow:
            tags.append("crushed_shadows")
        if has_blur:
            tags.append("blurry")

        if "corrupt_black" in tags:
            group = "corrupt_black"
        elif has_glare and has_shadow:
            group = "extreme_hdr"
        elif has_glare and has_blur:
            group = "blur_and_glare"
        elif has_glare:
            group = "specular_glare"
        elif has_shadow:
            group = "crushed_shadows"
        elif has_blur:
            group = "blurry"
        elif "black_border" in tags:
            group = "black_border"
        else:
            group = "clean"

        severity = (
            2.0 * r["clip3_pct"] + 0.4 * r["clip2_pct"]
            + 0.2 * max(0.0, r["dark_pct"] - 15.0)
            + 15.0 * max(0.0, 0.70 - r["sharpness_ratio"])
            + 0.5 * r["border_pct"]
        )
        r["group"] = group
        r["tags"] = ";".join(tags) if tags else "clean"
        r["severity"] = round(float(severity), 3)


def export_failure_groups(records: List[Dict], group_dir: Path) -> None:
    """Writes CSV, JSON summary, and zero-copy symlinks grouped by failure mode."""
    group_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(records, key=lambda x: x["severity"], reverse=True)
    fields = [
        "file", "split", "group", "tags", "severity",
        "clip3_pct", "clip2_pct", "dark_pct", "median_lum",
        "p98_gap", "sharpness", "sharpness_ratio", "border_pct",
        "dark_thr", "bright_thr", "peak_pre", "peak_post",
        "contrast_ratio_pre", "contrast_ratio_post",
        "shadow_lift_pct", "glare_drop", "seam_ratio", "mid_mae",
    ]
    with (group_dir / "failure_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ranked:
            w.writerow({k: r.get(k, "") for k in fields})

    grouped: Dict[str, List[str]] = {}
    for r in ranked:
        grouped.setdefault(r["group"], []).append(r["file"])
        sub = group_dir / r["group"]
        sub.mkdir(exist_ok=True)
        link = sub / r["file"]
        src = Path(r["src_path"]).resolve()
        if link.exists() or link.is_symlink():
            link.unlink()
        try:
            link.symlink_to(src)
        except OSError:
            shutil.copy2(src, link)

    summary = {
        "total_images": len(ranked),
        "counts": {k: len(v) for k, v in sorted(grouped.items(), key=lambda kv: -len(kv[1]))},
        "groups": grouped,
    }
    (group_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFailure-mode grouping summary:")
    for k, cnt in summary["counts"].items():
        print(f"  {k:<18} {cnt:>4} images ({100.0 * cnt / max(len(ranked), 1):5.1f}%)")
    print(f"Saved failure groups to: {group_dir}")


# ----------------------------------------------------------------------------- evaluation & visuals (BR-7)
def evaluate_result(
    orig: np.ndarray,
    proc: np.ndarray,
    gain: np.ndarray,
    border_mask: np.ndarray,
    cfg: Cfg,
    eff_dark_thr: Optional[float] = None,
    bright_thr: Optional[float] = None,
) -> Dict[str, float]:
    """BR-7: Measures PeakPre, PeakPost, ContrastRatio, glare drop, lift, seam, and MidMAE in OKLab."""
    lum_o, lum_p = lightness(orig), lightness(proc)
    valid = (lum_o > cfg.black_floor) & (~border_mask)
    if eff_dark_thr is not None and bright_thr is not None:
        untouched = (valid & (lum_o >= eff_dark_thr) & (lum_o <= bright_thr - cfg.knee)) | (
            valid & (np.abs(gain - 1.0) <= 5e-4)
        )
    else:
        untouched = valid & (np.abs(gain - 1.0) <= 5e-4)

    bright_mod = valid & (gain < 0.985)
    dark_mod = valid & (gain > 1.015)
    any_mod = bright_mod | dark_mod

    abs_diff = np.abs(orig.astype(np.float32) - proc.astype(np.float32)).mean(axis=2)
    mid_mae = float(abs_diff[untouched].mean()) if np.any(untouched) else 0.0
    border_max_diff = (
        float(np.abs(orig[border_mask].astype(np.int16) - proc[border_mask].astype(np.int16)).max())
        if np.any(border_mask) else 0.0
    )

    if np.any(valid):
        p25_o, med_o, p98_o, p99_o = np.percentile(lum_o[valid], [25, 50, 98, 99])
        p25_p, med_p, p98_p, p99_p = np.percentile(lum_p[valid], [25, 50, 98, 99])
        peak_pre, peak_post = float(p99_o), float(p99_p)
        cr_pre = float(p98_o) / max(float(p25_o), 0.05)
        cr_post = float(p98_p) / max(float(p25_p), 0.05)
        gap_o, gap_p = float(p98_o - med_o), float(p98_p - med_p)
        glare_drop = 100.0 * (gap_o - gap_p) / max(gap_o, 1e-6)
    else:
        peak_pre = peak_post = glare_drop = 0.0
        cr_pre = cr_post = 1.0

    if int(np.count_nonzero(dark_mod)) > 30:
        dark_o = float(lum_o[dark_mod].mean())
        shadow_lift_pct = 100.0 * (float(lum_p[dark_mod].mean()) - dark_o) / max(dark_o, 1e-6)
    else:
        shadow_lift_pct = 0.0

    grad_o, grad_p = sobel_mag(lum_o), sobel_mag(lum_p)
    mod_u8 = any_mod.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ring = ((cv2.dilate(mod_u8, k) - cv2.erode(mod_u8, k)) > 0) & (~border_mask)
    seam_ratio = (
        float(grad_p[ring].mean()) / max(float(grad_o[ring].mean()), 1e-6)
        if int(np.count_nonzero(ring)) > 30 else 1.0
    )

    return {
        "peak_pre": peak_pre, "peak_post": peak_post,
        "contrast_ratio_pre": cr_pre, "contrast_ratio_post": cr_post,
        "mid_mae": mid_mae, "border_max_diff": border_max_diff,
        "glare_drop": glare_drop, "shadow_lift_pct": shadow_lift_pct,
        "seam_ratio": seam_ratio,
        "bright_mod_pct": 100.0 * float(np.mean(bright_mod)),
        "dark_mod_pct": 100.0 * float(np.mean(dark_mod)),
    }


def make_region_overlay(
    bgr: np.ndarray,
    gain: np.ndarray,
    bloom_weight: Optional[np.ndarray] = None,
    core_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """BR-7 overlay: Red = dimmed glare, Blue = lifted shadow, Yellow = bloom/clipped core."""
    vis = bgr.astype(np.float32)
    bright_w = np.clip((1.0 - gain) / 0.35, 0.0, 0.72)[..., None]
    dark_w = np.clip((gain - 1.0) / 0.45, 0.0, 0.72)[..., None]
    vis = vis * (1.0 - bright_w) + np.array([0.0, 0.0, 255.0], np.float32) * bright_w
    vis = vis * (1.0 - dark_w) + np.array([255.0, 140.0, 0.0], np.float32) * dark_w

    y_src = np.zeros(bgr.shape[:2], dtype=np.float32)
    if bloom_weight is not None:
        y_src = np.maximum(y_src, bloom_weight)
    if core_mask is not None:
        y_src = np.maximum(y_src, core_mask.astype(np.float32))
    if np.any(y_src > 1e-3):
        yellow_w = np.clip(y_src * 0.75, 0.0, 0.75)[..., None]
        vis = vis * (1.0 - yellow_w) + np.array([0.0, 255.0, 255.0], np.float32) * yellow_w
    return np.clip(np.round(vis), 0, 255).astype(np.uint8)


def _build_metric_row(
    filename: str, split: str, status: str, m: Dict[str, float], mask_pct: float,
    d_thr: Optional[float] = None, b_thr: Optional[float] = None,
    aux: Optional[Dict] = None, clip3_pct: float = 0.0,
) -> Dict:
    return {
        "file": filename, "split": split, "status": status,
        "dark_thr": "" if d_thr is None else round(d_thr, 4),
        "bright_thr": "" if b_thr is None else round(b_thr, 4),
        "alpha_used": "" if aux is None else round(aux["alpha_used"], 4),
        "max_lum_used": "" if aux is None else round(aux["max_lum_used"], 4),
        "peak_pre": round(m["peak_pre"], 4), "peak_post": round(m["peak_post"], 4),
        "contrast_ratio_pre": round(m["contrast_ratio_pre"], 4),
        "contrast_ratio_post": round(m["contrast_ratio_post"], 4),
        "shadow_lift_pct": round(m["shadow_lift_pct"], 3),
        "glare_drop": round(m["glare_drop"], 3),
        "dark_mod_pct": round(m["dark_mod_pct"], 3),
        "bright_mod_pct": round(m["bright_mod_pct"], 3),
        "bloom_pct": 0.0 if aux is None else round(100.0 * float((aux["bloom_weight"] > 0.05).mean()), 3),
        "clip3_pct": round(clip3_pct, 3),
        "seam_ratio": round(m["seam_ratio"], 4),
        "mid_mae": round(m["mid_mae"], 4),
        "border_max_diff": round(m["border_max_diff"], 4),
        "mask_pct": round(mask_pct, 3),
    }


def _export_metrics_summary(records: List[Dict], diag_dir: Path) -> None:
    """BR-7: Writes per-image metrics.csv and aggregate metrics_summary.json."""
    if not records:
        return
    diag_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "file", "split", "dark_thr", "bright_thr", "alpha_used", "max_lum_used",
        "peak_pre", "peak_post", "contrast_ratio_pre", "contrast_ratio_post",
        "shadow_lift_pct", "glare_drop", "dark_mod_pct", "bright_mod_pct",
        "bloom_pct", "clip3_pct", "seam_ratio", "mid_mae", "border_max_diff", "mask_pct",
    ]
    with (diag_dir / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in fields})

    processed = [r for r in records if r.get("status") == "processed"]
    summary: Dict[str, object] = {
        "total_images": len(records),
        "processed_images": len(processed),
        "holdout_images": sum(1 for r in records if r.get("status") == "holdout"),
    }
    for key in (
        "dark_thr", "bright_thr", "peak_pre", "peak_post",
        "contrast_ratio_pre", "contrast_ratio_post",
        "shadow_lift_pct", "glare_drop", "seam_ratio", "mid_mae", "border_max_diff",
    ):
        vals = [float(r[key]) for r in processed if isinstance(r.get(key), (int, float)) and not math.isnan(r[key])]
        if vals:
            summary[key] = {
                "mean": round(float(np.mean(vals)), 4),
                "median": round(float(np.median(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
    (diag_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2))


# ----------------------------------------------------------------------------- I/O
def read_image(p: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("could not decode")
    if raw.dtype == np.uint16:
        raw = (raw.astype(np.float32) / 257.0).round().astype(np.uint8)
    elif raw.dtype != np.uint8:
        raw = np.clip(raw, 0, 255).astype(np.uint8)
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    alpha = raw[..., 3] if raw.shape[2] == 4 else None
    return np.ascontiguousarray(raw[..., :3]), alpha


def write_image(path: Path, img: np.ndarray, jpeg_quality: int = 98) -> None:
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"could not encode {path.name}")
    buf.tofile(str(path))


def pooled_thresholds(files: List[Path], cfg: Cfg, samples_per_image: int = 100_000) -> Tuple[float, float, float]:
    """Pools BR-1 unclipped valid OKLab lightness samples across TRAIN frames only."""
    rng = np.random.default_rng(0)
    pool = []
    for p in files:
        try:
            img, _ = read_image(p)
        except Exception:
            continue
        border = detect_black_borders(img)
        lum = lightness(img)
        vals = lum[unclipped_valid_mask(img, lum, border, cfg)]
        if vals.size < 64:
            vals = lum[(~border) & (lum > cfg.black_floor)]
        if vals.size == 0:
            continue
        pool.append(vals if vals.size <= samples_per_image else rng.choice(vals, samples_per_image, replace=False))
    return auto_thresholds_from_samples(np.concatenate(pool), cfg) if pool else (0.25, 0.56, 0.35)


def _dir_has_images(d: Path) -> bool:
    return d.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMG_EXTS and p.name not in IGNORED_FILES
        for p in d.iterdir()
    )


def _unique_run_dir(parent: Path, name: str, colmap_images: bool) -> Path:
    candidate = (parent / name / "images") if colmap_images else (parent / name)
    if not _dir_has_images(candidate):
        return candidate
    idx = 2
    while True:
        tagged = f"{name}_{idx:02d}"
        candidate = (parent / tagged / "images") if colmap_images else (parent / tagged)
        if not _dir_has_images(candidate):
            return candidate
        idx += 1


def resolve_dirs(
    input_dir: Path,
    output_dir: Optional[Path],
    run_name: Optional[str] = None,
    overwrite: bool = False,
) -> Tuple[Path, Path, Path, Path, Path]:
    """
    Returns (out_images_dir, mask_dir, diag_dir, group_dir, inpaint_dir).
    Non-destructive by default: if run_name is given or target already has images
    and overwrite=False, writes into a clean subfolder (preserving COLMAP layout).
    """
    requested = output_dir if output_dir is not None else (input_dir / "output")
    is_colmap = requested.name.lower() == "images"
    parent_root = requested.parent if is_colmap else requested

    if run_name:
        safe = run_name.strip().replace("/", "_").replace("\\", "_")
        out_dir = (
            ((parent_root / safe / "images") if is_colmap else (parent_root / safe))
            if overwrite else _unique_run_dir(parent_root, safe, is_colmap)
        )
    elif (not overwrite) and _dir_has_images(requested):
        stamp = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out_dir = _unique_run_dir(parent_root, stamp, is_colmap)
        print(
            f"[INFO] Output directory '{requested}' already contains images; "
            f"writing non-destructively to '{out_dir}' (pass --overwrite to write in place)."
        )
    else:
        out_dir = requested

    base = out_dir.parent if out_dir.name.lower() == "images" else out_dir
    return out_dir, base / "masks", base / "diagnostics", base / "failure_groups", base / "inpaint_masks"


def _save_diagnostics(
    diag_dir: Path, p: Path, img: np.ndarray, res: np.ndarray, gain: np.ndarray,
    mask: Optional[np.ndarray], m: Dict[str, float], profile: str,
    bloom_weight: Optional[np.ndarray] = None, core_mask: Optional[np.ndarray] = None,
) -> None:
    """BR-7: Saves annotated side-by-side _compare.png, _regions.png, and optional _mask.png."""
    h, w = img.shape[:2]
    scale = max(0.45, min(1.1, w / 900.0))
    thickness = max(1, int(round(1.8 * scale)))
    line_h = max(20, int(round(30 * scale)))

    def annotate(im: np.ndarray, lines: List[str]) -> np.ndarray:
        canvas = im.copy()
        bar_h = min(h, 12 + line_h * len(lines))
        canvas[:bar_h, :] = (canvas[:bar_h, :].astype(np.float32) * 0.45).astype(np.uint8)
        for idx, text in enumerate(lines):
            cv2.putText(
                canvas, text, (10, 8 + (idx + 1) * line_h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 100), thickness, cv2.LINE_AA,
            )
        return canvas

    left = annotate(img, ["Original", f"Peak={m['peak_pre']:.2f} CR={m['contrast_ratio_pre']:.2f}"])
    right = annotate(res, [
        f"{profile} | Peak {m['peak_pre']:.2f}->{m['peak_post']:.2f} | CR {m['contrast_ratio_pre']:.2f}->{m['contrast_ratio_post']:.2f}",
        f"Drop {m['glare_drop']:.0f}% | Lift {m['shadow_lift_pct']:+.0f}% | Seam {m['seam_ratio']:.2f} | MidMAE {m['mid_mae']:.2f}",
    ])
    write_image(diag_dir / f"{p.stem}_compare.png", np.hstack([left, np.full((h, 4, 3), 255, np.uint8), right]))
    write_image(diag_dir / f"{p.stem}_regions.png", make_region_overlay(img, gain, bloom_weight, core_mask))
    if mask is not None:
        ov = img.copy()
        ov[mask] = (0.35 * ov[mask] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
        write_image(diag_dir / f"{p.stem}_mask.png", ov)


def process_folder(
    input_dir: Path,
    cfg: Cfg,
    output_dir: Optional[Path] = None,
    run_name: Optional[str] = None,
    overwrite: bool = False,
    mask_mode: str = "file",
    mask_naming: str = "stem",
    fixed_dark_thr: Optional[float] = None,
    fixed_bright_thr: Optional[float] = None,
    holdout: str = "none",
    holdout_every: int = 8,
    transform_holdout: bool = False,
    compare_n: Optional[int] = None,
    diagnostics: bool = True,
    group_failures: bool = False,
) -> Path:
    if cfg.profile == "3dgs" and cfg.export_inpaint_masks:
        raise ValueError("--export-inpaint-masks is forbidden in --profile 3dgs (human profile only).")
    cfg = enforce_profile_safety(cfg)

    out_dir, mask_dir, diag_dir, group_dir, inpaint_dir = resolve_dirs(
        input_dir, output_dir, run_name=run_name, overwrite=overwrite
    )
    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS and p.name not in IGNORED_FILES
    )
    if not files:
        print(f"No images found in {input_dir}")
        return out_dir

    is_holdout = {p: (holdout == "llff" and (i % holdout_every == 0)) for i, p in enumerate(files)}
    train_files = [p for p in files if not is_holdout[p]]

    out_dir.mkdir(parents=True, exist_ok=True)
    use_masks = cfg.mask_channels > 0 or cfg.mask_black_borders
    if use_masks and mask_mode == "file":
        mask_dir.mkdir(parents=True, exist_ok=True)
    if cfg.export_inpaint_masks:
        inpaint_dir.mkdir(parents=True, exist_ok=True)

    g_dark, g_bright, g_med = fixed_dark_thr, fixed_bright_thr, None
    if cfg.global_threshold:
        if fixed_dark_thr is None or fixed_bright_thr is None or cfg.max_lum_delta is not None:
            pd, pb, pmed = pooled_thresholds(train_files or files, cfg)
            g_dark = pd if g_dark is None else g_dark
            g_bright = pb if g_bright is None else g_bright
            g_med = pmed
        else:
            g_med = 0.35
        g_alpha, g_peak = resolve_curve_params(g_bright, g_med, cfg)
        print(
            f"Profile: {cfg.profile} | Train frames pooled: {len(train_files)}/{len(files)} "
            f"| Global thresholds: dark<{g_dark:.2f}, bright>{g_bright:.2f} "
            f"| alpha={g_alpha:.3f}, peak={g_peak:.2f}, shadow_lift={cfg.shadow_lift:.2f}"
        )
    else:
        ceil_desc = (
            f"alpha={cfg.alpha:.3f} (override)" if cfg.alpha is not None
            else (f"max_lum=median+{cfg.max_lum_delta:.2f}" if cfg.max_lum_delta is not None else f"max_lum={cfg.max_lum:.2f}")
        )
        cap_desc = f"clip_cap={cfg.clip_cap:.2f}" if cfg.clip_cap is not None else "clip_cap=max_lum"
        print(f"Profile: {cfg.profile} | {ceil_desc} | {cap_desc} | shadow_lift={cfg.shadow_lift:.2f}")

    warned_clip_cap = False
    if (
        cfg.spatial and cfg.clip_cap is not None and cfg.alpha is None
        and cfg.max_lum_delta is None and cfg.max_lum is not None
        and cfg.clip_cap < cfg.max_lum - 1e-4
    ):
        print(
            f"[WARNING] --clip-cap ({cfg.clip_cap:.3f}) < --max-lum ({cfg.max_lum:.3f}); "
            "transitioning smoothly into triple-clipped cores with guided feathering "
            "to prevent hard rings (strict monotonicity relaxed inside clipped cores)."
        )
        warned_clip_cap = True

    header = (
        f"\n{'File':<24} {'Split':>5} {'DThr':>5} {'BThr':>5} "
        f"{'PeakPre':>7} {'PeakPost':>8} {'ContrastRatio':>15} "
        f"{'Lift':>6} {'Drop':>6} {'Seam':>5} {'MidMAE':>6}"
        + ("   Mask" if use_masks else "")
    )
    print(header)
    print("-" * len(header.lstrip("\n")))

    save_all_diag = diagnostics and (compare_n is None)
    write_diag_dir = save_all_diag or (compare_n is not None and compare_n > 0)
    if write_diag_dir:
        diag_dir.mkdir(parents=True, exist_ok=True)

    metrics_records: List[Dict] = []
    failure_records: List[Dict] = []
    compare_candidates: List[Tuple[float, Path]] = []

    for p in files:
        try:
            hold = is_holdout[p]
            split = "test" if hold else "train"
            img, in_alpha = read_image(p)

            if hold and not transform_holdout:
                border = detect_black_borders(img)
                mask = make_mask(img, border, cfg)
                shutil.copy2(p, out_dir / p.name)
                if mask is not None and mask_mode == "file":
                    mname = (p.name + ".png") if mask_naming == "colmap" else (p.stem + ".png")
                    write_image(mask_dir / mname, np.where(mask, 0, 255).astype(np.uint8))
                if cfg.export_inpaint_masks:
                    write_image(inpaint_dir / f"{p.stem}.png", make_inpaint_mask(img, border, cfg))

                m_hold = evaluate_result(img, img, np.ones(img.shape[:2], np.float32), border, cfg)
                mask_pct = 100.0 * float(mask.mean()) if mask is not None else 0.0
                clip3_pct = 100.0 * float(((img.min(axis=2) >= cfg.clip_core_thr) & (~border)).mean())
                row = _build_metric_row(p.name, split, "holdout", m_hold, mask_pct, clip3_pct=clip3_pct)
                metrics_records.append(row)
                if group_failures:
                    fm = measure_failure_metrics(img, border, cfg)
                    fm.update({**row, "src_path": str(p)})
                    failure_records.append(fm)

                mask_col = f" {mask_pct:>5.1f}%" if mask is not None else ""
                cr_str = f"{m_hold['contrast_ratio_pre']:>5.2f} -> {m_hold['contrast_ratio_post']:>5.2f}"
                print(
                    f"{p.name:<24} {split:>5} {'--':>5} {'--':>5} "
                    f"{m_hold['peak_pre']:>7.2f} {m_hold['peak_post']:>8.2f} {cr_str:>15} "
                    f"{'hold':>6} {'out':>6} {'--':>5} {'0.00':>6}{mask_col}"
                )
                continue

            res, gain, border, mask, d_thr, b_thr, aux = normalize(
                img, cfg, g_dark, g_bright, g_med, warn_clip_cap=not warned_clip_cap
            )
            if aux.get("clip_cap_warned"):
                warned_clip_cap = True
            if mask is not None and in_alpha is not None:
                mask = mask | (in_alpha < 128)

            if mask is not None and mask_mode == "alpha":
                rgba = np.dstack([np.where(mask[..., None], 0, res), np.where(mask, 0, 255).astype(np.uint8)])
                write_image(out_dir / (p.stem + ".png"), rgba, cfg.jpeg_quality)
            else:
                out_img = res if in_alpha is None else np.dstack([res, in_alpha])
                write_image(out_dir / p.name, out_img, cfg.jpeg_quality)
                if mask is not None and mask_mode == "file":
                    mname = (p.name + ".png") if mask_naming == "colmap" else (p.stem + ".png")
                    write_image(mask_dir / mname, np.where(mask, 0, 255).astype(np.uint8))

            if cfg.export_inpaint_masks:
                write_image(inpaint_dir / f"{p.stem}.png", make_inpaint_mask(img, border, cfg))

            m = evaluate_result(img, res, gain, border, cfg, eff_dark_thr=d_thr, bright_thr=b_thr)
            mask_pct = 100.0 * float(mask.mean()) if mask is not None else 0.0
            clip3_pct = 100.0 * float(aux["core_mask"].mean())
            row = _build_metric_row(p.name, split, "processed", m, mask_pct, d_thr, b_thr, aux, clip3_pct)
            metrics_records.append(row)

            if group_failures:
                fm = measure_failure_metrics(img, border, cfg)
                fm.update({**row, "src_path": str(p)})
                failure_records.append(fm)

            if save_all_diag:
                _save_diagnostics(diag_dir, p, img, res, gain, mask, m, cfg.profile, aux["bloom_weight"], aux["core_mask"])
            elif compare_n is not None and compare_n > 0:
                compare_candidates.append((m["bright_mod_pct"] + m["dark_mod_pct"] + mask_pct, p))

            mask_col = f" {mask_pct:>5.1f}%" if mask is not None else ""
            cr_str = f"{m['contrast_ratio_pre']:>5.2f} -> {m['contrast_ratio_post']:>5.2f}"
            print(
                f"{p.name:<24} {split:>5} {d_thr:>5.2f} {b_thr:>5.2f} "
                f"{m['peak_pre']:>7.2f} {m['peak_post']:>8.2f} {cr_str:>15} "
                f"{m['shadow_lift_pct']:>+5.1f}% {m['glare_drop']:>5.1f}% "
                f"{m['seam_ratio']:>5.2f} {m['mid_mae']:>6.2f}{mask_col}"
            )
        except Exception as e:
            print(f"{p.name:<24} FAILED: {e}")

    if compare_n is not None and compare_n > 0 and compare_candidates:
        compare_candidates.sort(key=lambda x: x[0], reverse=True)
        for _, p in compare_candidates[:compare_n]:
            img, _ = read_image(p)
            res, gain, border, mask, d_thr, b_thr, aux = normalize(img, cfg, g_dark, g_bright, g_med, warn_clip_cap=False)
            m = evaluate_result(img, res, gain, border, cfg, eff_dark_thr=d_thr, bright_thr=b_thr)
            _save_diagnostics(diag_dir, p, img, res, gain, mask, m, cfg.profile, aux["bloom_weight"], aux["core_mask"])
        print(f"Saved top-{min(compare_n, len(compare_candidates))} comparison sheets to: {diag_dir}")

    if metrics_records and write_diag_dir:
        _export_metrics_summary(metrics_records, diag_dir)
    if group_failures and failure_records:
        assign_failure_groups(failure_records)
        export_failure_groups(failure_records, group_dir)

    print(f"\nDone. Output images saved to: {out_dir}")
    if use_masks and mask_mode == "file":
        print(f"Masks saved to:              {mask_dir}")
    if cfg.export_inpaint_masks:
        print(f"Inpaint masks saved to:      {inpaint_dir}")
    if write_diag_dir:
        print(f"Metrics & diagnostics saved: {diag_dir}")
    return out_dir


# ----------------------------------------------------------------------------- mandatory self-test
def _build_synthetic_greenhouse_image() -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Deterministic 512x512 synthetic greenhouse test image:
      - ~10% black undistortion borders
      - Dark background (OKLab L ~ 0.20)
      - Normal mid-tone patch (OKLab L ~ 0.42)
      - Bright yellow fruit patch (high luminance, high yellow chroma)
      - ~32% dead-white (255, 255, 255) foreground blob surrounded by a
        max(RGB) >= 245, min(RGB) < 240 yellow-green optical bloom ring
    """
    H, W = 512, 512
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), dtype=np.uint8)

    bw = 14  # (512^2 - 484^2) / 512^2 = 10.64% border
    border = (yy < bw) | (yy >= H - bw) | (xx < bw) | (xx >= W - bw)
    interior = ~border

    # Dark greenhouse background (OKLab L ~ 0.20)
    wave = (np.sin(xx * 0.04) * np.cos(yy * 0.04) * 2.0).round()
    img[..., 0] = np.where(interior, np.clip(17 + wave, 12, 24).astype(np.uint8), 0)
    img[..., 1] = np.where(interior, np.clip(25 + wave, 20, 32).astype(np.uint8), 0)
    img[..., 2] = np.where(interior, np.clip(18 + wave, 13, 25).astype(np.uint8), 0)

    # Normal mid-tone patch (OKLab L ~ 0.42)
    mid_patch = (yy >= 32) & (yy < 152) & (xx >= 32) & (xx < 232) & interior
    img[mid_patch] = np.array([58, 84, 62], dtype=np.uint8)

    # Bright yellow fruit patch (RGB 252, 216, 28 => L ~ 0.89, high yellow chroma)
    fruit_patch = (((xx - 88) ** 2 + (yy - 372) ** 2) <= 44 ** 2) & interior
    img[fruit_patch] = np.array([28, 216, 252], dtype=np.uint8)

    # 32.2% dead-white (255, 255, 255) blob + yellow-green bloom ring (RGB 248, 253, 150)
    blob_dist2 = (xx - 320) ** 2 + (yy - 320) ** 2
    white_blob = (blob_dist2 <= 164 ** 2) & interior
    bloom_ring = (blob_dist2 > 164 ** 2) & (blob_dist2 <= 174 ** 2) & interior
    img[bloom_ring] = np.array([150, 253, 248], dtype=np.uint8)
    img[white_blob] = np.array([255, 255, 255], dtype=np.uint8)

    return img, {
        "border": border, "mid_patch": mid_patch, "fruit_patch": fruit_patch,
        "bloom_ring": bloom_ring, "white_blob": white_blob,
    }


def run_self_test() -> bool:
    """Executes mandatory BR-1..BR-6 and 3DGS isolation verification assertions."""
    img, regions = _build_synthetic_greenhouse_image()
    white_pct = 100.0 * float(regions["white_blob"].mean())
    border_pct = 100.0 * float(regions["border"].mean())

    print("=== Running Self-Test (512x512 Synthetic Greenhouse Scene) ===")
    print(f"Scene composition: border={border_pct:.1f}%, dead_white={white_pct:.1f}%")

    res, gain, border, _, d_thr, b_thr, _ = normalize(img, HUMAN)
    m = evaluate_result(img, res, gain, border, HUMAN, eff_dark_thr=d_thr, bright_thr=b_thr)
    results: List[Tuple[str, bool, str]] = []

    # 1. BR-1: unclipped-only scene statistics
    ok_br1 = (0.50 <= b_thr <= 0.68) and (white_pct >= 30.0)
    results.append((
        "1. BR-1 (Unclipped stats)", ok_br1,
        f"bright_thr={b_thr:.3f} in [0.50, 0.68] with {white_pct:.1f}% clipped white",
    ))

    # 2. BR-2: explicit peak ceiling & glare gap drop
    target_max = float(HUMAN.max_lum)
    peak_err = abs(m["peak_post"] - target_max)
    ok_br2 = (peak_err <= 0.03) and (m["glare_drop"] >= 40.0)
    results.append((
        "2. BR-2 (Peak ceiling)", ok_br2,
        f"PeakPre={m['peak_pre']:.3f} -> PeakPost={m['peak_post']:.3f} "
        f"(target={target_max:.2f}, err={peak_err:.4f} <= 0.03), glare_drop={m['glare_drop']:.1f}% (>= 40%)",
    ))

    # 3. BR-3: coupled contrast balancing & exact black border preservation
    border_diff = int(np.abs(img[regions["border"]].astype(np.int16) - res[regions["border"]].astype(np.int16)).max())
    ok_br3 = (m["contrast_ratio_post"] < m["contrast_ratio_pre"]) and (border_diff == 0)
    results.append((
        "3. BR-3 (Contrast & borders)", ok_br3,
        f"ContrastRatio {m['contrast_ratio_pre']:.2f} -> {m['contrast_ratio_post']:.2f}, "
        f"lift={m['shadow_lift_pct']:+.1f}%, border_max_diff={border_diff}",
    ))

    # 4. BR-5: OKLab hue angle stability, exact mid-tone identity, and boundary smoothness
    _, a_o, b_o = bgr_to_oklab(img)
    _, a_p, b_p = bgr_to_oklab(res)
    fp = regions["fruit_patch"]
    h_orig = math.degrees(math.atan2(float(b_o[fp].mean()), float(a_o[fp].mean())))
    h_proc = math.degrees(math.atan2(float(b_p[fp].mean()), float(a_p[fp].mean())))
    hue_drift = abs((h_proc - h_orig + 180.0) % 360.0 - 180.0)
    mid_diff = int(np.abs(img[regions["mid_patch"]].astype(np.int16) - res[regions["mid_patch"]].astype(np.int16)).max())
    ok_br5 = (m["mid_mae"] == 0.0) and (mid_diff == 0) and (m["seam_ratio"] <= 1.20) and (hue_drift < 5.0)
    results.append((
        "4. BR-5 (OKLab/Seam/MidMAE)", ok_br5,
        f"MidMAE={m['mid_mae']:.4f} (mid_patch_diff={mid_diff}), "
        f"Seam={m['seam_ratio']:.3f} (<= 1.20), yellow_hue_drift={hue_drift:.2f} deg (< 5.0 deg)",
    ))

    # 5. Strict 3DGS isolation: zero spatial processing, pointwise invariance, strict monotonicity
    gs_cfg = enforce_profile_safety(GS)
    gs_d, gs_b, gs_med = auto_thresholds(img, lightness(img), border, gs_cfg)
    gs_out1, _, _, _, _, _, gs_aux = normalize(img, gs_cfg, gs_d, gs_b, gs_med)

    img_pert = img.copy()
    img_pert[20:140, 20:140] = 255
    gs_out2, _, _, _, _, _, _ = normalize(img_pert, gs_cfg, gs_d, gs_b, gs_med)
    pointwise_diff = int(np.abs(gs_out1[200:480, 200:480].astype(np.int16) - gs_out2[200:480, 200:480].astype(np.int16)).max())

    ramp_framed = np.full((96, 288, 3), 128, dtype=np.uint8)
    ramp_framed[16:80, 16:272] = np.arange(256, dtype=np.uint8)[None, :, None]
    gs_ramp_out, _, _, _, _, _, _ = normalize(ramp_framed, gs_cfg, gs_d, gs_b, gs_med)
    mono_u8 = bool(np.all(np.diff(lightness(gs_ramp_out)[48, 16:272]) >= -1e-5))
    y_grid, _ = dual_tone_curve(np.linspace(0.0, 1.0, 1001, dtype=np.float32), gs_d, gs_b, gs_aux["alpha_used"], gs_cfg)
    mono_curve = bool(np.all(np.diff(y_grid) > 0.0))

    no_spatial = (
        (not gs_cfg.spatial) and (not gs_cfg.bloom_suppress)
        and (gs_cfg.fill_strength == 0.0) and (gs_cfg.detail_boost == 0.0)
        and (not gs_cfg.export_inpaint_masks) and (float(gs_aux["bloom_weight"].max()) == 0.0)
    )
    ok_gs = no_spatial and (pointwise_diff == 0) and mono_u8 and mono_curve
    results.append((
        "5. 3DGS isolation", ok_gs,
        f"no_spatial={no_spatial}, pointwise_diff={pointwise_diff}, "
        f"mono_ramp={mono_u8}, strict_mono_curve={mono_curve}",
    ))

    all_pass = True
    for name, passed, detail in results:
        if not passed:
            all_pass = False
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:<28} | {detail}")
    print(f"=== Self-Test Result: {'ALL PASSED' if all_pass else 'FAILED'} ===")
    return all_pass


# ----------------------------------------------------------------------------- CLI
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=None, help="Input image folder (optional if --input used)")
    ap.add_argument("--input", "-i", dest="input_dir", default=None, help="Input image folder")
    ap.add_argument("--output", "--out", "-o", dest="output_dir", default=None, help="Output image folder")
    ap.add_argument("--run-name", "--run_name", dest="run_name", default=None, help="Clean subfolder name for run")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing images in output directory in place")
    ap.add_argument("--profile", choices=["human", "3dgs"], default="human")
    ap.add_argument("--max-lum", "--max_lum", dest="max_lum", type=float, default=None,
                    help="Explicit peak lightness ceiling in OKLab L (default 0.65 in human profile)")
    ap.add_argument("--max-lum-delta", "--max_lum_delta", dest="max_lum_delta", type=float, default=None,
                    help="Dynamic ceiling: clip(unclipped_median + delta, bright_thr + 0.05, 0.85)")
    ap.add_argument("--clip-cap", "--clip_cap", dest="clip_cap", type=float, default=None,
                    help="Tier 2 triple-clipped core target L (default equal to --max-lum; human profile only)")
    ap.add_argument("--alpha", type=float, default=None, help="Optional bright soft-knee slope override (0..1)")
    ap.add_argument("--shadow-lift", "--shadow_lift", dest="shadow_lift", type=float, default=None,
                    help="Dark lift strength: 0 = off, 0.45 = balanced, 0.85 = strong")
    ap.add_argument("--bright-thr", "--bright_thr", "--thr", dest="bright_thr", type=float, default=None,
                    help="Fixed bright threshold in OKLab L (0..1)")
    ap.add_argument("--dark-thr", "--dark_thr", dest="dark_thr", type=float, default=None,
                    help="Fixed dark threshold in OKLab L (0..1)")
    ap.add_argument("--export-inpaint-masks", "--export_inpaint_masks", dest="export_inpaint_masks", action="store_true",
                    help="Save binary min(RGB) >= 254 masks into inpaint_masks/ (human only; forbidden in 3dgs)")
    ap.add_argument("--mask", choices=["file", "alpha", "none"], default="file")
    ap.add_argument("--write-masks", "--write_masks", dest="write_masks", action="store_true",
                    help="Enable writing glare + border masks to sibling masks/ folder")
    ap.add_argument("--mask-naming", "--mask_naming", dest="mask_naming", choices=["stem", "colmap"], default="stem")
    ap.add_argument("--mask-channels", "--mask_channels", dest="mask_channels", type=int, choices=[0, 2, 3])
    ap.add_argument("--mask-dilate", "--mask_dilate", dest="mask_dilate", type=int)
    ap.add_argument("--holdout", choices=["none", "llff"], default="none",
                    help="Keep LLFF eval frames (i %% 8 == 0) untouched & excluded from pooled stats")
    ap.add_argument("--holdout-every", "--holdout_every", dest="holdout_every", type=int, default=8)
    ap.add_argument("--transform-holdout", "--transform_holdout", dest="transform_holdout", action="store_true",
                    help="Also apply the train-fitted curve to holdout frames (not recommended for baseline PSNR)")
    ap.add_argument("--compare", type=int, default=None,
                    help="Save diagnostic comparisons for only the top-N most affected frames")
    ap.add_argument("--no-diagnostics", "--no_diagnostics", dest="no_diagnostics", action="store_true")
    ap.add_argument("--group-failures", "--group_failures", dest="group_failures", action="store_true",
                    help="Classify and symlink images into failure-mode folders + CSV/JSON report")
    ap.add_argument("--jpeg-quality", "--jpeg_quality", dest="jpeg_quality", type=int, default=98)
    ap.add_argument("--self-test", "--self_test", dest="self_test", action="store_true",
                    help="Run built-in 512x512 synthetic greenhouse verification suite and exit")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    a = ap.parse_args(argv)

    if a.self_test:
        return 0 if run_self_test() else 1
    if a.profile == "3dgs" and a.export_inpaint_masks:
        ap.error("--export-inpaint-masks is forbidden in --profile 3dgs (human profile only).")

    cfg = GS if a.profile == "3dgs" else HUMAN
    if a.max_lum is not None:
        cfg = replace(cfg, max_lum=a.max_lum, alpha=None)
    if a.max_lum_delta is not None:
        cfg = replace(cfg, max_lum_delta=a.max_lum_delta, alpha=None)
    if a.alpha is not None:
        cfg = replace(cfg, alpha=a.alpha)
    if a.clip_cap is not None:
        if a.profile == "3dgs":
            print("[WARNING] --clip-cap is ignored in --profile 3dgs to guarantee strict pointwise monotonicity.")
        else:
            cfg = replace(cfg, clip_cap=a.clip_cap)
    if a.shadow_lift is not None:
        cfg = replace(cfg, shadow_lift=a.shadow_lift)
    if a.export_inpaint_masks:
        cfg = replace(cfg, export_inpaint_masks=True)
    if a.mask_channels is not None:
        cfg = replace(cfg, mask_channels=a.mask_channels)
    if a.mask_dilate is not None:
        cfg = replace(cfg, mask_dilate=a.mask_dilate)
    if a.write_masks:
        cfg = replace(
            cfg,
            mask_channels=cfg.mask_channels if cfg.mask_channels > 0 else 3,
            mask_black_borders=True,
        )
        a.mask = "file"
    if a.mask == "none":
        cfg = replace(cfg, mask_channels=0, mask_black_borders=False)
    cfg = enforce_profile_safety(replace(cfg, jpeg_quality=a.jpeg_quality))

    src_arg = a.input_dir or a.folder
    target_dir = Path(src_arg).resolve() if src_arg is not None else Path(__file__).resolve().parent
    out_path = Path(a.output_dir).resolve() if a.output_dir is not None else None

    process_folder(
        target_dir, cfg, output_dir=out_path, run_name=a.run_name, overwrite=a.overwrite,
        mask_mode=a.mask, mask_naming=a.mask_naming,
        fixed_dark_thr=a.dark_thr, fixed_bright_thr=a.bright_thr,
        holdout=a.holdout, holdout_every=a.holdout_every, transform_holdout=a.transform_holdout,
        compare_n=a.compare, diagnostics=not a.no_diagnostics, group_failures=a.group_failures,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())