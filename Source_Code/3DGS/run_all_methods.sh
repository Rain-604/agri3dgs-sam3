#!/usr/bin/env bash
# =============================================================================
# run_all_methods.sh
# Unified all-methods 3DGS benchmark & failure-mitigation pipeline.
#
# Runs every method on one scene OR on every COLMAP scene under a dataset folder,
# writing each method's models, renders, metrics, and diagnostics into its own
# isolated folder, then builds a unified cross-method comparison summary.
#
# Usage:
#   ./run_all_methods.sh <scene_or_dataset_dir> [output_root]
#
# Examples:
#   # Single scene (must contain images/ and sparse/):
#   PYTHON=/vol/research/agri3dgs/miniconda3/envs/gsplat/bin/python \
#     ./run_all_methods.sh /path/to/Sector_Nearside_20251208T074031Z_3 ./all_methods_results
#
#   # All scenes inside hemispherical_lightfields/:
#   PYTHON=/vol/research/agri3dgs/miniconda3/envs/gsplat/bin/python \
#     ./run_all_methods.sh /path/to/hemispherical_lightfields ./all_methods_results
#
#   # Preview planned steps without executing:
#   DRY_RUN=1 ./run_all_methods.sh /path/to/scene ./all_methods_results
#
#   # Run only a subset of methods:
#   METHODS="baseline remove_views edit_sh adaptive_brightness" \
#     ./run_all_methods.sh /path/to/scene ./all_methods_results
#
# Optional Environment Variables:
#   PYTHON                  Python interpreter in your gsplat env (default: python3)
#   ITERATIONS              Training iterations (default: 30000)
#   METHODS                 Space-separated list of methods to run (default: all 6):
#                           "baseline remove_views mask_sharp edit_sh adaptive_brightness prune"
#   FORCE                   1 = overwrite/re-run existing outputs (default: 0, resumable)
#   DRY_RUN                 1 = print commands only, do not execute (default: 0)
#   REUSE_EXISTING_BASELINE 1 = symlink <scene>/model/point_cloud if present (default: 0)
#   BEFORE_AFTER_ALL_FRAMES 1 = render 3x4 diagnostic grid for ALL test frames (default: 1; 0 = top 6)
#
#   Method 1 (Remove Failure Views):
#     MIN_PSNR=18.0   MAX_MSE=0.008   REMOVE_VIEWS_VARIANT=mask   REMOVE_VIEWS_DENSIFY=0.00015
#   Method 2 (Specular Mask + Sharp):
#     MASK_DENSIFY=0.00015
#   Method 3 (Edit SH / Specular Filter):
#     SPEC_MODE=knn   SPEC_MARGIN=0.3   SPEC_CEILING=2.0   SPEC_CHROMA=0   SPEC_SIGMA=0.25
#   Method 4 (Adaptive Brightness OKLab):
#     MAX_LUM=0.65    ALPHA=""          SHADOW_LIFT=0.35
#   Method 5 (Prune Gaussians):
#     PRUNE_F3=off    RUN_PRUNE_ABLATION=1
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GS_DIR="${GS_DIR:-$SCRIPT_DIR/gaussian-splatting}"
TOOLS_DIR="${FAILURE_TOOLS_DIR:-$SCRIPT_DIR/failure_tools}"
PYTHON="${PYTHON:-python3}"
ITERATIONS="${ITERATIONS:-30000}"
METHODS="${METHODS:-baseline remove_views mask_sharp edit_sh adaptive_brightness prune}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
REUSE_EXISTING_BASELINE="${REUSE_EXISTING_BASELINE:-0}"
BEFORE_AFTER_ALL_FRAMES="${BEFORE_AFTER_ALL_FRAMES:-1}"

BA_EXTRA=()
[[ "$BEFORE_AFTER_ALL_FRAMES" -eq 1 ]] && BA_EXTRA=(--all-frames)

# Method-specific hyperparameters
MIN_PSNR="${MIN_PSNR:-18.0}"
MAX_MSE="${MAX_MSE:-0.008}"
REMOVE_VIEWS_VARIANT="${REMOVE_VIEWS_VARIANT:-mask}"
REMOVE_VIEWS_DENSIFY="${REMOVE_VIEWS_DENSIFY:-0.00015}"

MASK_DENSIFY="${MASK_DENSIFY:-0.00015}"

SPEC_MODE="${SPEC_MODE:-knn}"
SPEC_MARGIN="${SPEC_MARGIN:-0.3}"
SPEC_CEILING="${SPEC_CEILING:-2.0}"
SPEC_CHROMA="${SPEC_CHROMA:-0}"
SPEC_SIGMA="${SPEC_SIGMA:-0.25}"

MAX_LUM="${MAX_LUM:-0.65}"
ALPHA="${ALPHA:-}"
SHADOW_LIFT="${SHADOW_LIFT:-0.35}"

PRUNE_F3="${PRUNE_F3:-off}"
RUN_PRUNE_ABLATION="${RUN_PRUNE_ABLATION:-1}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <scene_or_dataset_dir> [output_root]" >&2
  exit 1
fi

INPUT_PATH="$(cd "$1" && pwd)"
OUT_ROOT="${2:-$SCRIPT_DIR/all_methods_results}"
mkdir -p "$OUT_ROOT"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd)"

if [[ ! -d "$GS_DIR" || ! -f "$GS_DIR/train.py" ]]; then
  echo "Error: gaussian-splatting directory not found at $GS_DIR" >&2
  exit 1
fi
if [[ ! -d "$TOOLS_DIR" || ! -f "$TOOLS_DIR/select_frames.py" ]]; then
  echo "Error: failure_tools directory not found at $TOOLS_DIR" >&2
  exit 1
fi

# Discover scenes: either INPUT_PATH itself is a scene, or its subdirectories are scenes
SCENES=()
if [[ -d "$INPUT_PATH/images" && -d "$INPUT_PATH/sparse" ]]; then
  SCENES+=("$INPUT_PATH")
else
  for d in "$INPUT_PATH"/*; do
    [[ -d "$d/images" && -d "$d/sparse" ]] && SCENES+=("$d")
  done
fi

if [[ ${#SCENES[@]} -eq 0 ]]; then
  echo "Error: no valid COLMAP scenes (with images/ and sparse/) found under $INPUT_PATH" >&2
  exit 1
fi

has_method() {
  [[ " $METHODS " == *" $1 "* ]]
}

has_pngs() {
  [[ -d "$1" ]] && compgen -G "$1/*.png" > /dev/null
}

run_step() {
  local log_file="$1"
  shift
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [DRY-RUN] $*  (> $log_file)"
    return 0
  fi
  mkdir -p "$(dirname "$log_file")"
  "$@" > "$log_file" 2>&1
}

make_gt_vs_render() {
  local log_file="$1"
  local gt_dir="$2"
  local base_dir="$3"
  local meth_dir="$4"
  local out_dir="$5"
  local meth_label="$6"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [DRY-RUN] make_gt_vs_render ($meth_label) -> $out_dir  (> $log_file)"
    return 0
  fi
  mkdir -p "$(dirname "$log_file")" "$out_dir"
  "$PYTHON" - "$gt_dir" "$base_dir" "$meth_dir" "$out_dir" "$meth_label" > "$log_file" 2>&1 <<'PYEOF'
import csv, sys
from pathlib import Path
import cv2, numpy as np

gt_dir, base_dir, meth_dir, out_dir = map(Path, sys.argv[1:5])
meth_label = sys.argv[5]
out_dir.mkdir(parents=True, exist_ok=True)

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-10 else 10.0 * np.log10((255.0 ** 2) / mse)

def label_img(im, text):
    out = im.copy()
    s = max(0.5, min(1.0, out.shape[1] / 900.0))
    bar = int(34 * s) + 10
    out[:bar] = (out[:bar].astype(np.float32) * 0.45).astype(np.uint8)
    cv2.putText(out, text, (10, int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 255, 100), max(1, int(2 * s)), cv2.LINE_AA)
    return out

rows = []
for gp in sorted(gt_dir.glob("*.png")):
    bp, mp = base_dir / gp.name, meth_dir / gp.name
    if not (bp.exists() and mp.exists()):
        continue
    gt, br, mr = cv2.imread(str(gp)), cv2.imread(str(bp)), cv2.imread(str(mp))
    if gt is None or br is None or mr is None:
        continue
    if mr.shape[:2] != gt.shape[:2]:
        mr = cv2.resize(mr, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    if br.shape[:2] != gt.shape[:2]:
        br = cv2.resize(br, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    p_base, p_meth = psnr(gt, br), psnr(gt, mr)
    rows.append({
        "view": gp.name,
        "psnr_baseline": round(p_base, 3),
        "psnr_method": round(p_meth, 3),
        "delta_psnr": round(p_meth - p_base, 3),
    })
    sep = np.full((gt.shape[0], 4, 3), 255, dtype=np.uint8)
    strip = np.hstack([
        label_img(gt, f"GT ({gp.stem})"), sep,
        label_img(br, f"Baseline | PSNR={p_base:.2f} dB"), sep,
        label_img(mr, f"{meth_label} | PSNR={p_meth:.2f} dB ({p_meth - p_base:+.2f})"),
    ])
    cv2.imwrite(str(out_dir / f"{gp.stem}_gt_vs_render.png"), strip)

if rows:
    with (out_dir / "gt_vs_render.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["view", "psnr_baseline", "psnr_method", "delta_psnr"])
        w.writeheader()
        w.writerows(rows)
print(f"Wrote {len(rows)} gt_vs_render strips + gt_vs_render.csv -> {out_dir}")
PYEOF
}

COMMON_TRAIN_FLAGS=(
  --eval
  --iterations "$ITERATIONS"
  --save_iterations "$ITERATIONS"
  --test_iterations "$ITERATIONS"
  --disable_viewer
)

echo "========================================================================"
echo "Agri3DGS Unified All-Methods Pipeline"
echo "  Python      : $PYTHON"
echo "  3DGS Repo   : $GS_DIR"
echo "  FailureTools: $TOOLS_DIR"
echo "  Output Root : $OUT_ROOT"
echo "  Iterations  : $ITERATIONS"
echo "  Methods     : $METHODS"
echo "  Scenes (${#SCENES[@]}) : $(printf '%s ' "${SCENES[@]##*/}")"
[[ "$DRY_RUN" -eq 1 ]] && echo "  Mode        : DRY RUN (no commands executed)"
echo "========================================================================"

for SRC in "${SCENES[@]}"; do
  SCENE_NAME="$(basename "$SRC")"
  SCENE_OUT="$OUT_ROOT/$SCENE_NAME"
  SPARSE_DIR="$SRC/sparse"
  [[ -d "$SPARSE_DIR/0" ]] && SPARSE_DIR="$SPARSE_DIR/0"

  echo
  echo "########################################################################"
  echo "Scene: $SCENE_NAME"
  echo "Output: $SCENE_OUT"
  echo "########################################################################"

  BASE_DIR="$SCENE_OUT/00_baseline"
  RM_DIR="$SCENE_OUT/01_remove_failure_views"
  MASK_DIR="$SCENE_OUT/02_specular_mask_sharp"
  SPEC_DIR="$SCENE_OUT/03_edit_sh_specular_filter"
  NORM_DIR="$SCENE_OUT/04_adaptive_brightness_oklab"
  PRUNE_DIR="$SCENE_OUT/05_prune_gaussians"
  SUM_DIR="$SCENE_OUT/06_summary"

  mkdir -p "$BASE_DIR/logs" "$SUM_DIR/logs"
  R="test/ours_${ITERATIONS}"
  BASE_PLY="$BASE_DIR/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"

  # --------------------------------------------------------------------------
  # METHOD 0: 00_baseline (Unmodified 3DGS --eval)
  # --------------------------------------------------------------------------
  if has_method "baseline" || [[ ! -f "$BASE_PLY" ]] || ! has_pngs "$BASE_DIR/$R/renders"; then
    echo "[00_baseline] Training/preparing baseline 3DGS..."
    if [[ "$REUSE_EXISTING_BASELINE" -eq 1 && -f "$SRC/model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" && -f "$SRC/model/cfg_args" ]]; then
      if [[ "$DRY_RUN" -eq 0 ]]; then
        cp "$SRC/model/cfg_args" "$SRC/model/cameras.json" "$BASE_DIR/" 2>/dev/null || true
        sed -i 's/eval=False/eval=True/' "$BASE_DIR/cfg_args"
        ln -sfn "$SRC/model/point_cloud" "$BASE_DIR/point_cloud"
      else
        echo "  [DRY-RUN] reuse existing baseline from $SRC/model"
      fi
    elif [[ "$FORCE" -eq 1 || ! -f "$BASE_PLY" ]]; then
      run_step "$BASE_DIR/logs/train.log" \
        env FAILURE_TOOLS_DIR="$TOOLS_DIR" VARIANT=baseline \
        "$PYTHON" "$GS_DIR/train_variant.py" -s "$SRC" -m "$BASE_DIR" "${COMMON_TRAIN_FLAGS[@]}" \
        || { echo "  FAILED: 00_baseline train (see $BASE_DIR/logs/train.log)"; continue; }
    else
      echo "  [skip] baseline checkpoint exists"
    fi

    if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$BASE_DIR/$R/renders"; then
      run_step "$BASE_DIR/logs/render_test.log" \
        "$PYTHON" "$GS_DIR/render.py" -m "$BASE_DIR" --iteration "$ITERATIONS" --skip_train \
        || { echo "  FAILED: 00_baseline test render"; continue; }
    fi
    if [[ "$FORCE" -eq 1 || ! -f "$BASE_DIR/results.json" ]] || grep -q "NaN" "$BASE_DIR/results.json" 2>/dev/null; then
      run_step "$BASE_DIR/logs/metrics.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$BASE_DIR" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # METHOD 1: 01_remove_failure_views (estimate_blur_sigma + select_frames + KEEP_FRAMES)
  # --------------------------------------------------------------------------
  if has_method "remove_views"; then
    echo "[01_remove_failure_views] Scoring training views & retraining without failure frames..."
    mkdir -p "$RM_DIR/logs" "$RM_DIR/blur_sigma" "$RM_DIR/model" "$RM_DIR/comparisons" "$RM_DIR/before_after" "$RM_DIR/gt_vs_render"

    # Render training views of baseline so estimate_blur_sigma can score every training frame
    if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$BASE_DIR/train/ours_${ITERATIONS}/renders"; then
      run_step "$RM_DIR/logs/render_baseline_train.log" \
        "$PYTHON" "$GS_DIR/render.py" -m "$BASE_DIR" --iteration "$ITERATIONS" --skip_test \
        || echo "  WARN: baseline train render failed"
    fi

    if [[ "$FORCE" -eq 1 || ! -f "$RM_DIR/blur_sigma/blur_sigma.csv" ]]; then
      run_step "$RM_DIR/logs/estimate_blur_sigma.log" \
        "$PYTHON" "$TOOLS_DIR/estimate_blur_sigma.py" \
        --gt "$BASE_DIR/train/ours_${ITERATIONS}/gt" \
        --render "$BASE_DIR/train/ours_${ITERATIONS}/renders" \
        --out "$RM_DIR/blur_sigma" \
        || echo "  WARN: estimate_blur_sigma.py failed"
    fi

    if [[ "$FORCE" -eq 1 || ! -f "$RM_DIR/keep_clean.txt" ]]; then
      run_step "$RM_DIR/logs/select_frames.log" \
        "$PYTHON" "$TOOLS_DIR/select_frames.py" \
        --csv "$RM_DIR/blur_sigma/blur_sigma.csv" \
        --out "$RM_DIR/keep_clean.txt" \
        --min-psnr "$MIN_PSNR" \
        --max-mse "$MAX_MSE" \
        || echo "  WARN: select_frames.py failed"
    fi

    RM_PLY="$RM_DIR/model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
    if [[ "$FORCE" -eq 1 || ! -f "$RM_PLY" ]]; then
      run_step "$RM_DIR/logs/train.log" \
        env FAILURE_TOOLS_DIR="$TOOLS_DIR" VARIANT="$REMOVE_VIEWS_VARIANT" KEEP_FRAMES="$RM_DIR/keep_clean.txt" \
        "$PYTHON" "$GS_DIR/train_variant.py" -s "$SRC" -m "$RM_DIR/model" "${COMMON_TRAIN_FLAGS[@]}" \
        --densify_grad_threshold "$REMOVE_VIEWS_DENSIFY" \
        || echo "  FAILED: 01_remove_failure_views train (see $RM_DIR/logs/train.log)"
    else
      echo "  [skip] 01_remove_failure_views checkpoint exists"
    fi

    if [[ "$DRY_RUN" -eq 1 || -f "$RM_PLY" ]]; then
      if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$RM_DIR/model/$R/renders"; then
        run_step "$RM_DIR/logs/render.log" \
          "$PYTHON" "$GS_DIR/render.py" -m "$RM_DIR/model" --iteration "$ITERATIONS" --skip_train || true
      fi
      run_step "$RM_DIR/logs/metrics.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$RM_DIR/model" || true
      run_step "$RM_DIR/logs/compare_renders.log" \
        "$PYTHON" "$GS_DIR/compare_renders.py" \
        --ours "$RM_DIR/model" --baseline "$BASE_DIR" --iteration "$ITERATIONS" \
        --out-dir "$RM_DIR/comparisons" --num-samples 6 || true
      run_step "$RM_DIR/logs/before_after.log" \
        "$PYTHON" "$TOOLS_DIR/before_after.py" ${BA_EXTRA[@]+"${BA_EXTRA[@]}"} \
        --a "$BASE_DIR/$R/renders" --b "$RM_DIR/model/$R/renders" \
        --gt "$BASE_DIR/$R/gt" --label-b "remove_views" --out "$RM_DIR/before_after" || true
      make_gt_vs_render "$RM_DIR/logs/gt_vs_render.log" \
        "$BASE_DIR/$R/gt" "$BASE_DIR/$R/renders" "$RM_DIR/model/$R/renders" \
        "$RM_DIR/gt_vs_render" "RemoveViews" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # METHOD 2: 02_specular_mask_sharp (Training-time VARIANT=mask + finer splitting)
  # --------------------------------------------------------------------------
  if has_method "mask_sharp"; then
    echo "[02_specular_mask_sharp] Training specular-mask + finer densification (grad_thr=$MASK_DENSIFY)..."
    mkdir -p "$MASK_DIR/logs" "$MASK_DIR/model" "$MASK_DIR/comparisons" "$MASK_DIR/before_after" "$MASK_DIR/gt_vs_render"
    MASK_PLY="$MASK_DIR/model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"

    if [[ "$FORCE" -eq 1 || ! -f "$MASK_PLY" ]]; then
      run_step "$MASK_DIR/logs/train.log" \
        env FAILURE_TOOLS_DIR="$TOOLS_DIR" VARIANT=mask \
        "$PYTHON" "$GS_DIR/train_variant.py" -s "$SRC" -m "$MASK_DIR/model" "${COMMON_TRAIN_FLAGS[@]}" \
        --densify_grad_threshold "$MASK_DENSIFY" \
        || echo "  FAILED: 02_specular_mask_sharp train (see $MASK_DIR/logs/train.log)"
    else
      echo "  [skip] 02_specular_mask_sharp checkpoint exists"
    fi

    if [[ "$DRY_RUN" -eq 1 || -f "$MASK_PLY" ]]; then
      if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$MASK_DIR/model/$R/renders"; then
        run_step "$MASK_DIR/logs/render.log" \
          "$PYTHON" "$GS_DIR/render.py" -m "$MASK_DIR/model" --iteration "$ITERATIONS" --skip_train || true
      fi
      run_step "$MASK_DIR/logs/metrics.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$MASK_DIR/model" || true
      run_step "$MASK_DIR/logs/compare_renders.log" \
        "$PYTHON" "$GS_DIR/compare_renders.py" \
        --ours "$MASK_DIR/model" --baseline "$BASE_DIR" --iteration "$ITERATIONS" \
        --out-dir "$MASK_DIR/comparisons" --num-samples 6 || true
      run_step "$MASK_DIR/logs/before_after.log" \
        "$PYTHON" "$TOOLS_DIR/before_after.py" ${BA_EXTRA[@]+"${BA_EXTRA[@]}"} \
        --a "$BASE_DIR/$R/renders" --b "$MASK_DIR/model/$R/renders" \
        --gt "$BASE_DIR/$R/gt" --label-b "mask_sharp" --out "$MASK_DIR/before_after" || true
      make_gt_vs_render "$MASK_DIR/logs/gt_vs_render.log" \
        "$BASE_DIR/$R/gt" "$BASE_DIR/$R/renders" "$MASK_DIR/model/$R/renders" \
        "$MASK_DIR/gt_vs_render" "MaskSharp" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # METHOD 3: 03_edit_sh_specular_filter (Post-training SH low-pass + highlight soft-knee)
  # --------------------------------------------------------------------------
  if has_method "edit_sh"; then
    echo "[03_edit_sh_specular_filter] Running specular_filter.py (mode=$SPEC_MODE, sigma=$SPEC_SIGMA)..."
    mkdir -p "$SPEC_DIR/logs" "$SPEC_DIR/model/point_cloud/iteration_${ITERATIONS}" "$SPEC_DIR/before_after" "$SPEC_DIR/gt_vs_render"
    SPEC_PLY="$SPEC_DIR/model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"

    if [[ "$DRY_RUN" -eq 0 ]]; then
      cp "$BASE_DIR/cfg_args" "$BASE_DIR/cameras.json" "$SPEC_DIR/model/" 2>/dev/null || true
    fi

    if [[ "$FORCE" -eq 1 || ! -f "$SPEC_PLY" ]]; then
      run_step "$SPEC_DIR/logs/specular_filter.log" \
        "$PYTHON" "$TOOLS_DIR/specular_filter.py" "$BASE_PLY" "$SPEC_PLY" \
        --region_all --mode "$SPEC_MODE" --margin "$SPEC_MARGIN" \
        --ceiling "$SPEC_CEILING" --chroma "$SPEC_CHROMA" --sigma "$SPEC_SIGMA" \
        || echo "  FAILED: 03_edit_sh_specular_filter (see $SPEC_DIR/logs/specular_filter.log)"
    else
      echo "  [skip] 03_edit_sh_specular_filter .ply exists"
    fi

    if [[ "$DRY_RUN" -eq 1 || -f "$SPEC_PLY" ]]; then
      if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$SPEC_DIR/model/$R/renders"; then
        run_step "$SPEC_DIR/logs/render.log" \
          "$PYTHON" "$GS_DIR/render.py" -m "$SPEC_DIR/model" --iteration "$ITERATIONS" --skip_train || true
      fi
      run_step "$SPEC_DIR/logs/metrics.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$SPEC_DIR/model" || true
      run_step "$SPEC_DIR/logs/before_after.log" \
        "$PYTHON" "$TOOLS_DIR/before_after.py" ${BA_EXTRA[@]+"${BA_EXTRA[@]}"} \
        --a "$BASE_DIR/$R/renders" --b "$SPEC_DIR/model/$R/renders" \
        --gt "$BASE_DIR/$R/gt" --label-b "edit_sh" --out "$SPEC_DIR/before_after" || true
      make_gt_vs_render "$SPEC_DIR/logs/gt_vs_render.log" \
        "$BASE_DIR/$R/gt" "$BASE_DIR/$R/renders" "$SPEC_DIR/model/$R/renders" \
        "$SPEC_DIR/gt_vs_render" "EditSH" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # METHOD 4: 04_adaptive_brightness_oklab (OKLab 2D normalization + 3DGS retraining)
  # --------------------------------------------------------------------------
  if has_method "adaptive_brightness"; then
    echo "[04_adaptive_brightness_oklab] Running OKLab normalization + 3DGS retraining..."
    NORM_SCENE="$NORM_DIR/normalized_scene"
    mkdir -p "$NORM_DIR/logs" "$NORM_SCENE" "$NORM_DIR/model" "$NORM_DIR/before_after" "$NORM_DIR/gt_vs_render"

    IMG_ARGS=(--profile 3dgs --shadow-lift "$SHADOW_LIFT" --holdout llff --compare 6 --write-masks --group-failures --overwrite)
    if [[ -n "$ALPHA" ]]; then
      IMG_ARGS+=(--alpha "$ALPHA")
    else
      IMG_ARGS+=(--max-lum "$MAX_LUM")
    fi

    if [[ "$FORCE" -eq 1 || ! -f "$NORM_SCENE/failure_groups/summary.json" ]]; then
      [[ "$DRY_RUN" -eq 0 ]] && ln -sfn "$SRC/sparse" "$NORM_SCENE/sparse"
      run_step "$NORM_DIR/logs/image_processing.log" \
        "$PYTHON" -u "$TOOLS_DIR/image_processing.py" "${IMG_ARGS[@]}" \
        --input "$SRC/images" --output "$NORM_SCENE/images" \
        || echo "  FAILED: image_processing.py (see $NORM_DIR/logs/image_processing.log)"
    else
      echo "  [skip] OKLab normalized images exist"
    fi

    NORM_PLY="$NORM_DIR/model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
    if [[ "$FORCE" -eq 1 || ! -f "$NORM_PLY" ]]; then
      run_step "$NORM_DIR/logs/train.log" \
        "$PYTHON" "$GS_DIR/train.py" -s "$NORM_SCENE" -m "$NORM_DIR/model" "${COMMON_TRAIN_FLAGS[@]}" \
        || echo "  FAILED: 04_adaptive_brightness_oklab train (see $NORM_DIR/logs/train.log)"
    else
      echo "  [skip] 04_adaptive_brightness_oklab checkpoint exists"
    fi

    if [[ "$DRY_RUN" -eq 1 || -f "$NORM_PLY" ]]; then
      if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$NORM_DIR/model/$R/renders"; then
        run_step "$NORM_DIR/logs/render.log" \
          "$PYTHON" "$GS_DIR/render.py" -m "$NORM_DIR/model" --iteration "$ITERATIONS" --skip_train || true
      fi
      run_step "$NORM_DIR/logs/metrics.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$NORM_DIR/model" || true
      run_step "$NORM_DIR/logs/before_after.log" \
        "$PYTHON" "$TOOLS_DIR/before_after.py" ${BA_EXTRA[@]+"${BA_EXTRA[@]}"} \
        --a "$BASE_DIR/$R/renders" --b "$NORM_DIR/model/$R/renders" \
        --gt "$BASE_DIR/$R/gt" --label-b "oklab" --out "$NORM_DIR/before_after" || true
      make_gt_vs_render "$NORM_DIR/logs/gt_vs_render.log" \
        "$BASE_DIR/$R/gt" "$BASE_DIR/$R/renders" "$NORM_DIR/model/$R/renders" \
        "$NORM_DIR/gt_vs_render" "OKLab" || true
      run_step "$NORM_DIR/logs/triptych.log" \
        "$PYTHON" "$TOOLS_DIR/triptych.py" \
        --gt "$BASE_DIR/$R/gt" \
        --variant "baseline=$BASE_DIR/$R/renders" \
        --variant "norm=$NORM_DIR/model/$R/renders" \
        --out "$NORM_DIR/triptych" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # METHOD 5: 05_prune_gaussians (Post-training 3D Gaussian pruning + per-filter ablation)
  # --------------------------------------------------------------------------
  if has_method "prune"; then
    echo "[05_prune_gaussians] Pruning 3D Gaussians (F3=$PRUNE_F3, ablation=$RUN_PRUNE_ABLATION)..."
    mkdir -p "$PRUNE_DIR/logs" "$PRUNE_DIR/pruned/point_cloud/iteration_${ITERATIONS}" "$PRUNE_DIR/before_after" "$PRUNE_DIR/gt_vs_render"
    PRUNE_PLY="$PRUNE_DIR/pruned/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"

    if [[ "$DRY_RUN" -eq 0 ]]; then
      cp "$BASE_DIR/cfg_args" "$BASE_DIR/cameras.json" "$PRUNE_DIR/pruned/" 2>/dev/null || true
    fi

    PRUNE_EXTRA=()
    [[ "$PRUNE_F3" = "off" ]] && PRUNE_EXTRA=(--max_brightness 1e9)

    if [[ "$FORCE" -eq 1 || ! -f "$PRUNE_PLY" ]]; then
      run_step "$PRUNE_DIR/logs/prune.log" \
        "$PYTHON" "$TOOLS_DIR/prune_gaussians.py" \
        --ply_path "$BASE_PLY" --colmap_dir "$SPARSE_DIR" --images_dir "$SRC/images" \
        --exclude_test llff "${PRUNE_EXTRA[@]}" --output_path "$PRUNE_PLY" \
        || echo "  FAILED: prune_gaussians.py (see $PRUNE_DIR/logs/prune.log)"
    else
      echo "  [skip] 05_prune_gaussians .ply exists"
    fi

    if [[ "$DRY_RUN" -eq 1 || -f "$PRUNE_PLY" ]]; then
      if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$PRUNE_DIR/pruned/$R/renders"; then
        run_step "$PRUNE_DIR/logs/render_pruned.log" \
          "$PYTHON" "$GS_DIR/render.py" -m "$PRUNE_DIR/pruned" --iteration "$ITERATIONS" --skip_train || true
      fi
      run_step "$PRUNE_DIR/logs/metrics_pruned.log" "$PYTHON" "$GS_DIR/metrics.py" -m "$PRUNE_DIR/pruned" || true
      run_step "$PRUNE_DIR/logs/before_after.log" \
        "$PYTHON" "$TOOLS_DIR/before_after.py" ${BA_EXTRA[@]+"${BA_EXTRA[@]}"} \
        --a "$BASE_DIR/$R/renders" --b "$PRUNE_DIR/pruned/$R/renders" \
        --gt "$BASE_DIR/$R/gt" --label-b "prune" --out "$PRUNE_DIR/before_after" || true
      make_gt_vs_render "$PRUNE_DIR/logs/gt_vs_render.log" \
        "$BASE_DIR/$R/gt" "$BASE_DIR/$R/renders" "$PRUNE_DIR/pruned/$R/renders" \
        "$PRUNE_DIR/gt_vs_render" "Pruned" || true
    fi

    if [[ "$RUN_PRUNE_ABLATION" -eq 1 ]]; then
      declare -A ABL_ARGS=(
        [only_cam]="--max_color_error 1e9 --max_brightness 1e9"
        [only_color]="--min_camera_distance 0 --max_brightness 1e9"
        [only_bright]="--min_camera_distance 0 --max_color_error 1e9"
        [all3]=""
      )
      ABL_VARIANTS=(--variant "baseline=$BASE_DIR/$R/renders")
      for v in only_cam only_color only_bright all3; do
        VDIR="$PRUNE_DIR/ablation/$v"
        VPLY="$VDIR/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
        mkdir -p "$VDIR/point_cloud/iteration_${ITERATIONS}"
        [[ "$DRY_RUN" -eq 0 ]] && cp "$BASE_DIR/cfg_args" "$BASE_DIR/cameras.json" "$VDIR/" 2>/dev/null || true

        if [[ "$FORCE" -eq 1 || ! -f "$VPLY" ]]; then
          # shellcheck disable=SC2086
          run_step "$PRUNE_DIR/logs/prune_${v}.log" \
            "$PYTHON" "$TOOLS_DIR/prune_gaussians.py" \
            --ply_path "$BASE_PLY" --colmap_dir "$SPARSE_DIR" --images_dir "$SRC/images" \
            --exclude_test llff ${ABL_ARGS[$v]} --output_path "$VPLY" || continue
        fi
        if [[ "$FORCE" -eq 1 ]] || ! has_pngs "$VDIR/$R/renders"; then
          run_step "$PRUNE_DIR/logs/render_${v}.log" \
            "$PYTHON" "$GS_DIR/render.py" -m "$VDIR" --iteration "$ITERATIONS" --skip_train || continue
        fi
        ABL_VARIANTS+=(--variant "${v}=$VDIR/$R/renders")
      done

      run_step "$PRUNE_DIR/logs/compare_ablation.log" \
        "$PYTHON" "$TOOLS_DIR/compare_variants.py" \
        --gt "$BASE_DIR/$R/gt" --baseline baseline --out "$PRUNE_DIR/compare_ablation" \
        --split test "${ABL_VARIANTS[@]}" || true
      run_step "$PRUNE_DIR/logs/triptych_ablation.log" \
        "$PYTHON" "$TOOLS_DIR/triptych.py" \
        --gt "$BASE_DIR/$R/gt" \
        --variant "baseline=$BASE_DIR/$R/renders" \
        --variant "only_color=$PRUNE_DIR/ablation/only_color/$R/renders" \
        --variant "only_bright=$PRUNE_DIR/ablation/only_bright/$R/renders" \
        --out "$PRUNE_DIR/triptych_ablation" || true
    fi
  fi

  # --------------------------------------------------------------------------
  # STAGE 6: 06_summary (Unified Cross-Method Paired Comparison & Table)
  # --------------------------------------------------------------------------
  echo "[06_summary] Building unified cross-method comparison for $SCENE_NAME..."
  if [[ "$DRY_RUN" -eq 0 ]] && has_pngs "$BASE_DIR/$R/gt" && has_pngs "$BASE_DIR/$R/renders"; then
    ALL_VARIANTS=(--variant "baseline=$BASE_DIR/$R/renders")
    has_pngs "$RM_DIR/model/$R/renders" && ALL_VARIANTS+=(--variant "remove_views=$RM_DIR/model/$R/renders")
    has_pngs "$MASK_DIR/model/$R/renders" && ALL_VARIANTS+=(--variant "mask_sharp=$MASK_DIR/model/$R/renders")
    has_pngs "$SPEC_DIR/model/$R/renders" && ALL_VARIANTS+=(--variant "edit_sh=$SPEC_DIR/model/$R/renders")
    has_pngs "$NORM_DIR/model/$R/renders" && ALL_VARIANTS+=(--variant "adaptive_brightness=$NORM_DIR/model/$R/renders")
    has_pngs "$PRUNE_DIR/pruned/$R/renders" && ALL_VARIANTS+=(--variant "prune=$PRUNE_DIR/pruned/$R/renders")

    if [[ ${#ALL_VARIANTS[@]} -gt 2 ]]; then
      run_step "$SUM_DIR/logs/compare_all.log" \
        "$PYTHON" "$TOOLS_DIR/compare_variants.py" \
        --gt "$BASE_DIR/$R/gt" --baseline baseline --out "$SUM_DIR/compare_all" \
        --split test "${ALL_VARIANTS[@]}" || true
      run_step "$SUM_DIR/logs/triptych_all.log" \
        "$PYTHON" "$TOOLS_DIR/triptych.py" \
        --gt "$BASE_DIR/$R/gt" "${ALL_VARIANTS[@]}" --out "$SUM_DIR/triptych_all" || true
    fi
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [DRY-RUN] compare_variants.py & triptych.py -> $SUM_DIR/"
  fi
done

# ----------------------------------------------------------------------------
# Master Summary CSV Across All Scenes & Methods
# ----------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 0 ]]; then
  echo
  echo "========================================================================"
  echo "Master Summary Across All Scenes & Methods"
  echo "========================================================================"
  "$PYTHON" - "$OUT_ROOT" "$ITERATIONS" <<'PYEOF'
import csv, json, math, sys
from pathlib import Path

out_root = Path(sys.argv[1])
iteration = int(sys.argv[2])

METHOD_DIRS = [
    ("00_baseline", "00_baseline", None),
    ("01_remove_failure_views", "01_remove_failure_views/model", "01_remove_failure_views/before_after/before_after.csv"),
    ("02_specular_mask_sharp", "02_specular_mask_sharp/model", "02_specular_mask_sharp/before_after/before_after.csv"),
    ("03_edit_sh_specular_filter", "03_edit_sh_specular_filter/model", "03_edit_sh_specular_filter/before_after/before_after.csv"),
    ("04_adaptive_brightness_oklab", "04_adaptive_brightness_oklab/model", "04_adaptive_brightness_oklab/before_after/before_after.csv"),
    ("05_prune_gaussians", "05_prune_gaussians/pruned", "05_prune_gaussians/before_after/before_after.csv"),
]

MASK_METRICS = [
    "gt_bright_pct", "orig_bright_pct", "mod_bright_pct", "changed_px",
    "psnr_orig", "psnr_mod", "delta_psnr",
    "mae_orig", "mae_mod", "delta_mae",
    "mae_in_bright_orig", "mae_in_bright_mod", "delta_mae_in_bright",
    "mae_out_bright_orig", "mae_out_bright_mod", "delta_mae_out_bright",
    "edit_in_bright_recall", "edit_in_bright_precision", "edit_vs_bright_iou",
    "mean_change_in_bright", "mean_change_out_bright",
    "white_before", "white_after", "p99_over_p50_before", "p99_over_p50_after",
]

def ply_vertex_count(ply_path: Path):
    if not ply_path.is_file():
        return ""
    with open(ply_path, "rb") as f:
        for _ in range(100):
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                return int(line.split()[2])
            if line == "end_header":
                break
    return ""

def mean_csv_cols(csv_path: Path, cols):
    if not csv_path.is_file():
        return None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rs = list(csv.DictReader(f))
    if not rs:
        return None
    out = {}
    for c in cols:
        vals = []
        for r in rs:
            v = r.get(c, "")
            if v != "" and v is not None:
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        vals.append(fv)
                except ValueError:
                    pass
        out[c] = round(sum(vals) / len(vals), 5) if vals else ""
    return out

rows = []
mask_rows = []
for scene_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
    scene_rows = []
    scene_mask_rows = []
    for label, rel, ba_rel in METHOD_DIRS:
        mdir = scene_dir / rel
        res_file = mdir / "results.json"
        if res_file.is_file():
            data = json.loads(res_file.read_text(encoding="utf-8"))
            metrics = next(iter(data.values()), {})
            ply = mdir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
            row = {
                "scene": scene_dir.name,
                "method": label,
                "gaussians": ply_vertex_count(ply),
                "psnr": round(float(metrics.get("PSNR", 0.0)), 4),
                "ssim": round(float(metrics.get("SSIM", 0.0)), 4),
                "lpips": round(float(metrics.get("LPIPS", 0.0)), 4),
            }
            scene_rows.append(row)
            rows.append(row)

        if ba_rel:
            ba_means = mean_csv_cols(scene_dir / ba_rel, MASK_METRICS)
            if ba_means is not None:
                mrow = {"scene": scene_dir.name, "method": label, **ba_means}
                scene_mask_rows.append(mrow)
                mask_rows.append(mrow)

    if scene_rows:
        scene_csv = scene_dir / "06_summary" / "summary_table.csv"
        scene_csv.parent.mkdir(parents=True, exist_ok=True)
        with scene_csv.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=["scene", "method", "gaussians", "psnr", "ssim", "lpips"])
            w.writeheader()
            w.writerows(scene_rows)

    if scene_mask_rows:
        sm_csv = scene_dir / "06_summary" / "mask_evaluation_table.csv"
        sm_csv.parent.mkdir(parents=True, exist_ok=True)
        with sm_csv.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=["scene", "method"] + MASK_METRICS)
            w.writeheader()
            w.writerows(scene_mask_rows)

if rows:
    master_csv = out_root / "all_methods_summary.csv"
    with master_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["scene", "method", "gaussians", "psnr", "ssim", "lpips"])
        w.writeheader()
        w.writerows(rows)

    print(f"{'Scene':<32} {'Method':<30} {'Splats':>10} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
    print("-" * 102)
    for r in rows:
        print(f"{r['scene'][:31]:<32} {r['method']:<30} {str(r['gaussians']):>10} {r['psnr']:>8.3f} {r['ssim']:>8.4f} {r['lpips']:>8.4f}")
    print(f"\nSaved master summary CSV -> {master_csv}")
else:
    print("No results.json files found yet.")

if mask_rows:
    mask_csv = out_root / "all_methods_mask_evaluation.csv"
    with mask_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["scene", "method"] + MASK_METRICS)
        w.writeheader()
        w.writerows(mask_rows)
    print(f"Saved master mask-evaluation CSV -> {mask_csv}")
PYEOF
fi
