#!/usr/bin/env bash
# Batch baseline vs. variant training, rendering, metrics, and visual comparison
# across every COLMAP scene under a dataset directory.
#
# Usage:
#   ./run_all_compare.sh <dataset_root> [output_root]
#
# Optional environment variables:
#   PYTHON             Python executable (default: python3)
#   ITERATIONS         Training iterations (default: 30000)
#   FAILURE_TOOLS_DIR  Path to external failure_tools/ containing variant_hooks.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
ITERATIONS="${ITERATIONS:-30000}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset_root> [output_root]" >&2
  exit 1
fi

DATASET_ROOT="$1"
OUT_ROOT="${2:-$SCRIPT_DIR/variants}"

cd "$SCRIPT_DIR"

COMMON_FLAGS=(
  --eval
  --iterations "$ITERATIONS"
  --save_iterations "$ITERATIONS"
  --test_iterations "$ITERATIONS"
  --disable_viewer
)

for SRC in "$DATASET_ROOT"/*; do
  [[ -d "$SRC/images" && -d "$SRC/sparse" ]] || continue

  SCENE_NAME="$(basename "$SRC")"
  VARIANT_ROOT="$OUT_ROOT/$SCENE_NAME"
  BASE_EVAL="$VARIANT_ROOT/baseline_eval"
  OURS_273="$VARIANT_ROOT/mask_sharp_273"
  OURS_CLEAN="$VARIANT_ROOT/clean_mask_sharp"

  echo "========================================================"
  echo "Processing Scene: $SCENE_NAME"
  echo "========================================================"

  # 1. Baseline
  if [[ ! -f "$BASE_EVAL/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" ]]; then
    VARIANT=baseline "$PYTHON" train_variant.py -s "$SRC" -m "$BASE_EVAL" "${COMMON_FLAGS[@]}"
  fi
  "$PYTHON" render.py -m "$BASE_EVAL" --iteration "$ITERATIONS" --skip_train
  "$PYTHON" metrics.py -m "$BASE_EVAL"

  # 2. Specular-mask + finer densification
  if [[ ! -f "$OURS_273/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" ]]; then
    VARIANT=mask "$PYTHON" train_variant.py -s "$SRC" -m "$OURS_273" "${COMMON_FLAGS[@]}" --densify_grad_threshold 0.00015
  fi
  "$PYTHON" render.py -m "$OURS_273" --iteration "$ITERATIONS" --skip_train
  "$PYTHON" metrics.py -m "$OURS_273"

  # 3. Visual comparison sheets
  "$PYTHON" compare_renders.py \
    --ours "$OURS_273" \
    --baseline "$BASE_EVAL" \
    --iteration "$ITERATIONS" \
    --out-dir "$VARIANT_ROOT/comparisons/mask_sharp_273_vs_baseline_6" \
    --num-samples 6

  # 4. Also compare clean_mask_sharp if already trained
  if [[ -d "$OURS_CLEAN/test/ours_${ITERATIONS}/renders" ]]; then
    "$PYTHON" compare_renders.py \
      --ours "$OURS_CLEAN" \
      --baseline "$BASE_EVAL" \
      --iteration "$ITERATIONS" \
      --out-dir "$VARIANT_ROOT/comparisons/clean_mask_sharp_vs_baseline_6" \
      --num-samples 6
  fi
done

echo "=== ALL SCENES AND VARIANTS COMPLETE ==="
