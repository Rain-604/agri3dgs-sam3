#!/usr/bin/env bash
# Train and compare baseline vs. specular-mask / finer-densification 3DGS on one scene.
#
# Usage:
#   ./run_all.sh <scene_dir> [output_root]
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
  echo "Usage: $0 <scene_dir> [output_root]" >&2
  exit 1
fi

SRC="$1"
SCENE_NAME="$(basename "$SRC")"
VARIANT_ROOT="${2:-$SCRIPT_DIR/variants/$SCENE_NAME}"
BASE_EVAL="$VARIANT_ROOT/baseline_eval"
OURS_273="$VARIANT_ROOT/mask_sharp_273"

if [[ ! -d "$SRC/images" || ! -d "$SRC/sparse" ]]; then
  echo "Error: expected images/ and sparse/ inside $SRC" >&2
  exit 1
fi

cd "$SCRIPT_DIR"

COMMON_FLAGS=(
  --eval
  --iterations "$ITERATIONS"
  --save_iterations "$ITERATIONS"
  --test_iterations "$ITERATIONS"
  --disable_viewer
)

# 1. Baseline evaluation split
VARIANT=baseline "$PYTHON" train_variant.py -s "$SRC" -m "$BASE_EVAL" "${COMMON_FLAGS[@]}"
"$PYTHON" render.py -m "$BASE_EVAL" --iteration "$ITERATIONS" --skip_train
"$PYTHON" metrics.py -m "$BASE_EVAL"

# 2. Specular-mask + finer densification variant (requires FAILURE_TOOLS_DIR/variant_hooks.py)
VARIANT=mask "$PYTHON" train_variant.py -s "$SRC" -m "$OURS_273" "${COMMON_FLAGS[@]}" --densify_grad_threshold 0.00015
"$PYTHON" render.py -m "$OURS_273" --iteration "$ITERATIONS" --skip_train
"$PYTHON" metrics.py -m "$OURS_273"

# 3. Side-by-side visual comparisons (6-sample summary + all test views)
"$PYTHON" compare_renders.py \
  --ours "$OURS_273" \
  --baseline "$BASE_EVAL" \
  --iteration "$ITERATIONS" \
  --out-dir "$VARIANT_ROOT/comparisons/mask_sharp_273_vs_baseline_6" \
  --num-samples 6

"$PYTHON" compare_renders.py \
  --ours "$OURS_273" \
  --baseline "$BASE_EVAL" \
  --iteration "$ITERATIONS" \
  --out-dir "$VARIANT_ROOT/comparisons/mask_sharp_273_vs_baseline_all" \
  --num-samples 40

if [[ -d "$VARIANT_ROOT/clean_mask_sharp/test/ours_${ITERATIONS}/renders" ]]; then
  "$PYTHON" compare_renders.py \
    --ours "$VARIANT_ROOT/clean_mask_sharp" \
    --baseline "$BASE_EVAL" \
    --iteration "$ITERATIONS" \
    --out-dir "$VARIANT_ROOT/comparisons/clean_mask_sharp_vs_baseline_6" \
    --num-samples 6
fi

echo "=== ALL TRAINING, METRICS, AND COMPARISON RENDERS COMPLETE ==="
