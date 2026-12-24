#!/usr/bin/env bash
# Train and diagnose 3DGS variants on an EPS drone footage scene.
#
# Usage:
#   ./run_drone_variants.sh <scene_dir> [output_root]
#
# Optional environment variables:
#   PYTHON             Python executable (default: python3)
#   ITERATIONS         Training iterations (default: 30000)
#   FAILURE_TOOLS_DIR  Optional directory with blur/comparison diagnostics & variant_hooks.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
ITERATIONS="${ITERATIONS:-30000}"
FAILURE_TOOLS_DIR="${FAILURE_TOOLS_DIR:-}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <scene_dir> [output_root]" >&2
  exit 1
fi

SRC="$1"
SCENE="$(basename "$SRC")"
OUT="${2:-$SCRIPT_DIR/variants_drone/$SCENE}"

if [[ ! -d "$SRC/images" || ! -d "$SRC/sparse" ]]; then
  echo "Error: need images/ and sparse/ inside $SRC" >&2
  exit 1
fi

cd "$SCRIPT_DIR"

COMMON=(
  --eval
  --iterations "$ITERATIONS"
  --save_iterations "$ITERATIONS"
  --test_iterations "$ITERATIONS"
  --disable_viewer
)

run_variant() {
  local name="$1"
  local var="$2"
  shift 2
  local model_dir="$OUT/$name"
  if [[ ! -f "$model_dir/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" ]]; then
    VARIANT="$var" "$PYTHON" train_variant.py -s "$SRC" -m "$model_dir" "${COMMON[@]}" "$@" || {
      echo "FAILED: $name"
      return 0
    }
  fi
  if [[ ! -d "$model_dir/test/ours_${ITERATIONS}/renders" ]]; then
    "$PYTHON" render.py -m "$model_dir" --iteration "$ITERATIONS" --skip_train
  fi
  "$PYTHON" metrics.py -m "$model_dir"
}

run_variant baseline baseline
run_variant baseline_b baseline
run_variant dens baseline --densify_grad_threshold 0.00015

if [[ -n "$FAILURE_TOOLS_DIR" && -d "$FAILURE_TOOLS_DIR" ]]; then
  DEFOCUS_MODE=uniform run_variant defocus_u defocus

  R="test/ours_${ITERATIONS}"
  "$PYTHON" "$FAILURE_TOOLS_DIR/blur_specular_diagnose.py" \
    --gt "$OUT/baseline/$R/gt" \
    --render "$OUT/baseline/$R/renders" \
    --out "$OUT/diagnose"
  "$PYTHON" "$FAILURE_TOOLS_DIR/estimate_blur_sigma.py" \
    --gt "$OUT/baseline/$R/gt" \
    --render "$OUT/baseline/$R/renders" \
    --out "$OUT/blur_sigma"
  "$PYTHON" "$FAILURE_TOOLS_DIR/compare_variants.py" \
    --gt "$OUT/baseline/$R/gt" \
    --variant baseline="$OUT/baseline/$R/renders" \
    --variant baseline_b="$OUT/baseline_b/$R/renders" \
    --variant dens="$OUT/dens/$R/renders" \
    --variant defocus_u="$OUT/defocus_u/$R/renders" \
    --out "$OUT/compare" \
    --split test
else
  echo "Note: FAILURE_TOOLS_DIR not set; skipped defocus variant and failure_tools diagnostics."
fi
