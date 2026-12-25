# Agricultural 3D Gaussian Splatting & SAM 3 Segmentation Pipeline

## Project Overview

This repository provides a cleaned, GitHub-ready codebase for agricultural 3D scene reconstruction and open-vocabulary semantic segmentation combining **3D Gaussian Splatting (3DGS)**—version-aligned to [`yhyhdyb/vast-gaussian-splatting`](https://github.com/yhyhdyb/vast-gaussian-splatting)—with **Meta's Segment Anything Model 3 (SAM 3)**.

The workflow targets multi-view agricultural imagery—specifically **strawberry datasets** (`hemispherical_lightfields` and `survey_scans`) —covering Structure-from-Motion (SfM) calibration with COLMAP, batch and single-scene 3DGS training, training-variant comparisons, quantitative and visual render evaluation, tiled 2D render segmentation, and depth-buffered 3D Gaussian point cloud segmentation.

The `Source_Code/` directory is organised into three self-contained modules:

1. **`Source_Code/3DGS/`** — Batch and single-scene orchestration scripts (`3dgs_pipeline.py`, `automate.py`, `automate_EPS.py`) paired with `gaussian-splatting/`, whose core packages (`scene/`, `arguments/`, `gaussian_renderer/`, `utils/`, `lpipsPyTorch/`, `main.py`, `mytrain.py`, `convert.py`, `train.py`, `render.py`, `metrics.py`, `full_eval.py`) are aligned directly to [`yhyhdyb/vast-gaussian-splatting`](https://github.com/yhyhdyb/vast-gaussian-splatting), together with cleaned-up custom variant training, evaluation, and visual comparison tools.
2. **`Source_Code/sam3/`** — The Meta SAM 3 Python package alongside cleaned CLI tools for multi-view depth-buffered 3DGS `.ply` segmentation (`segment_3dgs.py`) and tiled 2D rendered-image segmentation (`segment_render.py`).
3. **`Source_Code/viewer/`** — Interactive WebGL 3DGS Depth & Confidence Viewer (Vite + Three.js + Spark 2.x) with VS-Splat geometry confidence filtering, front-biased WBOIT expected depth/confidence heatmaps, side-by-side comparison, dual-panel live cursor probing, screenshot capture, and physically pruned `.ply` export.

---

## Objectives

- **Automate end-to-end 3DGS reconstruction** from raw stereo/multi-view agricultural captures (Dogtooth hemispherical lightfields, survey scans, and EPS drone footage) through COLMAP SfM, image undistortion, and 3DGS optimisation.
- **Maintain full API compatibility with `yhyhdyb/vast-gaussian-splatting`** so all custom pipelines, variant training scripts, rendering scripts, and VastGaussian tile-cropping/partitioning components share a single consistent 3DGS backend (`GaussianModel`, `Scene`, `gaussian_renderer`, `arguments`, `utils`, and `lpipsPyTorch`).
- **Evaluate and compare 3DGS training variants** quantitatively (Raw PSNR, Non-Glare PSNR, SSIM, and VGG LPIPS) and visually (side-by-side contact sheets with 4x amplified L1 error maps).
- **Segment agricultural targets in 2D and 3D** using SAM 3 text prompts (e.g., `"strawberry"`, `"ripe red strawberry"`, `"unripe green strawberry"`, `"strawberry flower"`, `"leaf"`) via overlapping square-tile 2D inference and depth-buffered multi-view 3D Gaussian voting.
- **Inspect and prune reconstructed 3DGS `.ply` models interactively in the browser** via real-time RGB splatting, expected depth/confidence visualization, VS-Splat confidence thresholding, and pruned `.ply` export.

---

## Key Features

- **Resumable Batch 3DGS Pipeline (`Source_Code/3DGS/3dgs_pipeline.py`)**:
  - Mirrors `hemispherical_lightfields/` and `survey_scans/` into a matching results directory tree.
  - Filters stereo captures matching `_(left|right)(_raw)?.png`, copies `.json` traceability metadata, invokes `convert.py` and `train.py`, skips completed steps automatically, supports `--dry-run`, `--only`, `--sides`, `--steps`, `--force`, and `--adopt-old`, and isolates per-scene failures.
  - Uses portable environment-variable-backed defaults (`AGRI3DGS_DATASET_DIR`, `AGRI3DGS_RESULTS_DIR`, `AGRI3DGS_PYTHON`) and CLI flags with zero hardcoded machine paths.
- **Single-Scene Wrappers (`Source_Code/3DGS/automate.py`, `Source_Code/3DGS/automate_EPS.py`)**:
  - Clean CLI wrappers around `convert.py` and `train.py` with `--scene`, `--model`, `--iterations`, `--convert`, `--resize`, `--eval`, and `--keep-viewer`.
- **`yhyhdyb/vast-gaussian-splatting` 3DGS Backend (`Source_Code/3DGS/gaussian-splatting/`)**:
  - Complete `scene/` (including vectorized NumPy bounding-box cropping in `Scene.save()`), `arguments/`, `gaussian_renderer/`, `utils/`, `lpipsPyTorch/`, VastGaussian tile partitioning (`main.py`) and tiled training (`mytrain.py`), plus `--disable_viewer` support in `train.py` and `train_variant.py`.
- **Variant Training & Frame Whitelisting (`Source_Code/3DGS/gaussian-splatting/train_variant.py`)**:
  - Supports `KEEP_FRAMES` whitelisting of training cameras without modifying the held-out test split, and optional `VARIANT` hooks via `FAILURE_TOOLS_DIR` (gracefully falling back to baseline when `VARIANT` is unset or `baseline`).
- **Quantitative & Visual Evaluation (`render.py`, `metrics.py`, `compare.py`, `compare_renders.py`)**:
  - Computes mean and per-view **PSNR**, **SSIM**, and **VGG LPIPS** (`results.json`, `per_view.json`).
  - Audits initial COLMAP point counts (`points3D.bin`/`.txt`), final Gaussian counts, train/test splits (`dataset_split_manifest.json`), and **Non-Glare PSNR** (excluding saturated pixels with max RGB ≥ 0.92).
  - Builds colour-coded side-by-side strips and contact sheets (`summary_contact_sheet.png`) comparing Ground Truth, optional Baseline, Ours, and a 4x L1 error heatmap.
- **Multi-View Depth-Buffered 3DGS Segmentation (`Source_Code/sam3/segment_3dgs.py`)**:
  - Runs SAM 3 (`bfloat16` CUDA autocast) on strided scene cameras, projects 3D Gaussians into each camera, applies a GPU depth buffer (`scatter_reduce_` with `amin` + relative depth margin) to exclude occluded background Gaussians, votes across views, and exports a filtered binary `.ply` plus a 2D preview overlay.
- **Tiled 2D Render Segmentation (`Source_Code/sam3/segment_render.py`)**:
  - Splits wide/high-resolution renders into overlapping square tiles (`--tile-size 512`, `--overlap 0.25`) so small strawberries remain detectable after SAM 3's square resizing, writing per-prompt binary masks, `overlay.png`, and `cutout.png` (RGBA).
- **Interactive WebGL 3DGS Depth & Confidence Viewer (`Source_Code/viewer/`)**:
  - Renders `.ply`, `.spz`, `.sog`, `.splat`, and `.ksplat` models via `@sparkjsdev/spark` 2.x and Three.js.
  - Parses binary `.ply` models directly in the browser, reads explicit `confidence`/`sigma` properties or estimates VS-Splat confidence via a $48^3$ voxel opacity occupancy grid and floater scale-compactness penalty (NaN-safe).
  - Runs a custom front-biased WBOIT GPU shader pass (`Float32` render target with `HalfFloat` fallback) for expected depth and confidence maps, plus anti-aliased circular sparse dots, 4 synced colormaps (`Turbo`, `Viridis`, `Inferno`, `Grayscale`), 2nd–98th percentile auto depth range, RGB + Depth Picture-in-Picture, side-by-side RGB reference with full-stage orbiting and dual-panel synchronized probe crosshair, PNG screenshots, and physically pruned `.ply` export.

---

## Project Structure

```text
.
├── README.md                                  # Root project documentation and usage guide
├── .gitignore                                 # Excludes caches, environments, datasets, checkpoints, and outputs
└── Source_Code/
    ├── 3DGS/
    │   ├── 3dgs_pipeline.py                   # Batch Dogtooth strawberry 3DGS pipeline (copy -> convert -> train)
    │   ├── automate.py                        # Single-scene 3DGS wrapper (default 30,000 iterations)
    │   ├── automate_EPS.py                    # Single-scene EPS drone footage wrapper (default 7,000 iterations)
    │   ├── run_all_methods.sh                 # Single-command master pipeline running ALL 6 methods into separate folders
    │   ├── failure_tools/                     # 18 failure analysis, filtering, SH-editing, OKLab normalization & pruning tools
    │   └── gaussian-splatting/                # Aligned to yhyhdyb/vast-gaussian-splatting + custom scripts
    │       ├── .gitmodules                    # Upstream submodule URLs (diff-gaussian-rasterization, simple-knn, SIBR)
    │       ├── environment.yml                # Conda environment specification
    │       ├── LICENSE.md                     # Upstream Inria / MPII Gaussian-Splatting License
    │       ├── README.md                      # Upstream VastGaussian / 3DGS README
    │       ├── arguments/
    │       │   └── __init__.py                # ModelParams, PipelineParams, OptimizationParams, get_combined_args
    │       ├── gaussian_renderer/
    │       │   ├── __init__.py                # Differentiable Gaussian rasterizer wrapper (2-tuple API)
    │       │   └── network_gui.py             # TCP socket bridge for live SIBR viewer
    │       ├── lpipsPyTorch/                  # VGG/Alex LPIPS perceptual metric implementation
    │       ├── scene/
    │       │   ├── __init__.py                # Scene loader and vectorized bounding-box-cropped .ply saver
    │       │   ├── cameras.py                 # Camera and MiniCam classes
    │       │   ├── colmap_loader.py           # COLMAP binary/text loaders
    │       │   ├── dataset_readers.py         # COLMAP and Blender dataset readers
    │       │   └── gaussian_model.py          # GaussianModel parameters, densification, .ply I/O, add_ply
    │       ├── utils/
    │       │   ├── camera_utils.py            # Camera loading and camera_to_JSON export
    │       │   ├── general_utils.py           # LR schedule, quaternion/rotation utilities, RNG seeding
    │       │   ├── graphics_utils.py          # View/projection matrices, FOV/focal helpers, BasicPointCloud
    │       │   ├── image_utils.py             # MSE and PSNR computation
    │       │   ├── loss_utils.py              # L1, L2, and SSIM loss functions
    │       │   ├── read_write_model.py        # COLMAP binary/text model reader/writer (used by compare.py)
    │       │   ├── sh_utils.py                # Spherical harmonics evaluation and RGB conversions
    │       │   └── system_utils.py            # Directory creation and max-iteration lookup
    │       ├── convert.py                     # COLMAP SfM, undistortion, and optional multi-scale resizing
    │       ├── run_pycolmap.py                # Standalone CLI wrapper for pycolmap sparse reconstruction
    │       ├── train.py                       # Standard 3DGS training (with --disable_viewer & stderr tqdm)
    │       ├── train_variant.py               # Variant training with KEEP_FRAMES filtering & variant_hooks
    │       ├── main.py                        # VastGaussian COLMAP spatial tile partitioning script
    │       ├── mytrain.py                     # VastGaussian tiled training script
    │       ├── render.py                      # Render train/test views from trained 3DGS checkpoints
    │       ├── metrics.py                     # Compute SSIM, PSNR, and LPIPS into JSON files
    │       ├── full_eval.py                   # Multi-dataset benchmark evaluation runner
    │       ├── compare.py                     # CLI audit of point clouds, splits, Raw & Non-Glare PSNR, SSIM, LPIPS
    │       ├── compare_renders.py             # CLI generator for side-by-side comparison strips & contact sheets
    │       ├── run_all.sh                     # Single-scene baseline vs. mask variant training & comparison
    │       ├── run_all_compare.sh             # Batch multi-scene baseline vs. variant comparison
    │       └── run_drone_variants.sh          # EPS drone variant ablation and optional failure_tools diagnostics
    ├── sam3/
    │   ├── segment_3dgs.py                    # CLI for multi-view SAM 3 depth-buffered 3DGS .ply filtering
    │   ├── segment_render.py                  # CLI for tiled 2D SAM 3 text-prompted render segmentation
    │   ├── pyproject.toml                     # SAM 3 package metadata and dependencies
    │   ├── MANIFEST.in                        # Package data manifest
    │   ├── LICENSE                            # Upstream Meta SAM License
    │   ├── README.md                          # Upstream Meta SAM 3 README
    │   └── sam3/                              # Meta SAM 3 Python package (model, agent, eval, perflib, sam, train, assets)
    └── viewer/
        ├── index.html                         # Semantic HTML5 shell for the WebGL 3DGS viewer
        ├── package.json                       # Vite + Three.js + @sparkjsdev/spark manifest
        ├── package-lock.json                  # Pinned npm dependency lockfile
        ├── vite.config.js                     # Vite 8 configuration
        ├── public/
        │   └── favicon.svg                    # SVG favicon
        └── src/
            ├── main.js                        # Viewer entry point & optional public/scene.ply auto-loader
            ├── plyParser.js                   # NaN-safe binary PLY parser, VS-Splat confidence estimator & pruned PLY exporter
            ├── shaders.js                     # 4 synced colormaps, front-biased WBOIT shader, circular dots & post-pass
            ├── viewerEngine.js                # Three.js + Spark 2.x multi-pass engine, Float32 target, dual-panel probe & PNG capture
            ├── ui.js                          # Toolbar, collapsible inspector, keyboard shortcuts, HUD & file exports
            └── style.css                      # Precision-instrument dark UI stylesheet
```

> **Code Cleanup & Version Alignment Summary:**
> - Re-based `Source_Code/3DGS/gaussian-splatting/` onto [`yhyhdyb/vast-gaussian-splatting`](https://github.com/yhyhdyb/vast-gaussian-splatting) (including `scene/`, `lpipsPyTorch/`, `main.py`, `mytrain.py`, and matching `arguments/`, `gaussian_renderer/`, and `utils/`), resolving the Oct-2024 vs. Feb-2024 API mismatch.
> - Vectorized the per-point Python loop in `scene/__init__.py` (`Scene.save()`) with NumPy masking while keeping exact bounding-box cropping behaviour.
> - Fixed `automate.py` (`SyntaxError` on line 21 and undefined `DEFAULT_SCENE`/`DEFAULT_MODEL`), restored proper `--SiftExtraction.use_gpu` / `--SiftMatching.use_gpu` flags in `convert.py`, added `--disable_viewer` to `train.py`, removed the duplicate `train_sharp.py` and COLMAP-generated `run-colmap-*.sh` files, and replaced hardcoded cluster/personal paths across all custom Python and Bash scripts with clean CLI arguments and environment variables.
> - Renamed typo filenames cleanly (`3dgs_pipline.py` → `3dgs_pipeline.py`, `train_varient.py` → `train_variant.py`, `segmentaion.py` → `segment_3dgs.py`) and updated all internal shell scripts to match.
> - Refactored the monolithic 978-line 3DGS viewer into modular ES modules (`Source_Code/viewer/src/`), upgraded WBOIT accumulation to Float32 with front-biased depth weighting, added full-stage OrbitControls & dual-panel cursor probing with a synchronized reticle, added 4 colormaps, PNG capture, and physically pruned `.ply` export, and removed unused Vite boilerplate.

---

## Technologies and Libraries Used

- **Languages & Runtime**: Python 3, Bash, JavaScript (ES Modules), GLSL, HTML5/CSS3, Node.js
- **Deep Learning & Computer Vision**: PyTorch, TorchVision, CUDA (`diff-gaussian-rasterization`, `simple-knn` for 3DGS; `bfloat16` autocast for SAM 3), Pillow (`PIL`), NumPy, `timm`
- **3D Reconstruction & Point Clouds**: 3D Gaussian Splatting ([`yhyhdyb/vast-gaussian-splatting`](https://github.com/yhyhdyb/vast-gaussian-splatting)), COLMAP CLI, `pycolmap` (optional), `plyfile`
- **Segmentation Foundation Model**: Meta SAM 3 (`sam3`, `huggingface_hub`, `ftfy`, `regex`, `iopath`, bundled BPE vocabulary `sam3/assets/bpe_simple_vocab_16e6.txt.gz`)
- **Interactive WebGL Viewer**: Vite 8 (`vite`), Three.js (`three`), Spark 2.x (`@sparkjsdev/spark`), custom WebGL2 GLSL shaders
- **Evaluation & Logging**: `lpipsPyTorch` (bundled in `Source_Code/3DGS/gaussian-splatting/lpipsPyTorch/`), TensorBoard (`torch.utils.tensorboard`), `tqdm`
- **External CLI Tools**: `colmap`, ImageMagick (`magick`, optional for `--resize`)

---

## Installation Instructions

Because `yhyhdyb/vast-gaussian-splatting` (3DGS) and Meta SAM 3 target different PyTorch/CUDA stacks, set up **two separate Conda environments** (`gsplat` and `sam3`), plus Node.js for the WebGL viewer.

### 1. Clone the Repository

```bash
git clone https://github.com/Rain-604/agri3dgs-sam3.git
cd agri3dgs-sam3
```

### 2. Set Up the 3DGS Environment (`gsplat`)

`Source_Code/3DGS/gaussian-splatting/` already includes all Python packages (`scene/`, `arguments/`, `gaussian_renderer/`, `utils/`, `lpipsPyTorch/`). You only need to clone and compile the two CUDA submodules pinned by [`yhyhdyb/vast-gaussian-splatting`](https://github.com/yhyhdyb/vast-gaussian-splatting):

1. **Fetch the exact pinned CUDA submodules** matching `yhyhdyb/vast-gaussian-splatting`:

   ```bash
   cd Source_Code/3DGS/gaussian-splatting
   mkdir -p submodules

   git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git submodules/diff-gaussian-rasterization
   git -C submodules/diff-gaussian-rasterization checkout 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d

   git clone https://gitlab.inria.fr/bkerbl/simple-knn.git submodules/simple-knn
   git -C submodules/simple-knn checkout 44f764299fa305faf6ec5ebd99939e0508331503
   ```

   > **Important:** Checking out commit `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d` of `diff-gaussian-rasterization` ensures the rasterizer matches `yhyhdyb/vast-gaussian-splatting`'s 2-tuple return signature `(rendered_image, radii)` and `GaussianRasterizationSettings` parameters.

2. **Create and activate the Conda environment**:

   ```bash
   conda env create -f environment.yml -n gsplat
   conda activate gsplat
   pip install pillow tensorboard
   ```

   If using a newer Python/CUDA toolkit than `environment.yml`, create a Conda environment with matching PyTorch + CUDA, then install packages and compile the submodules:

   ```bash
   pip install plyfile==0.8.1 tqdm pillow tensorboard
   pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
   ```

3. **Install COLMAP** (and optionally ImageMagick for `--resize` or `pycolmap` for `run_pycolmap.py`):

   ```bash
   conda install -c conda-forge colmap
   ```

### 3. Set Up the SAM 3 Environment (`sam3`)

From the repository root:

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3

# Install PyTorch with CUDA support (adjust cuXXX for your CUDA version)
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# Install the local SAM 3 package in editable mode
cd Source_Code/sam3
pip install -e .
```

Request access to [`facebook/sam3`](https://huggingface.co/facebook/sam3) on Hugging Face, then either download `sam3.pt` locally (pass via `--checkpoint /path/to/sam3.pt` or `export SAM3_CKPT=/path/to/sam3.pt`) or authenticate with `hf auth login` and pass `--load-from-hf`.

### 4. Set Up the WebGL 3DGS Viewer (`Source_Code/viewer/`)

Requires Node.js 20+ and a WebGL2-capable browser:

```bash
cd Source_Code/viewer
npm ci
```

---

## Dependencies

### 1. 3DGS Environment (`Source_Code/3DGS/`)

- **System requirements**: NVIDIA CUDA-capable GPU (Compute Capability 7.0+), compatible C++ compiler and CUDA Toolkit, `colmap` on `PATH` (or passed via `--colmap-executable`), and optionally ImageMagick (`magick`) for `--resize`.
- **Python packages** (from `Source_Code/3DGS/gaussian-splatting/environment.yml` and script imports):
  - `pytorch`, `torchvision`, `torchaudio`, `plyfile`, `tqdm`, `numpy`, `Pillow`, `tensorboard` (optional logging), `pycolmap` (only for `run_pycolmap.py`)
  - **Compiled CUDA extensions** (exact commits pinned by `yhyhdyb/vast-gaussian-splatting`):
    - `diff-gaussian-rasterization` (`59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d`)
    - `simple-knn` (`44f764299fa305faf6ec5ebd99939e0508331503`)
- **Optional external modules**:
  - `failure_tools/` (`variant_hooks.py`, `blur_specular_diagnose.py`, `estimate_blur_sigma.py`, `compare_variants.py`) — only needed if running non-baseline `VARIANT` modes in `train_variant.py` or diagnostics in `run_drone_variants.sh` (configure via `export FAILURE_TOOLS_DIR=/path/to/failure_tools`).

### 2. SAM 3 Environment (`Source_Code/sam3/`)

- **Prerequisites** (from `Source_Code/sam3/README.md` and `pyproject.toml`):
  - Python 3.12+ (minimum metadata `>=3.8`), PyTorch 2.7+, CUDA-capable GPU with CUDA 12.6+ and `bfloat16` support.
- **Core Python dependencies** (`Source_Code/sam3/pyproject.toml`):
  - `timm>=1.0.17`, `numpy>=1.26,<2`, `tqdm`, `ftfy==6.1.1`, `regex`, `iopath>=0.1.10`, `typing_extensions`, `huggingface_hub`, `Pillow`, `setuptools` (`pkg_resources` loads `sam3/assets/bpe_simple_vocab_16e6.txt.gz`).
- **Pretrained weights**: Local `sam3.pt` checkpoint or authenticated Hugging Face access to `facebook/sam3`.

### 3. WebGL 3DGS Viewer (`Source_Code/viewer/`)

- **Runtime**: Node.js 20+ (tested on Node 22) and a modern WebGL2 browser (Chrome, Edge, Firefox, or Safari).
- **npm packages** (`Source_Code/viewer/package.json`):
  - Runtime: `three` (`^0.187.0`), `@sparkjsdev/spark` (`^2.4.0`)
  - Build/Dev: `vite` (`^8.4.0`), `@vitejs/devtools`, `@vitejs/devtools-vite`, `@vitejs/devtools-rolldown`

---

## How to Run the Project

### 1. Batch Dogtooth Strawberry Pipeline (`3dgs_pipeline.py`)

Run from the repository root. Uses only the Python standard library and passes `--python` to invoke `convert.py` and `train.py` inside `Source_Code/3DGS/gaussian-splatting/`:

```bash
# Dry-run preview (no files copied or commands executed)
python3 Source_Code/3DGS/3dgs_pipeline.py \
  --dataset /path/to/dogtooth_3dgs_datasets \
  --results-dir /path/to/dogtooth_3dgs_results \
  --python /path/to/envs/gsplat/bin/python \
  --kind lightfields \
  --dry-run

# Process a single scene end-to-end (copy -> COLMAP -> 30,000-iter 3DGS training)
python3 Source_Code/3DGS/3dgs_pipeline.py \
  --dataset /path/to/dogtooth_3dgs_datasets \
  --results-dir /path/to/dogtooth_3dgs_results \
  --python /path/to/envs/gsplat/bin/python \
  --only Sector_Nearside_20251208T074031Z_3 \
  --iterations 30000 \
  --eval
```

Useful optional flags: `--sides {left,right,both}`, `--steps copy convert train`, `--min-images 10`, `--colmap-executable /path/to/colmap`, `--colmap-no-gpu`, `--resize`, `--force`, `--adopt-old`, `--keep-viewer`.

### 2. Single-Scene Wrappers (`automate.py` / `automate_EPS.py`)

```bash
conda activate gsplat

# Dogtooth or generic single scene (default 30,000 iterations)
python Source_Code/3DGS/automate.py \
  --scene /path/to/scene \
  --model /path/to/output/scene \
  --iterations 30000 \
  --convert \
  --eval

# EPS drone footage scene (default 7,000 iterations)
python Source_Code/3DGS/automate_EPS.py \
  --scene /path/to/EPS_drone_footage/scene_0568 \
  --model /path/to/output/scene_0568 \
  --iterations 7000 \
  --convert
```

Omit `--convert` if the scene directory already contains COLMAP `images/` and `sparse/0/`.

### 3. Direct 3DGS Conversion, Training, Rendering & Metrics

```bash
conda activate gsplat
cd Source_Code/3DGS/gaussian-splatting

# 1. Run COLMAP SfM + undistortion on <scene>/input/
python convert.py -s /path/to/scene

# 2. Train 3DGS model (held-out every 8th frame as test set, headless mode)
python train.py -s /path/to/scene -m /path/to/output/model --eval --iterations 30000 --disable_viewer

# 3. Render held-out test views
python render.py -m /path/to/output/model --iteration 30000 --skip_train

# 4. Compute SSIM, PSNR, and VGG LPIPS
python metrics.py -m /path/to/output/model
```

### 4. Variant Training, Quantitative Audit & Visual Comparisons

```bash
conda activate gsplat
cd Source_Code/3DGS/gaussian-splatting

# Train baseline (or with KEEP_FRAMES whitelist; set FAILURE_TOOLS_DIR for custom VARIANT hooks)
VARIANT=baseline KEEP_FRAMES=/path/to/keep_clean.txt \
  python train_variant.py -s /path/to/scene -m /path/to/variants/scene/clean_run \
  --eval --iterations 30000 --disable_viewer

# Audit point counts, train/test split, Raw PSNR, Non-Glare PSNR, SSIM, and LPIPS
python compare.py \
  --source-dir /path/to/scene \
  --baseline /path/to/variants/scene/baseline_eval \
  --ours /path/to/variants/scene/clean_run \
  --iteration 30000 \
  --keep-frames /path/to/keep_clean.txt \
  --save-manifest

# Generate side-by-side GT / Baseline / Ours / 4x Error contact sheets
python compare_renders.py \
  --ours /path/to/variants/scene/clean_run \
  --baseline /path/to/variants/scene/baseline_eval \
  --iteration 30000 \
  --out-dir /path/to/variants/scene/comparisons \
  --num-samples 6
```

You can run **all 6 methods in one command** with each method isolated into its own output folder (`00_baseline/`, `01_remove_failure_views/`, `02_specular_mask_sharp/`, `03_edit_sh_specular_filter/`, `04_adaptive_brightness_oklab/`, `05_prune_gaussians/`, `06_summary/`) plus a master `all_methods_summary.csv`:

```bash
# Run all methods on one scene OR on every scene inside a dataset directory
PYTHON=$(which python) ./Source_Code/3DGS/run_all_methods.sh /path/to/scene_or_dataset ./all_methods_results

# Dry-run preview (prints planned commands without running)
DRY_RUN=1 ./Source_Code/3DGS/run_all_methods.sh /path/to/scene ./all_methods_results

# Run only a chosen subset of methods
METHODS="baseline remove_views edit_sh adaptive_brightness" \
  PYTHON=$(which python) ./Source_Code/3DGS/run_all_methods.sh /path/to/scene ./all_methods_results
```

You can also run the individual shell workflows from `Source_Code/3DGS/gaussian-splatting/`:

```bash
# Single scene baseline vs. mask variant
PYTHON=$(which python) ./run_all.sh /path/to/scene /path/to/output_root

# All scenes under a hemispherical_lightfields folder
PYTHON=$(which python) ./run_all_compare.sh /path/to/hemispherical_lightfields /path/to/variants_root

# EPS drone footage ablations & diagnostics
PYTHON=$(which python) FAILURE_TOOLS_DIR=../failure_tools ./run_drone_variants.sh /path/to/EPS_drone_footage/scene_0568
```

### 5. Segment a Single 2D Rendered Image with SAM 3 (`segment_render.py`)

```bash
conda activate sam3

# Using a local sam3.pt checkpoint
python Source_Code/sam3/segment_render.py /path/to/render.png \
  --checkpoint /path/to/sam3.pt \
  --tile-size 512 \
  --overlap 0.25 \
  --out-dir ./render_seg_out

# Or download weights via Hugging Face with custom prompts
python Source_Code/sam3/segment_render.py /path/to/render.png \
  --load-from-hf \
  --prompts "ripe red strawberry" "unripe green strawberry" "strawberry flower" "leaf" \
  --out-dir ./render_seg_out
```

### 6. Segment a Trained 3DGS Point Cloud with Multi-View SAM 3 (`segment_3dgs.py`)

```bash
conda activate sam3

python Source_Code/sam3/segment_3dgs.py \
  --model-dir /path/to/scene/model \
  --images-dir /path/to/scene/images \
  --checkpoint /path/to/sam3.pt \
  --prompt "strawberry" \
  --iteration 30000 \
  --view-stride 2 \
  --vote-threshold 0.60 \
  --rel-depth-margin 0.015
```

`--images-dir` may be omitted if the `source_path` stored inside `<model-dir>/cfg_args` is accessible on the current machine.

### 7. Launch the Interactive WebGL 3DGS Viewer (`Source_Code/viewer/`)

```bash
cd Source_Code/viewer
npm run dev
```

Open the local URL printed by Vite in a WebGL2 browser, then drag-and-drop any trained `.ply` (e.g., `point_cloud.ply` or `point_cloud_strawberry.ply`) or click **Open File**. Optionally place a default file at `Source_Code/viewer/public/scene.ply` to auto-load it on startup.

- **Keyboard shortcuts**: `1` RGB, `2` Depth Map, `3` Confidence Map, `4` RGB + Depth PiP, `F` Flip 180°, `R` Reset camera, `S` Toggle side-by-side split view, `D` Toggle sparse dots vs. continuous heatmap, `I` Toggle Inspector, `H` Hide/Show HUD, `P` Save PNG screenshot.
- **Exporting a pruned `.ply`**: Adjust the **Min σ threshold** slider to hide low-confidence floaters, then click **Export .ply** to download a compact binary `.ply` containing only Gaussians with $\sigma > \text{threshold}$.

---

## Explanation of Important Source Code Files

| File | Purpose & Key Details |
| --- | --- |
| `Source_Code/3DGS/3dgs_pipeline.py` | Main batch orchestrator for Dogtooth strawberry datasets (`hemispherical_lightfields` and `survey_scans`). Selects stereo PNGs, copies `.json` metadata, invokes `convert.py` and `train.py`, cleans stale COLMAP outputs if new images are added, and skips finished steps. |
| `Source_Code/3DGS/automate.py` | Single-scene conversion and training CLI wrapper (`30,000` default iterations). Cleaned and fixed from the original draft (`SyntaxError` and missing defaults resolved). |
| `Source_Code/3DGS/automate_EPS.py` | Single-scene wrapper tailored for EPS drone footage (`scene_0568`, `7,000` default iterations). |
| `Source_Code/3DGS/gaussian-splatting/convert.py` | Runs COLMAP `feature_extractor` (single camera, default `OPENCV`, `--SiftExtraction.use_gpu`), `exhaustive_matcher` (`--SiftMatching.use_gpu`), `mapper`, and `image_undistorter`, moves sparse output into `sparse/0/`, and optionally builds 50%/25%/12.5% resized image sets via ImageMagick. |
| `Source_Code/3DGS/gaussian-splatting/run_pycolmap.py` | Standalone CLI script running SIFT feature extraction, exhaustive matching, and incremental sparse mapping via `pycolmap`. |
| `Source_Code/3DGS/gaussian-splatting/train.py` | Core 3DGS optimisation loop aligned to `yhyhdyb/vast-gaussian-splatting` (L1 + SSIM loss, adaptive densification/pruning, opacity resets, TensorBoard logging, optional `--disable_viewer`). |
| `Source_Code/3DGS/gaussian-splatting/train_variant.py` | Extended training loop aligned to `yhyhdyb/vast-gaussian-splatting` with `KEEP_FRAMES` training-camera filtering and optional `VARIANT` hooks via `FAILURE_TOOLS_DIR` (with a built-in baseline fallback). |
| `Source_Code/3DGS/gaussian-splatting/main.py` & `mytrain.py` | Upstream VastGaussian scripts from `yhyhdyb/vast-gaussian-splatting` for spatial tile partitioning of COLMAP reconstructions and tiled training/merging. |
| `Source_Code/3DGS/gaussian-splatting/scene/__init__.py` & `gaussian_model.py` | Scene dataset loader, `GaussianModel` representation/optimiser, `.ply` I/O (`add_ply` merging support), and vectorized bounding-box cropping in `Scene.save()`. |
| `Source_Code/3DGS/gaussian-splatting/gaussian_renderer/__init__.py` & `network_gui.py` | Differentiable Gaussian rasterizer wrapper (2-tuple `render()` API) and live SIBR TCP viewer server. |
| `Source_Code/3DGS/gaussian-splatting/arguments/__init__.py` | CLI parameter groups (`ModelParams`, `PipelineParams`, `OptimizationParams`) and `get_combined_args()`. |
| `Source_Code/3DGS/gaussian-splatting/render.py` & `metrics.py` | Renders held-out train/test camera sets and computes mean and per-view SSIM, PSNR, and VGG LPIPS (`results.json`, `per_view.json`). |
| `Source_Code/3DGS/gaussian-splatting/compare.py` | CLI audit tool counting COLMAP `points3D` and final `.ply` splats, auditing train/test splits (`dataset_split_manifest.json`), and comparing Raw PSNR, Non-Glare PSNR, SSIM, and LPIPS. |
| `Source_Code/3DGS/gaussian-splatting/compare_renders.py` | Ranks test frames by PSNR, samples evenly across the range, and produces colour-coded comparison strips and `summary_contact_sheet.png` with 4x amplified error heatmaps. |
| `Source_Code/3DGS/gaussian-splatting/run_all.sh`, `run_all_compare.sh`, `run_drone_variants.sh` | Portable Bash pipelines automating baseline/variant training, rendering, metric computation, and comparison sheet generation. |
| `Source_Code/sam3/segment_3dgs.py` | CLI lifting multi-view 2D SAM 3 text-prompt masks into 3D via camera projection, GPU depth-buffered surface visibility checking (`scatter_reduce_` `amin`), and consensus voting to export a filtered binary `.ply`. |
| `Source_Code/sam3/segment_render.py` | CLI performing overlapping square-tile SAM 3 inference across multiple agricultural prompts on a rendered image to produce binary masks, `overlay.png`, and RGBA `cutout.png`. |
| `Source_Code/viewer/src/plyParser.js` | Binary little-endian `.ply` parser (NaN-safe, all standard PLY numeric types), VS-Splat $48^3$ voxel occupancy + floater-penalty confidence estimator, fast preview buffer builder (`buildFilteredPlyBytes`), and physically compacted `.ply` exporter (`buildPrunedPlyBytes`). |
| `Source_Code/viewer/src/shaders.js` | Shared GLSL + JS colormaps (`Turbo`, `Viridis`, `Inferno`, `Grayscale`), front-biased WBOIT expected depth & confidence accumulation shader, anti-aliased circular dot shader, and fullscreen colormap post-pass. |
| `Source_Code/viewer/src/viewerEngine.js` | Three.js + Spark 2.x multi-pass rendering engine with WebGL2 `Float32` render-target accumulation (`HalfFloat` fallback), full-stage `OrbitControls`, dual-panel throttled cursor probe, auto depth-range percentile estimator, and PNG screenshot composer. |
| `Source_Code/viewer/src/ui.js` & `src/style.css` | Precision-instrument UI controller and styles managing the toolbar, collapsible inspector, live HUD colorbar/probe/FPS telemetry, keyboard shortcuts, drag-and-drop overlay, and `.ply`/`.png` downloads. |

---

## Expected Inputs and Outputs

### 1. Batch 3DGS Pipeline (`3dgs_pipeline.py`)

- **Expected Inputs**:
  ```text
  <dataset>/
  ├── hemispherical_lightfields/<scene_name>/
  │   ├── local_images/*_(left|right)[_raw].png
  │   └── *.json (optional metadata)
  └── survey_scans/<scene_name>/
      ├── survey_images/*_(left|right)[_raw].png
      └── *.json (optional metadata)
  ```
- **Expected Outputs**:
  ```text
  <results-dir>/<hemispherical_lightfields|survey_scans>/<scene_name>/
  ├── input/                                            # Selected stereo PNGs
  ├── distorted/                                        # COLMAP database & distorted sparse model
  ├── images/                                           # Undistorted pinhole images
  ├── sparse/0/                                         # COLMAP cameras, images, points3D
  ├── *.json                                            # Copied metadata
  └── model/
      ├── cfg_args
      ├── cameras.json
      ├── input.ply
      └── point_cloud/iteration_<N>/point_cloud.ply
  ```

### 2. Rendering, Metrics & Comparisons (`render.py`, `metrics.py`, `compare.py`, `compare_renders.py`)

- **Expected Inputs**: Trained 3DGS model directory (`cfg_args`, `point_cloud/iteration_<N>/point_cloud.ply`) and the corresponding COLMAP scene directory (`images/`, `sparse/0/`).
- **Expected Outputs**:
  - `render.py`: `<model>/{train,test}/ours_<N>/renders/*.png` and `gt/*.png`.
  - `metrics.py`: `<model>/results.json` and `<model>/per_view.json`.
  - `compare.py`: Console audit & metric comparison table, plus optional `<ours>/dataset_split_manifest.json`.
  - `compare_renders.py`: `<out-dir>/compare_<frame>.png` and `<out-dir>/summary_contact_sheet.png`.

### 3. 2D Render Segmentation (`segment_render.py`)

- **Expected Inputs**: Single RGB render image (e.g., `render.png`) and SAM 3 weights (`--checkpoint` or `--load-from-hf`).
- **Expected Outputs** (in `--out-dir`):
  - `mask_<prompt>.png` — binary mask per prompt (default: `ripe_red_strawberry`, `unripe_green_strawberry`, `strawberry_flower`, `leaf`).
  - `overlay.png` — colour-coded semi-transparent mask overlay.
  - `cutout.png` — RGBA cutout with non-segmented pixels transparent.

### 4. 3DGS Point Cloud Segmentation (`segment_3dgs.py`)

- **Expected Inputs**: Trained 3DGS model directory (`cameras.json`, `cfg_args`, `point_cloud/iteration_<N>/point_cloud.ply`), scene `images/` directory, and SAM 3 weights.
- **Expected Outputs**:
  - `<model-dir>/sam3_preview_<prompt>.png` (or `--preview`) — 2D mask overlay sanity check on the first matched camera view.
  - `<model-dir>/point_cloud/iteration_<N>/point_cloud_<prompt>.ply` (or `--output`) — filtered binary 3DGS `.ply`.

### 5. Interactive WebGL 3DGS Viewer (`Source_Code/viewer/`)

- **Expected Inputs**: Any binary little-endian 3DGS `.ply` (full RGB + depth + confidence + pruning support) or `.spz`, `.sog`, `.splat`, `.ksplat` (RGB rendering via Spark 2.x).
- **Expected Outputs**:
  - Interactive viewport (RGB, Depth Map, Confidence Map, RGB + Depth PiP, Side-by-Side comparison) and live cursor metric probe (`Depth (m)` & `Confidence (σ)`).
  - `<scene>_conf_<threshold>.ply` — physically pruned binary `.ply` downloaded via **Export .ply**.
  - `<scene>_<mode>.png` — composite viewport screenshot downloaded via **PNG** (or key `P`).

---

## Known Limitations

1. **Compiled CUDA Submodules Must Be Built Locally**: `submodules/diff-gaussian-rasterization` (commit `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d`) and `submodules/simple-knn` (commit `44f764299fa305faf6ec5ebd99939e0508331503`) are not vendored as source binaries and must be cloned and compiled against your local CUDA/PyTorch toolkit (see [Installation Instructions](#installation-instructions)). Using a newer Oct-2024 `diff-gaussian-rasterization` build will conflict with `yhyhdyb/vast-gaussian-splatting`'s 2-tuple rasterizer return signature.
2. **Depth-Mode Defocus Requires Depth-Output Rasterizer**: In `Source_Code/3DGS/failure_tools/variant_hooks.py`, `VARIANT=mask` and `DEFOCUS_MODE=uniform VARIANT=defocus` run natively on `yhyhdyb/vast-gaussian-splatting`, whereas `DEFOCUS_MODE=depth` requires a rasterizer returning `render_pkg["depth"]`.
3. **Upstream VastGaussian `main.py` Hardcoded Paths**: `Source_Code/3DGS/gaussian-splatting/main.py` (copied directly from `yhyhdyb/vast-gaussian-splatting`) contains hardcoded example paths from the original VastGaussian fork author; edit those paths if using `main.py` for spatial tile partitioning.
4. **Bounding-Box Cropping in `Scene.save()`**: Following `yhyhdyb/vast-gaussian-splatting`, `Scene.save()` crops saved Gaussians to the axis-aligned bounding box of `input.ply` (designed for VastGaussian tile merging). If you need uncropped Gaussians outside the sparse COLMAP point-cloud bounds, call `self.gaussians.save_ply(...)` directly in `scene/__init__.py`.
5. **Multi-Camera Survey Scans vs. Single-Camera COLMAP**: As noted in `3dgs_pipeline.py`, `survey_scans/` datasets come from a multi-camera array with varying per-camera intrinsics, whereas `convert.py` runs COLMAP with `--ImageReader.single_camera 1` and `exhaustive_matcher`, which can cause slow matching and degraded reconstructions on large survey scans.
6. **NVIDIA CUDA GPU Requirement**: 3DGS training/rendering and both SAM 3 segmentation scripts require an NVIDIA CUDA GPU (`segment_3dgs.py` and `segment_render.py` use `torch.autocast("cuda", dtype=torch.bfloat16)`).
