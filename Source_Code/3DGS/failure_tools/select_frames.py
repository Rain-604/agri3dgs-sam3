import argparse, csv
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--csv", type=Path, required=True, help="Path to your CSV file")
p.add_argument("--out", type=Path, required=True, help="Output txt file of frame stems to keep")
p.add_argument("--min-psnr", type=float, default=18.0, help="Drop outlier frames below this PSNR (dB)")
p.add_argument("--max-mse", type=float, default=0.008, help="Drop frames with residual MSE above this threshold")
p.add_argument("--count", type=int, default=None, help="Optional target count to subsample evenly after cleaning")
args = p.parse_args()

rows = list(csv.DictReader(open(args.csv)))
clean = [
    r for r in rows
    if float(r["psnr_gt_vs_render"]) >= args.min_psnr and float(r["resid_mse"]) <= args.max_mse
]

if args.count is not None and args.count < len(clean):
    idx = np.linspace(0, len(clean) - 1, args.count, dtype=int)
    clean = [clean[i] for i in idx]

stems = [Path(r["name"]).stem for r in clean]
args.out.write_text("\n".join(stems) + "\n")
print(f"Kept {len(stems)}/{len(rows)} frames (dropped {len(rows) - len(stems)} outliers) -> {args.out}")