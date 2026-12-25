#!/usr/bin/env python3
"""before_after.py - SEE what a post-hoc change (specular_filter, dim_gaussians, pruning) did to the renders.

Takes the renders of the original model and of the modified model (same frames), finds the frames that changed most
(= where the edited fruit is visible) and writes  original | modified | amplified difference  for each.
Also prints how many pixels are blown out / washed to white before and after, and how the colour of the blown-out pixels moved.

  python before_after.py --a RENDERS_ORIG --b RENDERS_NEW --out OUT [--n 6] [--gt GT_DIR]
"""
import argparse, csv
from pathlib import Path
import numpy as np
import cv2
from blur_specular_diagnose import list_images, load_rgb

LUM = np.array([0.2126, 0.7152, 0.0722])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="renders of the original model")
    ap.add_argument("--b", required=True, help="renders of the modified model")
    ap.add_argument("--gt", default=None, help="optional ground-truth dir, shown as a 4th panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-width", type=int, default=800)
    ap.add_argument("--hl-v", type=float, default=0.92, help="max(R,G,B) at or above this counts as blown out")
    ap.add_argument("--white", type=float, default=0.8, help="min(R,G,B) at or above this counts as washed to white")
    ap.add_argument("--amp", type=float, default=6.0, help="amplification of the difference heatmap")
    a = ap.parse_args()
    A = {p.stem: p for p in list_images(a.a)}
    B = {p.stem: p for p in list_images(a.b)}
    G = {p.stem: p for p in list_images(a.gt)} if a.gt else {}
    stems = [s for s in A if s in B]
    if not stems:
        raise SystemExit("no common frame names")
    rows, imgs = [], {}
    for s in stems:
        x, y = load_rgb(A[s], a.max_width), load_rgb(B[s], a.max_width)
        if y.shape != x.shape:
            y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
        d = np.abs(x - y).mean(2)
        bl_a, bl_b = x.max(2) >= a.hl_v, y.max(2) >= a.hl_v
        wh_a, wh_b = x.min(2) >= a.white, y.min(2) >= a.white
        ya, yb = x @ LUM, y @ LUM
        r = dict(frame=s, mean_change=float(d.mean()), changed_px=float((d > 8 / 255).mean()),
                 blown_before=float(bl_a.mean()), blown_after=float(bl_b.mean()),
                 white_before=float(wh_a.mean()), white_after=float(wh_b.mean()),
                 p99_over_p50_before=float(np.percentile(ya, 99) / (np.percentile(ya, 50) + 1e-6)),
                 p99_over_p50_after=float(np.percentile(yb, 99) / (np.percentile(yb, 50) + 1e-6)))
        if bl_a.sum() > 20:   # colour of the pixels that were blown out in the original
            r["blown_rgb_before"] = "(%.2f, %.2f, %.2f)" % tuple(x[bl_a].mean(0))
            r["blown_rgb_after"] = "(%.2f, %.2f, %.2f)" % tuple(y[bl_a].mean(0))
        rows.append(r)
        imgs[s] = (x, y, d)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "mean_change", "changed_px", "blown_before", "blown_after", "white_before", "white_after",
            "p99_over_p50_before", "p99_over_p50_after", "blown_rgb_before", "blown_rgb_after"]
    with open(out / "before_after.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    rows.sort(key=lambda r: -r["changed_px"])
    top = rows[: a.n]
    for r in top:
        x, y, d = imgs[r["frame"]]
        t = [(np.clip(v, 0, 1) * 255).astype(np.uint8).copy() for v in (x, y)]
        heat = cv2.cvtColor(cv2.applyColorMap(np.clip(d * a.amp * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        t.append(heat)
        labels = ["original", "modified", f"difference x{a.amp:g}"]
        if r["frame"] in G:
            g = load_rgb(G[r["frame"]], a.max_width)
            if g.shape != x.shape:
                g = cv2.resize(g, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
            t.insert(0, (np.clip(g, 0, 1) * 255).astype(np.uint8))
            labels.insert(0, "ground truth")
        for im, lb in zip(t, labels):
            cv2.putText(im, lb, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, lb, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{r['frame']}.jpg"), cv2.cvtColor(np.concatenate(t, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    m = lambda k: np.mean([r[k] for r in rows])
    print(f"{len(rows)} frames. Over ALL frames:  blown-out pixels {m('blown_before')*100:.2f}% -> {m('blown_after')*100:.2f}%   "
          f"white-washed {m('white_before')*100:.2f}% -> {m('white_after')*100:.2f}%   p99/p50 luminance {m('p99_over_p50_before'):.2f} -> {m('p99_over_p50_after'):.2f}")
    print(f"\nframes that changed most (the edited object is visible there):")
    print(f"{'frame':<12}{'changed px':>11}{'blown %':>16}{'white %':>16}{'p99/p50':>14}   colour of the originally blown-out pixels")
    for r in top:
        print(f"{r['frame']:<12}{r['changed_px']*100:>10.1f}%{r['blown_before']*100:>8.2f}->{r['blown_after']*100:<6.2f}"
              f"{r['white_before']*100:>8.2f}->{r['white_after']*100:<6.2f}{r['p99_over_p50_before']:>7.2f}->{r['p99_over_p50_after']:<5.2f}"
              f"   {r.get('blown_rgb_before', '-')} -> {r.get('blown_rgb_after', '-')}")
    print(f"\nwrote {len(top)} images and before_after.csv to {out}")


if __name__ == "__main__":
    main()
