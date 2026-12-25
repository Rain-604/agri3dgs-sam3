#!/usr/bin/env python3
"""calibrate_thresholds.py - turn "I can see it fails" into a rule a computer can apply, and measure how well it matches you.

Workflow
  1. Run compare_renders.py (use --blind) and failure_regions.py for each scene, writing both into the SAME
     folder:   reports/<scene>/   (per_frame_metrics.csv, failure_frames.csv, sidebyside/ ...)
  2. Make a blind label sheet:
         python calibrate_thresholds.py --reports reports --make-template labels.csv --n 150
     Open labels.csv, look at each image listed in the 'view' column and fill in
         label  : 1 = fail, 0 = ok            (required)
         type   : optional, e.g. needle / floater / haze / ghosting / missing
         label2 : optional second pass (a few days later, or a second person) to measure agreement
  3. Calibrate:
         python calibrate_thresholds.py --reports reports --labels labels.csv --out calib

For every numeric score column (PSNR, LPIPS, fail_frac_t0.1, fruit_iou, ...) it reports
  * AUC: 0.5 = useless, 1.0 = separates your 'fail' from 'ok' perfectly (direction is chosen automatically)
  * the threshold with the best F1, and the threshold that reaches your recall target with the best precision
  * how those thresholds do on HELD-OUT scenes (tuned on the other scenes), which is the number to report
  * Cohen's kappa between label and label2, if you supplied label2 (how consistent YOU are)
and writes disagreements.csv: the frames where the best rule and your eye disagree - look at these.

Needs numpy; matplotlib optional (ROC plot).
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

POS = {"1", "fail", "f", "y", "yes", "true", "x", "bad"}
NEG = {"0", "ok", "o", "n", "no", "false", "good"}


# ----------------------------------------------------------------------------- loading
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_reports(root):
    root = Path(root)
    has = lambda d: (d / "per_frame_metrics.csv").exists() or (d / "failure_frames.csv").exists()  # noqa: E731
    dirs = [root] if has(root) else sorted(d for d in root.iterdir() if d.is_dir() and has(d))
    if not dirs:
        sys.exit(f"error: no report folders (with per_frame_metrics.csv / failure_frames.csv) under {root}")
    rows = []
    for d in dirs:
        base = {}
        for fn in ("per_frame_metrics.csv", "failure_frames.csv"):
            if (d / fn).exists():
                for r in read_csv(d / fn):
                    cur = base.setdefault(r["name"], {"name": r["name"]})
                    for k, v in r.items():
                        if k != "name" and k not in cur:
                            cur[k] = v
        for r in base.values():
            r["scene"], r["_dir"] = d.name, str(d)
            rows.append(r)
    return rows


def numeric_columns(rows):
    skip = {"name", "scene", "_dir", "idx", "render", "split", "flag"}
    cols = []
    for k in rows[0].keys():
        if k in skip:
            continue
        ok = True
        for r in rows:
            v = r.get(k, "")
            if v == "" or v.lower() == "nan":
                continue
            try:
                float(v)
            except ValueError:
                ok = False
                break
        if ok:
            cols.append(k)
    return cols


def col(rows, k):
    out = []
    for r in rows:
        v = r.get(k, "")
        out.append(float("nan") if v == "" else float(v))
    return np.array(out, float)


def parse_label(s):
    s = (s or "").strip().lower()
    if s in POS:
        return 1
    if s in NEG:
        return 0
    return None


# ----------------------------------------------------------------------------- statistics
def auc_high_is_positive(scores, y):
    """P(score of a fail > score of an ok), ties count half. Rank-based, no sklearn needed."""
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def prf(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else float("nan")
    return p, r, f


def candidates(scores):
    u = np.unique(scores)
    if len(u) > 400:
        u = np.unique(np.quantile(scores, np.linspace(0, 1, 401)))
    return u


def tune(scores, y, direction, recall_target):
    """Return (thr_bestF1, thr_recall) tuned on the given data. direction=+1: high score = fail."""
    best_f, thr_f, best_p, thr_r = -1.0, None, -1.0, None
    for t in candidates(scores):
        pred = (direction * scores >= direction * t).astype(int)
        p, r, f = prf(pred, y)
        if f == f and f > best_f:
            best_f, thr_f = f, t
        if r == r and r >= recall_target and p == p and p >= best_p:
            best_p, thr_r = p, t
    return thr_f, thr_r


def apply(scores, y, direction, thr):
    if thr is None:
        return (float("nan"),) * 3
    return prf((direction * scores >= direction * thr).astype(int), y)


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = float(sum(((a == v).mean()) * ((b == v).mean()) for v in (0, 1)))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# ----------------------------------------------------------------------------- template
def make_template(rows, path, n, seed):
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["scene"], []).append(r)
    per = int(math.ceil(n / len(by)))
    picked = []
    for sc, rs in by.items():
        idx = rng.permutation(len(rs))[:per]
        picked += [rs[i] for i in idx]
    picked = [picked[i] for i in rng.permutation(len(picked))][:n]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "name", "view", "label", "type", "label2"])
        for r in picked:
            view = ""
            if r.get("idx", "") != "":
                view = str(Path(r["_dir"]) / "sidebyside" / f"{int(float(r['idx'])):05d}.jpg")
            w.writerow([r["scene"], r["name"], view, "", "", ""])
    print(f"wrote {path} with {len(picked)} frames from {len(by)} scene(s), in random order.")
    print("Fill in 'label' (1 = fail, 0 = ok) by looking at the image in 'view'. "
          "Tip: make those images with compare_renders.py --blind so the scores don't bias you.")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", required=True, help="folder of per-scene report folders (or a single report folder)")
    ap.add_argument("--labels", default="", help="your filled-in label sheet")
    ap.add_argument("--make-template", default="", help="write a blank, shuffled label sheet here and exit")
    ap.add_argument("--n", type=int, default=150, help="frames in the template")
    ap.add_argument("--out", default="calib")
    ap.add_argument("--recall-target", type=float, default=0.90)
    ap.add_argument("--holdout-frac", type=float, default=0.3, help="share of scenes held out for testing the thresholds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=12, help="rows to print")
    args = ap.parse_args()

    rows = load_reports(args.reports)
    if args.make_template:
        make_template(rows, args.make_template, args.n, args.seed)
        return
    if not args.labels:
        sys.exit("error: give --labels (or use --make-template first)")

    labs = {}
    for r in read_csv(args.labels):
        labs[(r["scene"], r["name"])] = r
    data, y, y2 = [], [], []
    for r in rows:
        l = labs.get((r["scene"], r["name"]))
        if l is None:
            continue
        v = parse_label(l.get("label"))
        if v is None:
            continue
        data.append(r)
        y.append(v)
        v2 = parse_label(l.get("label2"))
        y2.append(-1 if v2 is None else v2)
    y, y2 = np.array(y), np.array(y2)
    if len(y) == 0:
        sys.exit("error: no labelled frames matched the reports (check the scene/name columns)")
    if y.sum() == 0 or y.sum() == len(y):
        sys.exit(f"error: all {len(y)} labels are the same ({'fail' if y.sum() else 'ok'}); need both fail and ok frames")
    scenes = sorted({r["scene"] for r in data})
    print(f"{len(y)} labelled frames from {len(scenes)} scene(s): {int(y.sum())} fail, {int(len(y) - y.sum())} ok")
    both = y2 >= 0
    if both.sum() >= 10:
        print(f"label vs label2: agreement {100 * float((y[both] == y2[both]).mean()):.0f}%, "
              f"Cohen's kappa {cohen_kappa(y[both], y2[both]):.2f}  (>0.8 is very good; below 0.6 your own definition of 'fail' is fuzzy)")

    # ---- train / held-out split, by scene when possible
    rng = np.random.default_rng(args.seed)
    sc_arr = np.array([r["scene"] for r in data])
    if len(scenes) >= 3:
        k = max(1, int(round(args.holdout_frac * len(scenes))))
        hold_scenes = {str(s) for s in rng.permutation(scenes)[:k]}
        test = np.array([s in hold_scenes for s in sc_arr])
        print(f"held-out scenes: {sorted(hold_scenes)}")
    else:
        test = rng.random(len(y)) < args.holdout_frac
        print("note: fewer than 3 scenes, so the held-out part is a random share of frames "
              "(optimistic - neighbouring frames look alike). Use more scenes for the number you report.")
    train = ~test
    can_split = test.sum() > 0 and 0 < y[train].sum() < train.sum() and 0 < y[test].sum() < test.sum()
    if not can_split:
        print("note: train or held-out part lacks one class; reporting all-data numbers only.")

    results = []
    for c in numeric_columns(data):
        s = col(data, c)
        ok = ~np.isnan(s)
        if ok.sum() < 10 or np.unique(s[ok]).size < 3 or len(np.unique(y[ok])) < 2:
            continue
        a = auc_high_is_positive(s[ok], y[ok])
        direction = 1 if a >= 0.5 else -1
        a = a if direction == 1 else 1 - a
        res = dict(score=c, rule="high = fail" if direction == 1 else "low = fail", auc_all=a, n=int(ok.sum()))
        tr, te = ok & train, ok & test
        fit_on = tr if can_split and tr.sum() >= 10 else ok
        tf, tr_thr = tune(s[fit_on], y[fit_on], direction, args.recall_target)
        res["thr_bestF1"], res["thr_recall"] = tf, tr_thr
        eval_on = te if can_split and te.sum() >= 5 else ok
        res["eval_on"] = "held-out" if (can_split and te.sum() >= 5) else "all"
        res["auc_eval"] = auc_high_is_positive(direction * s[eval_on], y[eval_on]) if len(np.unique(y[eval_on])) == 2 else float("nan")
        res["P_bestF1"], res["R_bestF1"], res["F1_bestF1"] = apply(s[eval_on], y[eval_on], direction, tf)
        res["P_recall"], res["R_recall"], _ = apply(s[eval_on], y[eval_on], direction, tr_thr)
        res["_dir"] = direction
        results.append(res)
    if not results:
        sys.exit("error: no usable score columns (need >= 10 labelled frames with varying scores)")
    results.sort(key=lambda r: -(r["auc_eval"] if r["auc_eval"] == r["auc_eval"] else r["auc_all"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = [k for k in results[0] if not k.startswith("_")]
    with open(out / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{r[k]:.4g}" if isinstance(r[k], float) else r[k]) for k in cols})

    f4 = lambda v: "   -  " if v is None or v != v else f"{v:6.3f}"  # noqa: E731
    print(f"\n(thresholds tuned on train scenes; precision/recall measured on {results[0]['eval_on']} data; "
          f"recall target {args.recall_target:g})")
    print(f"{'score':22s} {'rule':12s} {'AUC':>6s} {'thr(F1)':>9s} {'P':>6s} {'R':>6s} {'F1':>6s} | {'thr(R>=t)':>9s} {'P':>6s} {'R':>6s}")
    for r in results[: args.top]:
        print(f"{r['score'][:22]:22s} {r['rule']:12s} {f4(r['auc_eval'])} {f4(r['thr_bestF1']):>9s} {f4(r['P_bestF1'])} "
              f"{f4(r['R_bestF1'])} {f4(r['F1_bestF1'])} | {f4(r['thr_recall']):>9s} {f4(r['P_recall'])} {f4(r['R_recall'])}")

    # ---- disagreements for the best single score
    best = results[0]
    s = col(data, best["score"])
    thr = best["thr_bestF1"]
    if thr is not None:
        pred = (best["_dir"] * s >= best["_dir"] * thr).astype(int)
        dis = [(data[i]["scene"], data[i]["name"], int(y[i]), int(pred[i]), s[i]) for i in range(len(y))
               if pred[i] != y[i] and not np.isnan(s[i])]
        with open(out / "disagreements.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene", "name", "your_label", "rule_says", best["score"]])
            for d in sorted(dis, key=lambda d: d[0] + d[1]):
                w.writerow([d[0], d[1], d[2], d[3], f"{d[4]:.4f}"])
        print(f"\nbest score: {best['score']} ({best['rule']}, threshold {thr:.4g}). "
              f"{len(dis)} of {len(y)} labelled frames disagree with your eye -> {out}/disagreements.csv. "
              "Look at them: either the rule is missing something, or your label was inconsistent.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for r in results[:4]:
            s = col(data, r["score"])
            ok = ~np.isnan(s)
            sc, yy = r["_dir"] * s[ok], y[ok]
            ts = np.unique(np.quantile(sc, np.linspace(0, 1, 201)))
            tpr = [((sc >= t) & (yy == 1)).sum() / max((yy == 1).sum(), 1) for t in ts]
            fpr = [((sc >= t) & (yy == 0)).sum() / max((yy == 0).sum(), 1) for t in ts]
            ax.plot(fpr, tpr, label=f"{r['score']} (AUC {r['auc_all']:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("false alarm rate (ok frames flagged)")
        ax.set_ylabel("recall (fail frames caught)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "calibration_roc.png", dpi=130)
        plt.close(fig)
    except ImportError:
        pass
    print(f"wrote {out}/calibration.csv" + (", calibration_roc.png" if (out / "calibration_roc.png").exists() else ""))


if __name__ == "__main__":
    main()
