"""Summarise prediction files written by train_pilot.py: per-fold metrics and their mean, plus pooled metrics.
Usage: python scripts/summarize_runs.py <runs_dir>
Groups by (model, test_subset, seed). The mean over folds and the pooled numbers can differ slightly, so both are shown."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import collections, glob
import numpy as np
from sadlite import metrics, results


def main(d):
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "**", "pred_*.npz"), recursive=True)):
        r = results.load_predictions(p)
        m = r["meta"]
        groups[(m["model"], m["test_subset"], m["seed"])].append((m["fold"], r))
    if not groups:
        print("no prediction files found"); return
    for (model, sub, seed), items in sorted(groups.items()):
        items.sort(key=lambda t: t[0])
        rows = []
        for f, r in items:
            s = metrics.summarize(r["y_true"], r["logits"].argmax(1))
            rows.append((f, s["n"], s["accuracy"], s["macro_f1"], s["kappa"]))
        a = np.array([[x[2], x[3], x[4]] for x in rows])
        y = np.concatenate([r["y_true"] for _, r in items]); pr = np.concatenate([r["logits"].argmax(1) for _, r in items])
        pooled = metrics.summarize(y, pr)
        print(f"\n{model} | test subset {sub} | seed {seed} | folds {[x[0] for x in rows]}")
        for f, n, ac, mf, k in rows:
            print(f"  fold {f}: n={n:6d}  acc {100*ac:5.1f}  mf1 {100*mf:5.1f}  kappa {k:.3f}")
        print(f"  mean over folds: acc {100*a[:,0].mean():.1f} (sd {100*a[:,0].std(ddof=1) if len(a)>1 else 0:.1f})  "
              f"mf1 {100*a[:,1].mean():.1f}  kappa {a[:,2].mean():.3f}")
        print(f"  pooled ({pooled['n']} epochs): acc {100*pooled['accuracy']:.1f}  mf1 {100*pooled['macro_f1']:.1f}  kappa {pooled['kappa']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
