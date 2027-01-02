"""Paired per-subject comparison of two model/subset groups inside one runs directory.
usage: python scripts/paired_within.py <runs_dir> --new unified_p0.3:E --ref dedicated_E:E [--seed 0] [--delta 0.01]
Group = <model name>:<test subset>. Difference d = new - ref, per subject accuracy (fractions, so 0.01 = 1 point).
Prints mean difference, one-sided 95% bootstrap lower bound, the non-inferiority decision for margin delta, and Wilcoxon p.
This is the document's per-subject test (Sec. 5.3, 5.7); subjects, not epochs, are the unit of independence."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, collections, glob
import numpy as np
from sadlite import results, stats


def index(d):
    g = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "**", "pred_*.npz"), recursive=True)):
        m = results.load_predictions(p)["meta"]
        g[(m["model"] + ":" + m["test_subset"], int(m["seed"]))].append(p)
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs")
    ap.add_argument("--new", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--seed", default="0", help="a seed number, or 'all' to average each subject's accuracy over all seeds present in both groups"); ap.add_argument("--delta", type=float, default=0.01)
    a = ap.parse_args()
    g = index(a.runs)
    def per_subject(name, seeds):
        accs = []
        for sd in seeds:
            if (name, sd) not in g:
                sys.exit(f"group {(name, sd)} not found; available: {sorted(g)}")
            accs.append(results.collect_subject_accuracy(g[(name, sd)]))
        subs = sorted(set.intersection(*[set(x) for x in accs]))
        return {u: float(np.mean([x[u] for x in accs])) for u in subs}
    if a.seed == "all":
        seeds = sorted({sd for (n, sd) in g if n == a.new} & {sd for (n, sd) in g if n == a.ref})
    else:
        seeds = [int(a.seed)]
    if not seeds:
        sys.exit(f"no common seed; available: {sorted(g)}")
    A = per_subject(a.new, seeds); B = per_subject(a.ref, seeds)
    subs = sorted(set(A) & set(B)); d = np.array([A[s] - B[s] for s in subs])
    ni = stats.noninferiority(d, a.delta); w = stats.wilcoxon_signed_rank(d)
    print(f"new={a.new}  ref={a.ref}  seeds={seeds}  subjects={len(subs)}")
    print(f"  mean accuracy  new {100*np.mean([A[s] for s in subs]):.2f}   ref {100*np.mean([B[s] for s in subs]):.2f}")
    print(f"  mean difference (new - ref): {100*ni['mean_diff']:+.2f} points")
    print(f"  one-sided 95% lower bound: {100*ni['lower_bound']:+.2f} points  (margin -{100*a.delta:.1f})")
    print(f"  non-inferior within {100*a.delta:.1f} point: {ni['non_inferior']}")
    print(f"  Wilcoxon two-sided p = {w['p_value']:.3g}; subjects where new is better/worse: {(d>0).sum()}/{(d<0).sum()}")


if __name__ == "__main__":
    main()
