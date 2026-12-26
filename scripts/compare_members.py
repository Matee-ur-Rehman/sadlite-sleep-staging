"""Compare member A and member B, subject by subject, from their prediction files.

usage: python scripts/compare_members.py <dirA> <dirB> [--model NAME] [--test-subset E]
Each directory holds the .npz files written with sadlite.results.save_predictions.
Prints, for every (model, test_subset, seed) present in both: the per-subject accuracy of each member,
the paired difference with a one-sided 95% lower bound and a Wilcoxon test.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import argparse, collections, glob, os
from sadlite import results, stats


def index(d):
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)):
        m = results.load_predictions(p)["meta"]
        groups[(m["model"], m["test_subset"], int(m["seed"]))].append(p)
    return groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--model"); ap.add_argument("--test-subset")
    a = ap.parse_args()
    A, B = index(a.a), index(a.b)
    for key in sorted(set(A) & set(B)):
        if (a.model and key[0] != a.model) or (a.test_subset and key[1] != a.test_subset):
            continue
        rep = stats.paired_report(results.collect_subject_accuracy(A[key]), results.collect_subject_accuracy(B[key]))
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != "wilcoxon"},
              "wilcoxon p=%.3g" % rep["wilcoxon"]["p_value"])
    only = sorted(set(A) ^ set(B))
    if only:
        print("present for only one member:", only)
