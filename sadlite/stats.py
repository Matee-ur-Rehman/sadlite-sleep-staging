"""Per-subject statistics: bootstrap non-inferiority, Wilcoxon, Holm (document Section 5.7)."""
import math
import numpy as np
from scipy import stats as sps


def bootstrap_lower_bound(d, alpha=0.05, n_boot=10000, seed=0):
    """One-sided (1-alpha) lower bound for the mean of per-subject differences d.

    Draw n subjects with replacement, take the mean, repeat n_boot times, return the alpha-quantile.
    """
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha))


def noninferiority(d, delta=0.01, alpha=0.05, n_boot=10000, seed=0):
    """Test H0: mean(d) <= -delta against H1: mean(d) > -delta.

    d_i = accuracy of the UNIFIED model minus accuracy of the DEDICATED model on subject i
    (accuracies as fractions: delta=0.01 is the document's 1 point). Non-inferior when the
    one-sided lower bound is above -delta.
    """
    d = np.asarray(d, dtype=np.float64)
    lb = bootstrap_lower_bound(d, alpha, n_boot, seed)
    return {"n_subjects": int(d.size), "mean_diff": float(d.mean()), "lower_bound": lb,
            "delta": float(delta), "non_inferior": bool(lb > -delta)}


def wplus_moments(n):
    """Mean and variance of the Wilcoxon W+ under the null (document Section 5.7)."""
    return n * (n + 1) / 4.0, n * (n + 1) * (2 * n + 1) / 24.0


def wilcoxon_signed_rank(d, alternative="two-sided"):
    d = np.asarray(d, dtype=np.float64)
    if np.allclose(d, 0):
        return {"statistic": 0.0, "p_value": 1.0}
    r = sps.wilcoxon(d, alternative=alternative, zero_method="wilcox")
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue)}


def holm(pvalues, alpha=0.05):
    """Holm step-down procedure as written in the document: sort p ascending, reject H_(i) while
    p_(i) <= alpha / (m - i + 1) (i = 1..m), stop at the first failure. Returns reject flags in
    the original order."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    reject = np.zeros(m, dtype=bool)
    for rank, j in enumerate(order, start=1):
        if p[j] <= alpha / (m - rank + 1):
            reject[j] = True
        else:
            break
    return reject


def paired_report(acc_a, acc_b, n_boot=10000, seed=0):
    """Compare two models subject by subject. acc_a, acc_b: dict subject -> accuracy.
    Differences are b - a on the subjects both have."""
    subs = sorted(set(acc_a) & set(acc_b))
    if not subs:
        raise ValueError("no common subjects")
    a = np.array([acc_a[s] for s in subs])
    b = np.array([acc_b[s] for s in subs])
    d = b - a
    return {"n_subjects": len(subs), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_diff_b_minus_a": float(d.mean()),
            "lower95_one_sided": bootstrap_lower_bound(d, 0.05, n_boot, seed),
            "wilcoxon": wilcoxon_signed_rank(d)}
