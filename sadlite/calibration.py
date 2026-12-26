"""Calibration (ECE, NLL, Brier, temperature scaling) and split / Mondrian conformal sets
(document Sections 4.4 and 11)."""
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def probs_from_logits(logits, tau=1.0):
    return softmax(np.asarray(logits, dtype=np.float64) / tau, axis=-1)


def nll(probs, labels, eps=1e-12):
    p = np.asarray(probs)[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(p, eps, 1)).mean())


def brier(probs, labels):
    probs = np.asarray(probs)
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece(probs, labels, n_bins=10):
    """Expected calibration error, equal-width confidence bins (eq. 11)."""
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(total)


def fit_temperature(logits, labels, beta_bounds=(1e-2, 1e2)):
    """Fit tau by minimising NLL over beta = 1/tau (convex in beta, Prop. 11.1). Returns tau."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    idx = np.arange(len(y))

    def f(beta):
        s = beta * z
        return float((logsumexp(s, axis=1) - s[idx, y]).mean())

    res = minimize_scalar(f, bounds=beta_bounds, method="bounded", options={"xatol": 1e-9})
    return float(1.0 / res.x)


def conformal_k(n, alpha):
    return math.ceil(round((n + 1) * (1 - alpha), 9))


def conformal_qhat(probs, labels, alpha=0.1):
    """Split conformal threshold: k-th smallest score S_i = 1 - p_{y_i}, k = ceil((n+1)(1-alpha)).
    If k > n no finite threshold is guaranteed and +inf is returned (the set is all classes)."""
    probs = np.asarray(probs)
    s = 1.0 - probs[np.arange(len(labels)), labels]
    n = len(s)
    k = conformal_k(n, alpha)
    if k > n:
        return float("inf")
    return float(np.sort(s)[k - 1])


def prediction_sets(probs, qhat):
    """Boolean matrix [N, K]: class c in the set iff 1 - p_c <= qhat (qhat scalar or per-row)."""
    probs = np.asarray(probs)
    q = np.asarray(qhat, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    return (1.0 - probs) <= q


def coverage_and_size(sets, labels):
    labels = np.asarray(labels)
    cov = sets[np.arange(len(labels)), labels].mean()
    return float(cov), float(sets.sum(axis=1).mean())


def mondrian_qhat(probs, labels, group, alpha=0.1):
    """One threshold per group (here: per sensor subset), calibrated on that group only."""
    probs, labels, group = np.asarray(probs), np.asarray(labels), np.asarray(group)
    return {int(g): conformal_qhat(probs[group == g], labels[group == g], alpha) for g in np.unique(group)}
