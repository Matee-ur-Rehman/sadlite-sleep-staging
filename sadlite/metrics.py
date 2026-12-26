"""Confusion matrix, accuracy, F1, macro-F1, Cohen's kappa (document Section 4)."""
import numpy as np


def confusion_matrix(y_true, y_pred, K=5):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("shape mismatch")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= K or y_pred.min() < 0 or y_pred.max() >= K):
        raise ValueError("labels outside 0..K-1")
    return np.bincount(K * y_true + y_pred, minlength=K * K).reshape(K, K)


def accuracy_from_cm(C):
    C = np.asarray(C)
    n = C.sum()
    return float(np.trace(C) / n) if n else float("nan")


def f1_per_class(C):
    """F1_c = 2 TP / (2 TP + FP + FN); 0 when the class never occurs and is never predicted."""
    C = np.asarray(C, dtype=np.float64)
    tp = np.diag(C)
    fp = C.sum(axis=0) - tp
    fn = C.sum(axis=1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def macro_f1_from_cm(C):
    return float(f1_per_class(C).mean())


def kappa_from_cm(C):
    C = np.asarray(C, dtype=np.float64)
    n = C.sum()
    if n == 0:
        return float("nan")
    po = np.trace(C) / n
    pe = float((C.sum(axis=1) / n) @ (C.sum(axis=0) / n))
    if np.isclose(1 - pe, 0):
        return 1.0 if np.isclose(po, 1) else 0.0
    return float((po - pe) / (1 - pe))


def summarize(y_true, y_pred, K=5):
    C = confusion_matrix(y_true, y_pred, K)
    return {
        "n": int(C.sum()),
        "accuracy": accuracy_from_cm(C),
        "macro_f1": macro_f1_from_cm(C),
        "kappa": kappa_from_cm(C),
        "f1_per_class": f1_per_class(C).tolist(),
        "confusion": C.tolist(),
    }


def per_subject_accuracy(y_true, y_pred, subject_ids):
    """Accuracy of each subject (the unit of independence, document Section 5.3).

    All recordings of a subject are pooled into that subject's accuracy.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    subject_ids = np.asarray(subject_ids)
    out = {}
    for s in np.unique(subject_ids):
        m = subject_ids == s
        out[str(s)] = float((y_true[m] == y_pred[m]).mean())
    return out
