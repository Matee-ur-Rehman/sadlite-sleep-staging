"""Common prediction-file format. Both members write this; the shared toolkit scores it.

One .npz per (model, fold, seed, test_subset). Arrays, one entry per test epoch:
  recording_id  str   e.g. 'SC4001E0'
  subject_id    str   e.g. 'SC400'
  epoch_idx     int32 position of the epoch inside its recording (after trimming)
  y_true        int8  0..4  (W, N1, N2, N3, R)
  logits        float32 [N, 5]   raw scores at temperature 1, BEFORE any per-subset temperature
  subset_idx    int8  0..5 mask that was active for that epoch (index into sadlite.subsets.SUBSET_NAMES)
  meta          JSON string: model, member, fold, seed, test_subset, folds_sha256, config_sha256, n_params
"""
import json
import numpy as np
from .metrics import summarize, per_subject_accuracy

REQUIRED = ("recording_id", "subject_id", "epoch_idx", "y_true", "logits", "subset_idx")
META_REQUIRED = ("model", "member", "fold", "seed", "test_subset", "folds_sha256")


def save_predictions(path, recording_id, subject_id, epoch_idx, y_true, logits, subset_idx, meta):
    missing = [k for k in META_REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"meta missing {missing}")
    n = len(y_true)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != (n, 5):
        raise ValueError("logits must be [N, 5]")
    if not (len(recording_id) == len(subject_id) == len(epoch_idx) == len(subset_idx) == n):
        raise ValueError("array length mismatch")
    y = np.asarray(y_true, dtype=np.int8)
    if y.size and (y.min() < 0 or y.max() > 4):
        raise ValueError("y_true outside 0..4")
    s = np.asarray(subset_idx, dtype=np.int8)
    if s.size and (s.min() < 0 or s.max() > 5):
        raise ValueError("subset_idx outside 0..5")
    np.savez_compressed(path, recording_id=np.asarray(recording_id), subject_id=np.asarray(subject_id),
                        epoch_idx=np.asarray(epoch_idx, dtype=np.int32), y_true=y, logits=logits,
                        subset_idx=s, meta=json.dumps(meta, sort_keys=True))


def load_predictions(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in REQUIRED}
    out["meta"] = json.loads(str(z["meta"]))
    return out


def evaluate_file(path):
    r = load_predictions(path)
    pred = r["logits"].argmax(axis=1)
    return {"meta": r["meta"], "pooled": summarize(r["y_true"], pred),
            "per_subject_accuracy": per_subject_accuracy(r["y_true"], pred, r["subject_id"])}


def collect_subject_accuracy(paths):
    """Merge per-subject accuracies over many files of ONE (model, test_subset, seed) across folds.
    Each subject is in exactly one test fold, so a duplicate subject is an error."""
    acc = {}
    for p in paths:
        for s, a in evaluate_file(p)["per_subject_accuracy"].items():
            if s in acc:
                raise ValueError(f"subject {s} appears twice (check folds / duplicate files)")
            acc[s] = a
    return acc
