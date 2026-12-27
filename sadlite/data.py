"""Data loading and windowing (assumption A8). numpy only, so it is testable without torch.
A recording file written by stage1/prepare_sleepedf.py holds eeg [N,3000], eog [N,3000], emg [N,30], y [N], epoch_idx [N].
Training uses windows of T=10 consecutive epochs; inference uses stride-1 windows and averages the logits that each
epoch receives from every window containing it."""
import glob
import os
import numpy as np
from .splits import subject_of_recording

T = 10
KEYS = {"E": "eeg", "O": "eog", "M": "emg"}


def load_recording(path, signals):
    z = np.load(path)
    rec = os.path.splitext(os.path.basename(path))[0]
    out = {"id": rec, "subject": subject_of_recording(rec), "y": z["y"].astype(np.int64),
           "epoch_idx": z["epoch_idx"].astype(np.int32)}
    for m in signals:
        out[m] = z[KEYS[m]]
    return out


def load_split(cache_dir, subjects, signals):
    subjects = set(subjects)
    recs = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        rid = os.path.splitext(os.path.basename(p))[0]
        if subject_of_recording(rid) in subjects:
            r = load_recording(p, signals)
            if len(r["y"]) < T:
                raise ValueError(f"{rid} has fewer than {T} epochs")
            recs.append(r)
    return recs


def window_starts(n, stride=1, T=T, offset=0):
    """Start indices of windows of length T inside a recording of n epochs; the last window always ends at n."""
    if n < T:
        raise ValueError("recording shorter than one window")
    s = list(range(offset, n - T + 1, stride))
    if not s or s[-1] != n - T:
        s.append(n - T)
    return np.array(s, dtype=np.int64)


def aggregate_window_logits(win_logits, starts, n, T=T):
    """win_logits [W,T,K] for windows beginning at `starts` -> per-epoch mean logits [n,K]."""
    K = win_logits.shape[-1]
    acc = np.zeros((n, K), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int64)
    for w, s in enumerate(starts):
        acc[s:s + T] += win_logits[w]
        cnt[s:s + T] += 1
    if (cnt == 0).any():
        raise ValueError("some epochs are covered by no window")
    return (acc / cnt[:, None]).astype(np.float32)
