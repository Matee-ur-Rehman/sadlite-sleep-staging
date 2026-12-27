"""Stage 1 reference data preparation for Sleep-EDF-78 (cassette). RUN ON KAGGLE (internet on).
STATUS: written in the sandbox, NOT yet run on real data. Treat the first Kaggle run as its test.
Each member should write or review their own version; this one is a starting point, not a shared contract.
Implements assumptions A1,A2,A5,A6,A7 from docs/ASSUMPTIONS.md.

    pip install mne scipy
    python prepare_sleepedf.py --out /kaggle/working/cache
Outputs per recording: <out>/<rec>.npz  (eeg [N,3000], eog [N,3000], emg [N,30], y [N]) float16/int8
Plus: recordings.txt, epoch_counts.json (trimmed vs untrimmed vs the document's 195,469), checksums.json
"""
import argparse, hashlib, json, os
import numpy as np
import mne
from mne.datasets.sleep_physionet.age import fetch_data
from scipy.signal import butter, sosfiltfilt

STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
         "Sleep stage 4": 3, "Sleep stage R": 4}           # S3+S4 -> N3 (A6); '?' and 'Movement time' dropped
EPOCH, FS = 30, 100
TRIM_MIN = 30                                                 # A7

def bandpass(x, lo=0.3, hi=45.0):
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x)

def zs(x):
    return (x - x.mean()) / (x.std() + 1e-8)

def process(psg, hyp):
    raw = mne.io.read_raw_edf(psg, preload=True, verbose="error")   # mne brings 1 Hz EMG up to 100 Hz
    ann = mne.read_annotations(hyp)
    n_total = int(raw.n_times // (EPOCH * FS))
    eeg = bandpass(raw.get_data(picks="EEG Fpz-Cz")[0])
    eog = bandpass(raw.get_data(picks="EOG horizontal")[0])
    emg = raw.get_data(picks="EMG submental")[0]
    emg = emg[: (len(emg) // FS) * FS].reshape(-1, FS).mean(1)      # back to 1 Hz (A2)
    eeg, eog, emg = zs(eeg), zs(eog), zs(emg)
    y = np.full(n_total, -1, np.int8)                               # -1 = unscored / movement
    for on, du, d in zip(ann.onset, ann.duration, ann.description):
        if d in STAGE:
            a, b = int(round(on / EPOCH)), int(round((on + du) / EPOCH))
            y[a:min(b, n_total)] = STAGE[d]
    X = eeg[: n_total * EPOCH * FS].reshape(n_total, EPOCH * FS)
    O = eog[: n_total * EPOCH * FS].reshape(n_total, EPOCH * FS)
    M = emg[: n_total * EPOCH].reshape(n_total, EPOCH)
    return X, O, M, y

def trim_range(y):
    nz = np.where(y > 0)[0]
    if len(nz) == 0:
        return 0, len(y)
    k = TRIM_MIN * 2
    return max(0, nz[0] - k), min(len(y), nz[-1] + 1 + k)

def local_files(raw_dir):
    """Pair PSG and hypnogram EDF files already on disk (e.g. a Kaggle input dataset).
    SC4001E0-PSG.edf pairs with SC4001EC-Hypnogram.edf: they share the first 6 characters."""
    import glob
    psgs = sorted(glob.glob(os.path.join(raw_dir, "**", "SC*-PSG.edf"), recursive=True))
    hyps = {os.path.basename(h)[:6]: h for h in glob.glob(os.path.join(raw_dir, "**", "SC*-Hypnogram.edf"), recursive=True)}
    pairs = [[p, hyps[os.path.basename(p)[:6]]] for p in psgs if os.path.basename(p)[:6] in hyps]
    print(f"found {len(psgs)} PSG, {len(hyps)} hypnogram files, {len(pairs)} pairs")
    return pairs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--raw-dir", default="", help="folder with the EDF files already downloaded; skips the download")
    ap.add_argument("--limit", type=int, default=0, help="process only first N recordings (smoke test)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.raw_dir:
        files = local_files(a.raw_dir)
    else:
        MISSING = {39, 68, 69, 78, 79}                      # subject ids absent from the dataset (78 subjects remain)
        subjects = [s for s in range(83) if s not in MISSING]
        if a.limit: subjects = subjects[: (a.limit + 1) // 2]       # download only what the smoke test needs
        files = fetch_data(subjects=subjects, recording=[1, 2], on_missing="warn")  # list of [psg, hypnogram]
    if a.limit: files = files[: a.limit]
    counts, sums, recs = {}, {}, []
    for psg, hyp in files:
        rec = os.path.basename(psg)[:7]                              # e.g. SC4001E
        X, O, M, y = process(psg, hyp)
        scored = y >= 0
        lo, hi = trim_range(y)
        keep = np.zeros_like(scored); keep[lo:hi] = True; keep &= scored
        counts[rec] = {"scored": int(scored.sum()), "trimmed": int(keep.sum())}
        np.savez_compressed(f"{a.out}/{rec}.npz", eeg=X[keep].astype(np.float16), eog=O[keep].astype(np.float16),
                            emg=M[keep].astype(np.float16), y=y[keep], epoch_idx=np.where(keep)[0].astype(np.int32))
        sums[rec] = hashlib.sha256(open(f"{a.out}/{rec}.npz", "rb").read()).hexdigest()[:16]
        recs.append(rec); print(rec, counts[rec], flush=True)
    tot = {k: sum(c[k] for c in counts.values()) for k in ("scored", "trimmed")}
    rep = {"n_recordings": len(recs), "n_subjects": len({r[:5] for r in recs}), **tot,
           "document_says": {"recordings": 153, "scored_epochs": 195469}}
    json.dump({"summary": rep, "per_recording": counts}, open(f"{a.out}/epoch_counts.json", "w"), indent=1)
    json.dump(sums, open(f"{a.out}/checksums.json", "w"), indent=1)
    open(f"{a.out}/recordings.txt", "w").write("\n".join(sorted(recs)) + "\n")
    print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    main()