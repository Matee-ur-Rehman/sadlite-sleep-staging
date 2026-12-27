"""Stage 2/3: train one dedicated or unified-baseline model on one fold and one seed, save test predictions.
Needs PyTorch; written without a GPU in the sandbox, so the first run is also its test (use --debug first).

Example (Kaggle, GPU on):
  python scripts/train_pilot.py --cache /kaggle/input/<dataset> --folds configs/folds.json --fold 0 --seed 0 \
      --signals E --out runs/E_f0_s0
--signals is the set of encoders the model has and the signals it is given: E, O, EO, EM, OM, EOM (dedicated model).
Assumptions: A8 windows, A11 optimiser (Adam 1e-3, batch 64, <=40 epochs, patience 8 on validation macro-F1).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import argparse, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sadlite import data, metrics, results, splits, subsets
from sadlite.model import SleepNet, n_params


def pack(recs, signals, device):
    """Concatenate all recordings of a split into GPU-resident tensors; remember (offset, length) per recording."""
    X = {m: torch.from_numpy(np.concatenate([r[m] for r in recs])).to(device) for m in signals}   # float16
    y = torch.from_numpy(np.concatenate([r["y"] for r in recs])).to(device)
    off, o = [], 0
    for r in recs:
        off.append((o, len(r["y"]))); o += len(r["y"])
    return X, y, off


def batch_x(X, idx):
    return {m: X[m][idx].float() for m in X}


@torch.no_grad()
def predict(model, X, off, signals, stride, device, amp, bs=128):
    """Per-recording mean logits [n,5] using windows of stride `stride` (1 for the final test)."""
    model.eval(); out = []
    ar = torch.arange(data.T, device=device)
    for (o, n) in off:
        starts = data.window_starts(n, stride)
        chunks = []
        for i in range(0, len(starts), bs):
            st = torch.from_numpy(starts[i:i + bs]).to(device)
            idx = o + st[:, None] + ar[None, :]
            with torch.autocast(device_type=device.type, enabled=amp):
                lg = model(batch_x(X, idx))
            chunks.append(lg.float().cpu().numpy())
        out.append(data.aggregate_window_logits(np.concatenate(chunks), starts, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signals", default="E"); ap.add_argument("--out", required=True)
    ap.add_argument("--member", default="member"); ap.add_argument("--model-name", default="")
    ap.add_argument("--max-epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-stride", type=int, default=5); ap.add_argument("--val-stride", type=int, default=5)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--debug", action="store_true", help="tiny run: 8 train recordings, 2 epochs")
    a = ap.parse_args()

    signals = tuple(a.signals)
    mask = tuple(int(m in signals) for m in "EOM")
    subset_idx = subsets.subset_index(mask)                      # raises for EMG alone
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (device.type == "cuda") and not a.no_amp
    os.makedirs(a.out, exist_ok=True)

    folds, folds_sha = splits.load_folds(a.folds)
    fd = folds["folds"][a.fold]
    tr, va, te = (data.load_split(a.cache, fd[k], signals) for k in ("train", "val", "test"))
    if a.debug:
        tr, va, te = tr[:8], va[:2], te[:2]; a.max_epochs = 2
    print(f"fold {a.fold}: train {len(tr)} / val {len(va)} / test {len(te)} recordings; device {device}; amp {amp}", flush=True)
    Xtr, ytr, otr = pack(tr, signals, device); Xva, yva, ova = pack(va, signals, device)

    model = SleepNet(signals).to(device)
    npar = n_params(model); print("parameters:", npar, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=amp)
    ar = torch.arange(data.T, device=device)
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    best, best_ep, bad = -1.0, -1, 0
    ckpt = os.path.join(a.out, "best.pt")
    yva_np = yva.cpu().numpy()

    for ep in range(a.max_epochs):
        t0 = time.time(); model.train()
        starts = np.concatenate([o + data.window_starts(n, a.train_stride, offset=np.random.randint(a.train_stride))
                                 for (o, n) in otr])
        np.random.shuffle(starts)
        tot, cnt = 0.0, 0
        for i in range(0, len(starts), a.batch):
            st = torch.from_numpy(starts[i:i + a.batch]).to(device)
            idx = st[:, None] + ar[None, :]
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(batch_x(Xtr, idx))
                loss = F.cross_entropy(logits.reshape(-1, 5).float(), ytr[idx].reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(st); cnt += len(st)
        pv = np.concatenate(predict(model, Xva, ova, signals, a.val_stride, device, amp))
        s = metrics.summarize(yva_np, pv.argmax(1))
        rec = {"epoch": ep, "train_loss": tot / cnt, "val_acc": s["accuracy"], "val_mf1": s["macro_f1"],
               "val_kappa": s["kappa"], "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if s["macro_f1"] > best:
            best, best_ep, bad = s["macro_f1"], ep, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    del Xtr, Xva; torch.cuda.empty_cache() if device.type == "cuda" else None
    Xte, yte, ote = pack(te, signals, device)
    lg = predict(model, Xte, ote, signals, 1, device, amp)
    name = a.model_name or f"dedicated_{a.signals}"
    meta = {"model": name, "member": a.member, "fold": a.fold, "seed": a.seed,
            "test_subset": subsets.SUBSET_NAMES[subset_idx], "folds_sha256": folds_sha,
            "n_params": npar, "best_epoch": best_ep, "best_val_mf1": best, "args": vars(a)}
    path = os.path.join(a.out, f"pred_{name}_f{a.fold}_s{a.seed}.npz")
    results.save_predictions(
        path,
        recording_id=np.concatenate([[r["id"]] * len(r["y"]) for r in te]),
        subject_id=np.concatenate([[r["subject"]] * len(r["y"]) for r in te]),
        epoch_idx=np.concatenate([r["epoch_idx"] for r in te]),
        y_true=np.concatenate([r["y"] for r in te]), logits=np.concatenate(lg),
        subset_idx=np.full(sum(len(r["y"]) for r in te), subset_idx), meta=meta)
    ev = results.evaluate_file(path)["pooled"]
    print("TEST", {k: ev[k] for k in ("n", "accuracy", "macro_f1", "kappa")}, "saved", path, flush=True)


if __name__ == "__main__":
    main()
