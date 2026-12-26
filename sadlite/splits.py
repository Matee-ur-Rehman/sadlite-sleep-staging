"""Subject-wise 10-fold splits, identical for both implementers (assumption A22).

Rule (deterministic): sort the subject ids, shuffle with RandomState(seed), cut into n_folds nearly
equal groups. Fold f: test = group f, validation = group (f+1) mod n_folds, train = all others.
Both members must use the committed folds.json; its sha256 is stored in every result file.
"""
import hashlib
import json
import numpy as np


def subject_of_recording(rec_id):
    """Sleep-EDF cassette name SC4ssNE0 -> subject 'SC4ss' (first five characters; N is the night)."""
    return str(rec_id)[:5]


def make_subject_folds(subject_ids, n_folds=10, seed=0):
    subs = sorted(set(str(s) for s in subject_ids))
    if len(subs) < n_folds:
        raise ValueError("fewer subjects than folds")
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(subs))
    groups = [sorted(subs[i] for i in g) for g in np.array_split(order, n_folds)]
    folds = []
    for f in range(n_folds):
        test = groups[f]
        val = groups[(f + 1) % n_folds]
        train = sorted(s for g in range(n_folds) if g not in (f, (f + 1) % n_folds) for s in groups[g])
        folds.append({"fold": f, "train": train, "val": val, "test": test})
    check_folds(folds, subs)
    return {"protocol": {"n_folds": n_folds, "seed": seed,
                         "rule": "val = next group; train = rest; groups from RandomState(seed).permutation(sorted subjects)"},
            "subjects": subs, "folds": folds}


def check_folds(folds, subjects):
    subjects = set(subjects)
    seen_test = []
    for f in folds:
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        if tr & va or tr & te or va & te:
            raise AssertionError(f"fold {f['fold']}: train/val/test overlap")
        if tr | va | te != subjects:
            raise AssertionError(f"fold {f['fold']}: subjects missing")
        seen_test += list(te)
    if sorted(seen_test) != sorted(subjects):
        raise AssertionError("each subject must be in exactly one test set")


def save_folds(obj, path):
    text = json.dumps(obj, indent=1, sort_keys=True)
    with open(path, "w") as fh:
        fh.write(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load_folds(path):
    with open(path) as fh:
        text = fh.read()
    obj = json.loads(text)
    check_folds(obj["folds"], obj["subjects"])
    return obj, hashlib.sha256(text.encode()).hexdigest()
