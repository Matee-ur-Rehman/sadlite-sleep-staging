import subprocess, sys, numpy as np
from sadlite import results


def test_make_folds_and_compare(tmp_path):
    recs = [f"SC4{i:02d}{n}E0" for i in range(78) for n in ((1, 2) if i < 75 else (1,))]   # 75*2 + 3 = 153
    (tmp_path / "recs.txt").write_text("\n".join(recs))
    out = subprocess.run([sys.executable, "scripts/make_folds.py", str(tmp_path / "recs.txt"), str(tmp_path / "f.json")],
                         capture_output=True, text=True, check=True).stdout
    assert "153 recordings, 78 subjects" in out and "WARNING" not in out
    rng = np.random.default_rng(0)
    for member, noise in (("A", 0.0), ("B", 0.5)):
        d = tmp_path / member; d.mkdir()
        for fold, subs in enumerate((["SC400", "SC401"], ["SC402", "SC403"])):
            n = 40
            y = rng.integers(0, 5, n); lg = np.eye(5)[y] * 3 + rng.normal(0, 1 + noise, (n, 5))
            results.save_predictions(d / f"f{fold}.npz", ["R"] * n, [subs[i % 2] for i in range(n)], np.arange(n), y, lg, [0] * n,
                                     {"model": "m", "member": member, "fold": fold, "seed": 0, "test_subset": "E", "folds_sha256": "x"})
    out = subprocess.run([sys.executable, "scripts/compare_members.py", str(tmp_path / "A"), str(tmp_path / "B")],
                         capture_output=True, text=True, check=True).stdout
    assert "('m', 'E', 0)" in out and "n_subjects" in out


def test_summarize_runs(tmp_path):
    from sadlite import results
    rng = np.random.RandomState(0)
    for f in range(2):
        n = 50
        y = rng.randint(0, 5, n)
        lg = np.eye(5)[y] * 3 + rng.randn(n, 5) * 0.1
        results.save_predictions(str(tmp_path / f"pred_x_f{f}_s0.npz"), ["r"] * n, ["s%d" % f] * n, np.arange(n), y, lg,
                                 np.zeros(n, int), {"model": "x", "member": "m", "fold": f, "seed": 0,
                                                    "test_subset": "E", "folds_sha256": "h"})
    out = subprocess.run([sys.executable, "scripts/summarize_runs.py", str(tmp_path)], capture_output=True, text=True, check=True).stdout
    assert "mean over folds" in out and "folds [0, 1]" in out and "acc 100.0" in out


def test_paired_within(tmp_path):
    from sadlite import results
    rng = np.random.RandomState(1)
    for model, noise in (("ref", 0.3), ("new", 0.3)):
        for f in range(2):
            n = 120
            y = rng.randint(0, 5, n)
            lg = np.eye(5)[y] * 2 + rng.randn(n, 5) * noise
            subj = np.array(["s%d%d" % (f, i // 20) for i in range(n)])
            results.save_predictions(str(tmp_path / f"pred_{model}_f{f}_s0.npz"), ["r"] * n, subj, np.arange(n), y, lg,
                                     np.zeros(n, int), {"model": model, "member": "m", "fold": f, "seed": 0,
                                                        "test_subset": "E", "folds_sha256": "h"})
    out = subprocess.run([sys.executable, "scripts/paired_within.py", str(tmp_path), "--new", "new:E", "--ref", "ref:E"],
                         capture_output=True, text=True, check=True).stdout
    assert "mean difference" in out and "non-inferior" in out and "subjects=12" in out


def test_paired_within_seed_all(tmp_path):
    from sadlite import results
    rng = np.random.RandomState(2)
    for model in ("ref", "new"):
        for seed in (0, 1):
            for f in range(2):
                n = 120
                y = rng.randint(0, 5, n)
                lg = np.eye(5)[y] * 2 + rng.randn(n, 5) * 0.3
                subj = np.array(["s%d%d" % (f, i // 20) for i in range(n)])
                results.save_predictions(str(tmp_path / f"pred_{model}_f{f}_s{seed}.npz"), ["r"] * n, subj, np.arange(n), y, lg,
                                         np.zeros(n, int), {"model": model, "member": "m", "fold": f, "seed": seed,
                                                            "test_subset": "E", "folds_sha256": "h"})
    out = subprocess.run([sys.executable, "scripts/paired_within.py", str(tmp_path), "--new", "new:E", "--ref", "ref:E", "--seed", "all"],
                         capture_output=True, text=True, check=True).stdout
    assert "seeds=[0, 1]" in out and "subjects=12" in out
