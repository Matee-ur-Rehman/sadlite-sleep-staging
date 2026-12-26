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
