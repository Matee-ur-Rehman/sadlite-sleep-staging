"""Every test reproduces a number or identity that the SAD-Lite document states or proves."""
import math
import numpy as np
import pytest
from scipy.special import softmax

from sadlite import metrics, stats, calibration, splits, theory, subsets, results


# ---------- Section 4: metrics ----------
C3 = np.array([[40, 5, 5], [10, 20, 0], [0, 5, 15]])


def test_worked_example_4_3():
    assert metrics.accuracy_from_cm(C3) == pytest.approx(0.75)
    f1 = metrics.f1_per_class(C3)
    assert f1 == pytest.approx([0.80, 2 / 3, 0.75])
    assert metrics.macro_f1_from_cm(C3) == pytest.approx(0.739, abs=5e-4)
    assert metrics.kappa_from_cm(C3) == pytest.approx(0.37 / 0.62)           # 0.597


def test_worked_example_4_4_useless_model():
    # half the epochs are N2 (class 2), model always says N2
    y = np.array([2] * 50 + [0] * 10 + [1] * 10 + [3] * 15 + [4] * 15)
    p = np.full_like(y, 2)
    s = metrics.summarize(y, p)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["macro_f1"] == pytest.approx(0.667 / 5, abs=1e-3)               # 0.133
    assert s["kappa"] == pytest.approx(0.0, abs=1e-12)


def test_confusion_rejects_bad_labels():
    with pytest.raises(ValueError):
        metrics.confusion_matrix([0, 5], [0, 1])


def test_f1_closed_form_equals_harmonic_mean():
    rng = np.random.default_rng(0)
    C = rng.integers(1, 50, size=(5, 5))
    tp = np.diag(C); prec = tp / C.sum(0); rec = tp / C.sum(1)
    assert metrics.f1_per_class(C) == pytest.approx(2 * prec * rec / (prec + rec))


# ---------- Section 3: softmax and cross-entropy ----------
def test_softmax_properties_and_ce_gradient():
    z = np.array([1.2, -0.3, 0.5, 2.0, 0.1])
    p = softmax(z)
    assert p.sum() == pytest.approx(1) and np.all(p > 0)
    assert softmax(z + 7.0) == pytest.approx(p)                                # Prop 3.1 (ii)
    y = 3
    ce = lambda zz: -np.log(softmax(zz)[y])
    num = np.array([(ce(z + 1e-6 * np.eye(5)[k]) - ce(z - 1e-6 * np.eye(5)[k])) / 2e-6 for k in range(5)])
    assert num == pytest.approx(p - np.eye(5)[y], abs=1e-6)                    # Prop 3.3


# ---------- Section 10: KL and temperature ----------
def test_kl_nonnegative_and_zero_iff_equal():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = rng.dirichlet(np.ones(5)); p = rng.dirichlet(np.ones(5))
        assert (q * np.log(q / p)).sum() >= -1e-12
    q = rng.dirichlet(np.ones(5))
    assert (q * np.log(q / q)).sum() == 0


def test_soft_term_gradient_and_T2_scaling():
    rng = np.random.default_rng(2)
    z, v = rng.normal(size=5), rng.normal(size=5)
    z -= z.mean(); v -= v.mean()
    T = 2.0
    kl = lambda zz: (softmax(v / T) * np.log(softmax(v / T) / softmax(zz / T))).sum()
    num = np.array([(kl(z + 1e-6 * np.eye(5)[k]) - kl(z - 1e-6 * np.eye(5)[k])) / 2e-6 for k in range(5)])
    assert num == pytest.approx((softmax(z / T) - softmax(v / T)) / T, abs=1e-7)   # Prop 10.4
    T = 1000.0                                                                     # Prop 10.5 (large T)
    g = (softmax(z / T) - softmax(v / T)) / T
    assert T ** 2 * g == pytest.approx((z - v) / 5, rel=5e-3)


def test_temperature_limits():
    z = np.array([2.0, 1.0, 0.0, -1.0, 0.5])
    assert softmax(z / 1e6) == pytest.approx(np.full(5, 0.2), abs=1e-5)
    assert softmax(z / 1e-3).argmax() == 0 and softmax(z / 1e-3).max() == pytest.approx(1)


# ---------- Section 5: statistics ----------
def test_wplus_moments():
    n = 12
    mean, var = stats.wplus_moments(n)
    ranks = np.arange(1, n + 1)
    assert mean == pytest.approx(ranks.sum() / 2) and var == pytest.approx((ranks ** 2).sum() / 4)


def test_max_of_two_noisy_estimates_is_biased_up():                            # Prop 5.3
    rng = np.random.default_rng(3)
    sigma = 0.02
    e = rng.normal(0, sigma, size=(400000, 2))
    assert (e.max(axis=1)).mean() == pytest.approx(sigma / math.sqrt(math.pi), rel=0.02)


def test_holm_matches_definition_and_controls_fwer():
    assert stats.holm([0.001, 0.04, 0.03, 0.2], 0.05).tolist() == [True, False, False, False]
    assert stats.holm([0.001, 0.009, 0.012, 0.2], 0.05).tolist() == [True, True, True, False]
    # stop at the first failure even if a later p-value would pass its own threshold
    # sorted: 0.0001 <= .05/3 reject; 0.02 <= .05/2 reject; 0.9 > .05 stop
    assert stats.holm([0.02, 0.0001, 0.9], 0.05).tolist() == [True, True, False]
    # a later small p-value is never rejected after a failure: sorted 0.03 > .05/3 stops everything
    assert stats.holm([0.03, 0.035, 0.04], 0.05).tolist() == [False, False, False]
    rng = np.random.default_rng(4); false_rej = 0
    for _ in range(4000):                                                        # 6 true nulls
        false_rej += stats.holm(rng.uniform(size=6), 0.05).any()
    assert false_rej / 4000 <= 0.05 + 0.012


def test_noninferiority_decision():
    rng = np.random.default_rng(5)
    d_ok = rng.normal(-0.002, 0.01, size=78)       # unified about 0.2 points worse, small spread
    d_bad = rng.normal(-0.03, 0.01, size=78)
    assert stats.noninferiority(d_ok, 0.01)["non_inferior"]
    assert not stats.noninferiority(d_bad, 0.01)["non_inferior"]


# ---------- Section 11: calibration and conformal ----------
def test_conformal_worked_example_11_3():
    assert calibration.conformal_k(999, 0.1) == 900


def test_conformal_coverage_is_k_over_n_plus_1():                               # Theorem 11.2
    rng = np.random.default_rng(6); n, trials, hit = 999, 20000, 0
    for _ in range(trials):
        s = rng.uniform(size=n + 1)
        q = np.sort(s[:n])[calibration.conformal_k(n, 0.1) - 1]
        hit += s[n] <= q
    assert hit / trials == pytest.approx(900 / 1000, abs=0.005)


def test_conformal_on_calibrated_classifier_and_sets():
    rng = np.random.default_rng(7)
    P = rng.dirichlet(np.ones(5) * 0.5, size=6000)
    y = np.array([rng.choice(5, p=p) for p in P])
    q = calibration.conformal_qhat(P[:3000], y[:3000], 0.1)
    cov, size = calibration.coverage_and_size(calibration.prediction_sets(P[3000:], q), y[3000:])
    assert cov >= 0.88 and size >= 1.0
    assert calibration.conformal_qhat(P[:5], y[:5], 0.01) == float("inf")      # k > n


def test_mondrian_gives_each_group_its_own_threshold():
    rng = np.random.default_rng(8)
    P1 = rng.dirichlet(np.ones(5) * 0.3, size=2000); P2 = rng.dirichlet(np.ones(5) * 3, size=2000)
    y1 = np.array([rng.choice(5, p=p) for p in P1]); y2 = np.array([rng.choice(5, p=p) for p in P2])
    P = np.vstack([P1, P2]); y = np.concatenate([y1, y2]); g = np.r_[np.zeros(2000), np.ones(2000)].astype(int)
    q = calibration.mondrian_qhat(P, y, g, 0.1)
    assert q[1] > q[0]                         # the harder (flatter) group needs a larger threshold


def test_temperature_scaling_recovers_known_temperature_and_keeps_argmax():  # Prop 11.1
    rng = np.random.default_rng(9)
    true_tau = 2.5
    z = rng.normal(0, 3, size=(20000, 5)) * true_tau       # logits that are over-confident by 2.5x
    y = np.array([rng.choice(5, p=softmax(row / true_tau)) for row in z])
    tau = calibration.fit_temperature(z, y)
    assert tau == pytest.approx(true_tau, rel=0.06)
    assert (z.argmax(1) == (z / tau).argmax(1)).all()
    assert calibration.ece(calibration.probs_from_logits(z, tau), y) < calibration.ece(calibration.probs_from_logits(z), y)


def test_ece_perfect_and_overconfident():
    rng = np.random.default_rng(10)
    P = rng.dirichlet(np.ones(5), size=40000)
    y = np.array([rng.choice(5, p=p) for p in P])
    assert calibration.ece(P, y) < 0.01
    sharp = softmax(np.log(P) * 3, axis=1)
    assert calibration.ece(sharp, y) > 0.05


# ---------- Sections 7-9, 12: sizes ----------
def test_worked_example_7_5_encoder_sizes():
    assert [theory.conv_out_len(3000, 7, 2, 3), theory.conv_out_len(1500, 5, 2, 2), theory.conv_out_len(750, 5, 2, 2)] == [1500, 750, 375]
    assert [theory.conv_params(1, 8, 7), theory.conv_params(8, 16, 5), theory.conv_params(16, 16, 5)] == [64, 656, 1296]
    assert theory.receptive_field([(7, 2), (5, 2), (5, 2)]) == 31


def test_gru_and_subset_row_counts():
    assert theory.gru_params(64, 32) == 9408 and theory.gru_params(64, 32, True) == 18816     # 8.3
    assert theory.subset_row_params(64, 32, 2, 1) == 448 and theory.subset_row_params(64, 32, 2, 2) == 768  # 12.2
    assert theory.storage_bytes(33400, 32) == 133600 and theory.storage_bytes(33400, 8) == 33400


def test_six_rows_vs_two_percent_budget():
    """Document inconsistency (roadmap Section 2, row 1): six rows alone exceed the '2%' budget."""
    base = 33400
    assert 6 * theory.subset_row_params(64, 32, 2, 1) / base > 0.02
    assert 6 * theory.subset_row_params(64, 32, 2, 1) / base == pytest.approx(0.0805, abs=1e-3)


def test_modality_dropout_probabilities_example_9_4():
    # Prop 9.3 with all 7 non-empty subsets (rho = 0.3): 0.353, 0.151, 0.065
    rho = 0.3
    pi = lambda k: (1 - rho) ** k * rho ** (3 - k) / (1 - rho ** 3)
    assert [round(pi(3), 3), round(pi(2), 3), round(pi(1), 3)] == [0.353, 0.151, 0.065]
    assert pi(3) + 3 * pi(2) + 3 * pi(1) == pytest.approx(1)
    six = subsets.subset_probs_modality_dropout(rho)
    assert sum(six.values()) == pytest.approx(1) and set(six) == set(subsets.SUBSET_NAMES)


# ---------- Section 14: the distillation bound ----------
def test_theorem_14_7_numbers_and_pinsker():
    lb, pen = theory.distillation_bound(0.83, 0.0, 0.05, 0.5)
    assert pen == pytest.approx(0.632, abs=1e-3)                  # roadmap Section 2, row 4
    rng = np.random.default_rng(11)
    for _ in range(500):                                          # Lemma 14.6
        q = rng.dirichlet(np.ones(5)); p = rng.dirichlet(np.ones(5))
        assert 0.5 * np.abs(p - q).sum() <= math.sqrt(0.5 * (q * np.log(q / p)).sum()) + 1e-12


def test_pcgrad_projection_is_orthogonal():                       # Section 9.6
    rng = np.random.default_rng(12)
    for _ in range(50):
        ga, gb = rng.normal(size=20), rng.normal(size=20)
        if ga @ gb < 0:
            gp = ga - (ga @ gb) / (gb @ gb) * gb
            assert gp @ gb == pytest.approx(0, abs=1e-10)


def test_uncertainty_weight_is_one_over_two_loss():               # Section 13.2
    L = 0.7
    f = lambda s: L / (2 * s * s) + math.log(s)
    s0 = math.sqrt(L)                                              # claimed minimiser: sigma^2 = L
    h = 1e-6
    assert (f(s0 + h) - f(s0 - h)) / (2 * h) == pytest.approx(0, abs=1e-6)
    assert f(s0) < f(s0 * 0.9) and f(s0) < f(s0 * 1.1)
    assert 1 / (2 * s0 ** 2) == pytest.approx(1 / (2 * L))          # effective weight 1/(2L)


# ---------- folds and result files ----------
def test_subject_from_recording_and_folds(tmp_path):
    assert splits.subject_of_recording("SC4001E0") == splits.subject_of_recording("SC4002E0") == "SC400"
    assert splits.subject_of_recording("SC4012E0") == "SC401"
    subs = [f"SC4{i:02d}" for i in range(78)]
    obj = splits.make_subject_folds(subs, 10, seed=0)
    assert [len(f["test"]) for f in obj["folds"]] == [8] * 8 + [7] * 2
    assert all(len(f["val"]) in (7, 8) for f in obj["folds"])
    assert obj == splits.make_subject_folds(list(reversed(subs)), 10, seed=0)      # order-independent
    p = tmp_path / "folds.json"
    h1 = splits.save_folds(obj, p)
    obj2, h2 = splits.load_folds(p)
    assert h1 == h2 and obj2["folds"] == obj["folds"]


def test_results_roundtrip_and_validation(tmp_path):
    n = 12
    rng = np.random.default_rng(13)
    y = rng.integers(0, 5, n); logits = rng.normal(size=(n, 5))
    kw = dict(recording_id=["SC4001E0"] * 6 + ["SC4011E0"] * 6, subject_id=["SC400"] * 6 + ["SC401"] * 6,
              epoch_idx=list(range(6)) * 2, y_true=y, logits=logits, subset_idx=[5] * n,
              meta={"model": "m", "member": "A", "fold": 0, "seed": 0, "test_subset": "EOM", "folds_sha256": "x"})
    p = tmp_path / "r.npz"
    results.save_predictions(p, **kw)
    ev = results.evaluate_file(p)
    pred = logits.argmax(1)
    assert ev["pooled"]["accuracy"] == pytest.approx((pred == y).mean())
    assert set(ev["per_subject_accuracy"]) == {"SC400", "SC401"}
    bad = dict(kw); bad["y_true"] = np.full(n, 7)
    with pytest.raises(ValueError):
        results.save_predictions(tmp_path / "b.npz", **bad)
    with pytest.raises(ValueError):
        results.collect_subject_accuracy([p, p])          # same subjects twice
