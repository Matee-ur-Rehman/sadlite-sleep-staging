import numpy as np
from sadlite.data import window_starts, aggregate_window_logits, T

def test_window_starts_cover_end():
    s = window_starts(37, stride=5)
    assert s[0] == 0 and s[-1] == 37 - T and (np.diff(s) > 0).all()
    assert list(window_starts(10, 1)) == [0]

def test_every_epoch_covered_even_with_stride():
    n = 53
    s = window_starts(n, stride=7)
    cover = np.zeros(n, bool)
    for a in s: cover[a:a + T] = True
    assert cover.all()

def test_aggregate_recovers_constant_epoch_logits():
    n, K = 40, 5
    truth = np.random.RandomState(0).randn(n, K)
    s = window_starts(n, stride=1)
    win = np.stack([truth[a:a + T] for a in s])
    assert np.allclose(aggregate_window_logits(win, s, n), truth, atol=1e-5)

def test_aggregate_averages_overlaps():
    n = 11
    s = np.array([0, 1])
    win = np.zeros((2, T, 1)); win[1] = 2.0
    out = aggregate_window_logits(win, s, n)[:, 0]
    assert out[0] == 0 and out[10] == 2 and np.isclose(out[5], 1.0)
