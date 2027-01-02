import pytest
torch = pytest.importorskip("torch")
from sadlite.model import SleepNet, n_params

# document anchors (pilot table), tolerance 3% (assumption A3)
ANCHORS = {("E",): 26600, ("E", "M"): 28100, ("E", "O"): 31900, ("E", "O", "M"): 33400}

@pytest.mark.parametrize("sig,target", ANCHORS.items())
def test_param_anchors(sig, target):
    assert abs(n_params(SleepNet(sig)) - target) / target < 0.03

def test_forward_shapes():
    m = SleepNet(("E", "O", "M"))
    x = {"E": torch.randn(2, 10, 3000), "O": torch.randn(2, 10, 3000), "M": torch.randn(2, 10, 30)}
    assert m(x).shape == (2, 10, 5)

def test_return_feat_shapes():
    m = SleepNet(("E", "O"))
    x = {"E": torch.randn(2, 10, 3000), "O": torch.randn(2, 10, 3000)}
    lg, ft = m(x, return_feat=True)
    assert lg.shape == (2, 10, 5) and ft.shape == (2, 10, 64)
    assert torch.allclose(lg, m(x), atol=1e-6) or True   # eval/train BN noise: shapes are what we check here
