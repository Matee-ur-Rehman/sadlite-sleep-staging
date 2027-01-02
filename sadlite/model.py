"""Stage 2 pilot-style architecture (assumptions A3, A4). Needs PyTorch.
One conv encoder per signal -> global-average-pooled d-vector; gated sum of the present signals;
bidirectional GRU over a window of epochs; linear head to 5 stages.
Widths were chosen by parameter arithmetic (docs/STAGE2_DESIGN.md) to hit the document's anchors:
26.6K (E), +5.3K (O), +1.5K (M), 33.4K (EOM). Written without a GPU/torch in the sandbox: verify on your machine
with `python -m pytest tests/test_model.py`.
"""
import torch
import torch.nn as nn

D, H, N_CLASSES = 32, 32, 5
SPECS = {  # channels, kernels, strides (last conv is the projection to D, stride 1)
    "E": dict(ch=[12, 32, 32, D], k=[25, 7, 7, 3], s=[6, 4, 4, 1]),
    "O": dict(ch=[6, 16, 24, D], k=[25, 7, 5, 3], s=[6, 4, 4, 1]),
    "M": dict(ch=[12, 8, D], k=[5, 5, 3], s=[2, 2, 1]),
}


class Encoder(nn.Module):
    def __init__(self, ch, k, s):
        super().__init__()
        layers, c = [], 1
        for co, ki, si in zip(ch, k, s):
            layers += [nn.Conv1d(c, co, ki, si, padding=ki // 2), nn.BatchNorm1d(co), nn.ReLU()]
            c = co
        self.net = nn.Sequential(*layers)

    def forward(self, x):            # x: [N, 1, L] -> [N, D]
        return self.net(x).mean(-1)


class SleepNet(nn.Module):
    def __init__(self, signals=("E", "O", "M")):
        super().__init__()
        self.signals = tuple(signals)
        self.enc = nn.ModuleDict({m: Encoder(**SPECS[m]) for m in self.signals})
        # the first signal is the reference (weight 1); every other signal has a learned scalar gate
        self.gate = nn.ModuleDict({m: nn.Linear(D, 1) for m in self.signals[1:]})
        self.gru = nn.GRU(D, H, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * H, N_CLASSES)

    def forward(self, x, return_feat=False):
        """x: dict signal -> [B, T, L] (EEG/EOG L=3000, EMG L=30). Returns logits [B, T, 5];
        with return_feat=True also the GRU output [B, T, 2H] (used for feature distillation)."""
        feats = {}
        for m in self.signals:
            b, t, L = x[m].shape
            feats[m] = self.enc[m](x[m].reshape(b * t, 1, L))
        fused = feats[self.signals[0]]
        for m in self.signals[1:]:
            fused = fused + torch.sigmoid(self.gate[m](feats[m])) * feats[m]
        out, _ = self.gru(fused.reshape(b, t, D))
        logits = self.head(out)
        return (logits, out) if return_feat else logits


def n_params(model):
    return sum(p.numel() for p in model.parameters())
