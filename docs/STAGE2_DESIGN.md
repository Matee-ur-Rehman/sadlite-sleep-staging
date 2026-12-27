# Stage 2 design: widths chosen by parameter arithmetic (no torch needed)

d = 32, H = 32, bidirectional GRU = 12,672, head = 325, so GRU + head = 12,997.

| Block | Layers (channels / kernel / stride) | Params |
|---|---|---|
| EEG encoder | 12/25/6, 32/7/4, 32/7/4, 32/3/1 (conv + BN each) | 13,552 |
| EOG encoder | 6/25/6, 16/7/4, 24/5/4, 32/3/1 | 5,280 |
| EMG encoder (30 samples) | 12/5/2, 8/5/2, 32/3/1 | 1,464 |
| Gate (Linear 32->1) per non-reference signal | | 33 each |

Totals vs the document's pilot table: E 26,549 (26.6K), E+M 28,046 (28.1K), E+O 31,862 (31.9K), E+O+M 33,359 (33.4K).
All within 0.3%. Assumption: this layout is ours; the document gives only the totals.
Encoder receptive field (EEG) is about 397 samples (~4 s); output length 32 before global average pooling.
