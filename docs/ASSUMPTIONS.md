# Assumptions register (frozen 2026-12-24, v1)

The supervisor's document (SAD-Lite, 22 Dec 2026) is the only specification. The pilot code, report and
configuration are NOT available, so nothing below is an exact reproduction. Each row says what is missing,
what we assume, why, and how it can be revisited. Both members use these defaults. A member who deviates
must add a row to `docs/DEVIATIONS_<member>.md`. Pilot numbers are never presented as our results.

| ID | Missing detail | Assumption | Justification | Revisit |
|----|----------------|------------|---------------|---------|
| A1 | Which EEG channel(s) | One EEG channel, Fpz-Cz, 100 Hz | Doc speaks of "EEG" as one signal in a 26.6K model; Fpz-Cz is the most common single channel in lightweight staging papers | If the 26.6K anchor (A3) cannot be met, try Fpz-Cz + Pz-Oz as 2 input channels |
| A2 | EOG / EMG form | Horizontal EOG, 100 Hz. EMG = the 1 Hz envelope, 30 samples per epoch, own small encoder | Doc Sec. 2.1, 2.6: Sleep-EDF stores EMG only as a 1 Hz envelope | EMG conclusions only from a real-EMG cohort (ISRUC), later |
| A3 | Layer widths | Size anchors from the pilot table: EEG branch + GRU + head = 26.6K; EOG encoder adds 5.3K; EMG encoder adds 1.5K; gate adds about 0; all three = 33.4K. Choose widths so each total is within +-3% | Differences in the table: 31.9K-26.6K = 5.3K; 28.1K-26.6K = 1.5K; 26.6+5.3+1.5 = 33.4K | Report our exact counts next to the doc's |
| A4 | Encoder design | Per signal: 3-4 strided 1-D conv layers (BN, ReLU) then global average pooling to a d-vector; GRU 10-epoch window, bidirectional; start d = 32, H = 32, tune to A3 | Doc Sec. 7.5 sizes a similar encoder; Sec. 8.2 states conv encoder + gate + BiGRU | Any change recorded in the config file |
| A5 | Preprocessing | EEG, EOG: zero-phase band-pass 0.3-45 Hz; all three signals z-scored per recording and per channel (doc eq. 6) | Doc Sec. 2.7 gives the z-score; the band is the common choice in the Sleep-EDF literature | Ablate only if time |
| A6 | Labels | R&K S3 and S4 merged into N3; MOVEMENT and UNKNOWN epochs dropped (doc Sec. 1.3); 0..4 = W,N1,N2,N3,R | Doc Sec. 1.3 | - |
| A7 | Trimming convention | Keep epochs from 30 min before the first non-wake epoch to 30 min after the last non-wake epoch, in train, validation and test | Doc Sec. 5.5 calls in-bed plus 30 min the usual convention; Sleep-EDF has no lights-off marker | Stage 1 counts epochs under both trimmed and untrimmed rules; the doc's 195,469 scored epochs tells us which one the pilot used |
| A8 | Windowing | Sequences of 10 epochs; loss on all 10 positions; inference by stride-1 windows, logits averaged over every window containing an epoch | Doc Sec. 3.1, 8.2: windows of 10 epochs, bidirectional | Causal variant only if asked |
| A9 | Modality-dropout baseline | Each signal dropped independently with probability 0.3; redraw if empty or if only EMG is left; a dropped signal's input is zeroed after normalisation; the gate is not mask-aware | Doc gives 0.3 only as an illustration; the pilot rate is unknown; doc Sec. 9.3 describes the flat-line input | Try 0.2 and 0.5 on validation subjects if time |
| A10 | Dedicated models | One model per subset using only that subset's encoders (this reproduces the pilot's parameter counts) | Doc Sec. 9.5, 10.6 | - |
| A11 | Optimiser | Adam, lr 1e-3, batch 64 windows, max 40 epochs, early stopping on validation macro-F1 (patience 8); unweighted cross-entropy | Standard; pilot settings unknown. Doc Sec. 3.6 says class weights must be chosen on validation | One validation check of class weights on a single fold |
| A12 | Folds | 10 subject-wise folds from `configs/folds.json` (seed 0); test = group f, validation = group f+1, train = the rest | Doc Sec. 5.6 asks for fixed validation subjects shared by all models | Fixed for both members |
| A13 | Seeds | Seeds 0, 1, 2 in the 30-day scope; 0-4 for the final paper | Compute budget (see roadmap) | Extend to 5 when time allows |
| A14 | SAD-Lite hyper-parameters | T = 2, lambda = 0.5, mu = 0.1 (doc Sec. 13.2); FiLM gamma = 1, beta = 0 at start; low-rank B = 0 at start, A random; rank 2 | Doc | Tune on validation subjects only |
| A15 | Which GRU directions get the low-rank update | Forward direction only (D = 1) | Doc Sec. 12.4: "about 0.4K per subset" matches D = 1 | D = 2 as an ablation |
| A16 | Subset weighting w_s | Uniform | Doc Sec. 13.2 warns uncertainty weighting may starve the hardest subset and lists uniform as a baseline | Uncertainty weighting and PCGrad as ablations |
| A17 | Which features are distilled | Student GRU output (2H) projected by a training-only linear map to the teacher's GRU output (2H) | Doc: student "fused feature" vs teacher "penultimate feature" are different layers; matching same-stage features is the consistent reading | Doc-literal reading (pre-GRU fused feature) as an ablation |
| A18 | Teacher inputs | Teachers are frozen after training; their logits at T = 1 are cached for every training window; student seed s uses teacher seed s | Doc Step A: same training subjects, checkpoint on validation | - |
| A19 | Within-night outages | Stretch goal after the constant-subset experiments. Per training night, per signal: Poisson(1) outage blocks of 10-120 epochs (5-60 min); per-epoch teacher target taken from the teacher of the epoch's subset; no feature distillation in outage passes | Doc Sec. 13.2 gives only the 5-60 min range | Needs the protocol decision in roadmap Sec. 2 row 5 |
| A20 | Mask at test time | The true mask (oracle). The rule-based detector is evaluated separately, if at all | Doc Sec. 13.1 detector thresholds are not given | - |
| A21 | Calibration data | One temperature per subset and one conformal threshold per subset, both fitted on the fold's validation subjects (same epochs); alpha = 0.1; coverage checked on test subjects | Doc Sec. 11, Remark 11.4 | Split validation subjects in two halves if coverage is optimistic |
| A22 | Parameter accounting | Report (i) base model, (ii) base + subset table + absent tokens, (iii) deployed per-subset size; the "within 2%" criterion is reported both ways | Roadmap Sec. 2 row 1: six rows cost 8% of 33.4K | Supervisor cannot be asked: state both numbers |
| A23 | ISRUC and capacity sweep | Outside the 30-day scope | Compute and time | Next phase |
| A24 | Epoch-count check | Stage 1 must report epochs and recordings: doc says 153 recordings, 195,469 scored epochs | Doc Sec. 5.2 | Differences must be explained in the log |
