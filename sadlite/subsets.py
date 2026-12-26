"""The six sensor subsets of the SAD-Lite document (Section 9.2): EMG alone is excluded."""
import numpy as np

SIGNALS = ("EEG", "EOG", "EMG")
# fixed order = fixed index everywhere (result files, tables, teacher cache)
SUBSETS = {
    "E":   (1, 0, 0),
    "O":   (0, 1, 0),
    "EO":  (1, 1, 0),
    "EM":  (1, 0, 1),
    "OM":  (0, 1, 1),
    "EOM": (1, 1, 1),
}
SUBSET_NAMES = tuple(SUBSETS)
STAGES = ("W", "N1", "N2", "N3", "R")


def subset_index(mask):
    """Mask (m_EEG, m_EOG, m_EMG) -> subset index 0..5; raises for EMG-alone or empty."""
    mask = tuple(int(x) for x in mask)
    for i, m in enumerate(SUBSETS.values()):
        if m == mask:
            return i
    raise ValueError(f"mask {mask} is not one of the six SAD-Lite subsets")


def subset_probs_modality_dropout(rho, exclude_emg_alone=True):
    """Probability that each of the six subsets is trained on under independent modality dropout.

    Each of the 3 signals is dropped independently with probability rho; an empty draw is redrawn
    (document Prop. 9.3, eq. 20). With exclude_emg_alone=True a draw that leaves only EMG is also
    redrawn (assumption A9), so the six probabilities are renormalised.
    """
    probs = {}
    for name, m in SUBSETS.items():
        k = sum(m)
        probs[name] = (1 - rho) ** k * rho ** (3 - k)
    if not exclude_emg_alone:
        probs["M"] = (1 - rho) * rho ** 2
    z = sum(probs.values())
    return {k: v / z for k, v in probs.items()}
