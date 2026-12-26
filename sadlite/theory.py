"""Small helpers that turn the document's formulas into code, used to sanity-check designs.

All counts follow the document: GRU with separate input/recurrent biases (PyTorch convention).
"""
import math
import numpy as np


def conv_out_len(L_in, k, s=1, p=0):
    return (L_in + 2 * p - k) // s + 1                      # Prop. 7.2


def conv_params(c_in, c_out, k, bias=True):
    return k * c_in * c_out + (c_out if bias else 0)         # Prop. 7.3


def dwsep_conv_params(c_in, c_out, k, bias=True):
    """Depthwise (k per input channel) + pointwise (c_in*c_out) convolution."""
    return k * c_in + c_in * c_out + (c_in + c_out if bias else 0)


def bn_params(c):
    return 2 * c


def receptive_field(layers):
    """layers = [(k, s), ...]. R_l = R_{l-1} + (k_l - 1) * J_{l-1}, J_l = J_{l-1} * s_l (Prop. 7.4)."""
    R, J = 1, 1
    for k, s in layers:
        R += (k - 1) * J
        J *= s
    return R


def gru_params(d, H, bidirectional=False):
    n = 3 * H * (d + H + 2)                                  # Prop. 8.2
    return 2 * n if bidirectional else n


def linear_params(n_in, n_out, bias=True):
    return n_in * n_out + (n_out if bias else 0)


def subset_row_params(d, H, r, D=1):
    """FiLM (2d) + rank-r update of the GRU input matrices in D directions (eq. 28)."""
    return 2 * d + D * r * (3 * H + d)


def storage_bytes(n_params, bits=32):
    return n_params * bits / 8


def distillation_bound(teacher_acc, p_small_margin, mean_kl, gamma):
    """Right-hand side of Theorem 14.7 (eq. 33): lower bound on the student's accuracy.
    Use it to REPORT how loose the bound is on real numbers; it is not a design tool."""
    penalty = (2.0 / gamma) * math.sqrt(0.5 * mean_kl)
    return teacher_acc - p_small_margin - penalty, penalty
