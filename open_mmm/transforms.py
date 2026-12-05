"""Media transformations in NumPy matching PyMC-Marketing's definitions."""

from __future__ import annotations

import numpy as np

__all__ = ["logistic", "geometric_adstock", "channel_contributions"]


def logistic(x):
    """PyMC-Marketing's logistic saturation without its beta: (1 - e^-x)/(1 + e^-x)."""
    return (1.0 - np.exp(-x)) / (1.0 + np.exp(-x))


def geometric_adstock(x, alpha, l_max=6):
    """PyMC-Marketing's normalised geometric adstock.

    adstock_t = sum_{l < l_max} w_l x_{t-l}, with w_l = alpha^l / sum_k alpha^k:
    the weights sum to one, so the adstock redistributes spend over time
    without creating any. Spend before the first week counts as zero.

    x : (T, C) spend; alpha : (C,) or (S, C). Returns (T, C) or (S, T, C).
    """
    x = np.asarray(x, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    lags = np.arange(l_max)
    w = alpha[..., None] ** lags                       # (..., C, L)
    w = w / w.sum(axis=-1, keepdims=True)
    out = np.zeros(alpha.shape[:-1] + x.shape)
    for lag in lags:
        shifted = np.zeros_like(x)
        shifted[lag:] = x[: len(x) - lag]
        out = out + w[..., lag][..., None, :] * shifted
    return out


def channel_contributions(x, beta, alpha, lam, x_scale, l_max=6):
    """Weekly contribution of each channel, in the units of beta.

    contribution = beta * logistic(lam * adstock(x / x_scale)): adstock first,
    then saturation, as in PyMC-Marketing's default (adstock_first=True).
    Shapes: x (T, C); beta, alpha, lam (C,) or (S, C).
    """
    z = geometric_adstock(np.asarray(x) / x_scale, alpha, l_max)
    beta = np.asarray(beta)[..., None, :]
    lam = np.asarray(lam)[..., None, :]
    return beta * logistic(lam * z)
