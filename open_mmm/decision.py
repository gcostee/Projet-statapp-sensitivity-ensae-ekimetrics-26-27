"""Decision analysis: steady-state response and budget allocation."""

from __future__ import annotations

import numpy as np

from .transforms import logistic

__all__ = ["steady_state_response", "optimize_allocation"]


def steady_state_response(spend, beta, lam, x_scale):
    """Weekly sales from a constant weekly spend, once carry-over has built up.

    PyMC-Marketing normalises the geometric adstock (weights sum to one), so a
    constant spend b produces an adstocked pressure of exactly b, whatever the
    retention rate. The response is then beta * logistic(lam * b / x_scale).

    spend : (..., C) weekly spend per channel; beta, lam : (S, C) or (C,), in
    sales units for beta; x_scale : (C,) channel scales of the fitted model.
    Returns the response per channel, broadcast over draws.
    """
    return beta * logistic(lam * np.asarray(spend) / x_scale)


def optimize_allocation(beta, lam, x_scale, budget, upper, weights=None, start=None):
    """Allocate a weekly budget to maximise expected steady-state sales.

    beta, lam : (S, C) posterior draws (or (1, C) for a plug-in value).
    weights : importance weights over draws (sum to 1); uniform by default.
    upper : (C,) per-channel spend cap (we use the largest observed weekly
        spend: the response curve is not identified beyond what was observed).
    Returns the allocation (C,).
    """
    from scipy.optimize import minimize

    beta = np.atleast_2d(beta)
    lam = np.atleast_2d(lam)
    w = np.full(beta.shape[0], 1.0 / beta.shape[0]) if weights is None else np.asarray(weights)
    upper = np.asarray(upper, dtype=float)
    k = lam / x_scale

    def value(b):
        return -float(w @ (beta * logistic(k * b)).sum(axis=1))

    def grad(b):
        e = np.exp(-k * b)
        d = beta * k * 2 * e / (1 + e) ** 2
        return -(w @ d)

    x0 = np.asarray(start, dtype=float) if start is not None else np.minimum(
        np.full(beta.shape[1], budget / beta.shape[1]), upper)
    x0 = x0 * budget / x0.sum()
    res = minimize(value, x0, jac=grad, method="SLSQP",
                   bounds=[(0.0, u) for u in upper],
                   constraints=[{"type": "eq", "fun": lambda b: b.sum() - budget,
                                 "jac": lambda b: np.ones_like(b)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x
