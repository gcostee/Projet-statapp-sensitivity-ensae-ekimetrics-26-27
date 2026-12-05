"""PyMC-Marketing MMM model construction, fitting, and posterior helpers."""

from __future__ import annotations

import time
import warnings

import numpy as np

__all__ = ["make_mmm", "fit_mmm", "target_scale", "channel_scale", "draws"]


def make_mmm(df, channels, model_config=None, dims=None, l_max=6, n_fourier=2,
             control_columns=None, sampler="numpyro"):
    """A PyMC-Marketing MMM (multidimensional API), built but not fitted."""
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.multidimensional import MMM

    return MMM(date_column="date", target_column="y", channel_columns=list(channels),
               dims=tuple(dims) if dims else None, adstock=GeometricAdstock(l_max=l_max),
               saturation=LogisticSaturation(), yearly_seasonality=n_fourier,
               control_columns=control_columns, model_config=model_config,
               sampler_config={"nuts_sampler": sampler})


def fit_mmm(mmm, df, draws=1000, tune=1000, chains=4, target_accept=0.95, seed=0, progressbar=True):
    """Fit and time an MMM; returns the fitted model and the run time in seconds.

    The PyMC NUTS sampler is used.
    """
    X = df.drop(columns=["y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.time()
        mmm.fit(X, df["y"], draws=draws, tune=tune, chains=chains,
                target_accept=target_accept, random_seed=seed, progressbar=progressbar)
    return mmm, time.time() - t0


def target_scale(mmm):
    """Divide sales by this to get model units (the MMM's MaxAbs scaling)."""
    return float(mmm.get_scales_as_xarray()["target_scale"])


def channel_scale(mmm):
    """Divide spend by this (per channel) to get model units."""
    return np.asarray(mmm.get_scales_as_xarray()["channel_scale"], dtype=float)


def draws(idata, name):
    """Posterior draws with chains stacked: array of shape (S, ...)."""
    return (idata.posterior[name].stack(sample=("chain", "draw"))
            .transpose("sample", ...).to_numpy())
