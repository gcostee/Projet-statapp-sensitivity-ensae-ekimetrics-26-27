"""Google Meridian MMM engine wrappers and ROI prior helpers."""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MERIDIAN_MEDIA_PARAMETERS = ("roi_m", "beta_m", "beta_gm", "eta_m", "alpha_m", "ec_m", "slope_m")

__all__ = [
    "MERIDIAN_MEDIA_PARAMETERS",
    "meridian_input_data",
    "lognormal_roi_prior",
    "fit_meridian",
    "meridian_roi_by_geo",
]


def _meridian():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from meridian import backend
        from meridian.analysis import analyzer
        from meridian.data import data_frame_input_data_builder as dfb
        from meridian.model import model, prior_distribution, spec
    return backend, analyzer, dfb, model, prior_distribution, spec


def meridian_input_data(df, channels, geo_col=None, control_cols=None):
    """Meridian `InputData` from a weekly frame (spend doubles as media)."""
    _, _, dfb, _, _, _ = _meridian()
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    builder = dfb.DataFrameInputDataBuilder(kpi_type="revenue")
    builder = builder.with_kpi(frame, kpi_col="y", time_col="date", geo_col=geo_col)
    builder = builder.with_media(frame, media_cols=list(channels),
                                 media_spend_cols=list(channels),
                                 media_channels=list(channels), time_col="date",
                                 geo_col=geo_col)
    if control_cols:
        builder = builder.with_controls(frame, control_cols=list(control_cols),
                                        time_col="date", geo_col=geo_col)
    if geo_col is not None:
        pop = frame.groupby(geo_col, observed=True).size().rename("population").reset_index()
        pop["population"] = 1.0
        builder = builder.with_population(pop, population_col="population", geo_col=geo_col)
    return builder.build()


def lognormal_roi_prior(mean_roi, relative_sd):
    """LogNormal prior on ROI with the requested mean and relative sd (exact moments)."""
    backend, *_ = _meridian()
    mean_roi = np.asarray(mean_roi, dtype=np.float64)
    s2 = np.log1p(np.asarray(relative_sd, dtype=np.float64) ** 2)
    mu = np.log(mean_roi) - s2 / 2
    return backend.tfd.LogNormal(mu, np.broadcast_to(np.sqrt(s2), mu.shape).astype(np.float64),
                                 name="roi_m")


def fit_meridian(input_data, roi_prior=None, max_lag=8, knots=1, n_chains=2, n_adapt=500,
                 n_burnin=200, n_keep=500, seed=0):
    """Fit Meridian (ROI-parameterised priors) and return what the kits compare.

    knots=1 gives a constant baseline: seasonality enters as Fourier controls,
    as in the PyMC-Marketing model, so both engines see the same structure.

    Returns a dict: model, roi_prior and roi_posterior draws (S, C), R-hat
    maximum over all parameters and over media parameters only, divergences,
    run time.
    """
    _, analyzer, _, model, prior_distribution, spec = _meridian()
    prior = (prior_distribution.PriorDistribution(roi_m=roi_prior)
             if roi_prior is not None else prior_distribution.PriorDistribution())
    model_spec = spec.ModelSpec(prior=prior, media_prior_type="roi", max_lag=max_lag,
                                knots=knots)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mer = model.Meridian(input_data=input_data, model_spec=model_spec)
        t0 = time.time()
        mer.sample_prior(500, seed=seed)
        mer.sample_posterior(n_chains=n_chains, n_adapt=n_adapt, n_burnin=n_burnin,
                             n_keep=n_keep, seed=seed)
        seconds = time.time() - t0
        rhat = {k: float(np.nanmax(np.asarray(v)))
                for k, v in analyzer.Analyzer(mer).get_rhat().items()
                if np.size(v) and np.isfinite(np.asarray(v, dtype=float)).any()}
    idata = mer.inference_data
    n_ch = idata.posterior["roi_m"].shape[-1]
    media = [k for k in MERIDIAN_MEDIA_PARAMETERS if k in rhat]
    return {
        "model": mer,
        "roi_prior": idata.prior["roi_m"].to_numpy().reshape(-1, n_ch),
        "roi_posterior": idata.posterior["roi_m"].to_numpy().reshape(-1, n_ch),
        "rhat_max": max(rhat.values()) if rhat else float("nan"),
        "rhat_media_max": max(rhat[k] for k in media) if media else float("nan"),
        "divergences": int(np.asarray(idata.sample_stats["diverging"]).sum())
        if "diverging" in idata.sample_stats else None,
        "seconds": seconds,
    }


def meridian_roi_by_geo(fit):
    """ROI per draw, geo and channel: (S, G, C). The spread across geos is what a
    prior for a new geo needs."""
    _, analyzer, *_ = _meridian()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        roi = np.asarray(analyzer.Analyzer(fit["model"]).roi(use_posterior=True,
                                                             aggregate_geos=False))
    return roi.reshape(-1, roi.shape[-2], roi.shape[-1])
