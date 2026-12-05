"""Data-generating process based on the PyMC-Marketing MMM generator recipe."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = ["generator_priors", "simulate_mmm"]


def generator_priors(scale=1.0, dims=None, beta_dims=None):
    """The priors of the data-generating process, expressed on a target scale.

    The recipe of the PyMC-Marketing documentation draws the true parameters
    from these laws. Two changes, both stated in the notebooks: the intercept
    is centred on 5 (the recipe uses 0, which produces negative sales) and the
    noise is HalfNormal(0.5) instead of HalfNormal(3) (with the recipe's noise
    the media signal is barely visible in 156 weeks).

    scale : divide every location/scale parameter by `scale`. The MMM divides
        the target by its maximum before fitting, so the generating prior,
        written in sales units, becomes `generator_priors(scale=s)` in model
        units. Shape parameters (adstock, saturation rate) are unitless.
    dims : extra model dimensions, e.g. ("geo",).
    """
    from pymc_extras.prior import Prior

    dims = tuple(dims or ())
    beta_dims = beta_dims or ("channel", *dims)
    return {
        "intercept": Prior("Normal", mu=5.0 / scale, sigma=1.0 / scale, dims=dims or None),
        "adstock_alpha": Prior("Beta", alpha=1, beta=3, dims="channel"),
        "saturation_lam": Prior("Gamma", alpha=2, beta=1, dims="channel"),
        "saturation_beta": Prior("HalfNormal", sigma=2.0 / scale, dims=beta_dims),
        "gamma_fourier": Prior("Laplace", mu=0, b=0.2 / scale,
                               dims=(*dims, "fourier_mode") if dims else "fourier_mode"),
        "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=0.5 / scale),
                            dims=("date", *dims)),
    }


def _draw_spend(n_weeks, n_channels, rng):
    """Spend paths of the recipe: softplus of a correlated Gaussian process
    with linear trends (LKJ correlation, eta = 3)."""
    import pymc as pm
    import pytensor.tensor as pt

    t = np.arange(n_weeks) / n_weeks
    with pm.Model():
        chol, _, _ = pm.LKJCholeskyCov("L", n=n_channels, eta=3,
                                       sd_dist=pm.Exponential.dist(lam=1 / 3))
        a = pm.Normal("a", 0, 1, shape=n_channels)
        b = pm.Normal("b", 0, 1, shape=n_channels)
        raw = pm.MvNormal("raw", mu=a + b * t[:, None], chol=chol, shape=(n_weeks, n_channels))
        x = pm.Deterministic("x", pt.softplus(raw))
        return pm.draw(x, random_seed=rng)


def simulate_mmm(n_weeks=156, n_channels=4, geos=None, seed=0, l_max=6, n_fourier=2,
                 truth=None, start="2022-01-03", media_start=None, common_spend=False):
    """Simulate weekly sales with PyMC-Marketing's MMM as the true model.

    The recipe (PyMC-Marketing docs, "MMM data generator"): draw spend paths,
    build the MMM on them, fix every parameter at a known value with
    `pymc.do`, and draw sales from the prior predictive. The sales are then
    exactly what the MMM assumes, so a fit of the same MMM is well specified.

    geos : None for one advertiser, or a list of names for a panel (one
        "geo" per advertiser). Spend paths are drawn independently per geo.
    truth : dict of true values to impose instead of drawing them from
        `generator_priors()`. Keys: intercept, adstock_alpha, saturation_lam,
        saturation_beta, gamma_fourier, y_sigma. Shapes: (geo,), (channel,),
        (channel,), (channel[, geo]), ([geo,] fourier_mode), scalar.
    media_start : optional {geo: week index}. Spend is zero before that week,
        as for an advertiser who started media late: its sales then carry
        fewer weeks of information about media effects.
    common_spend : if True, every geo gets the same spend path (before
        `media_start` is applied), so that geos differ only by their
        parameters and by the week their media started.

    Returns (df, truth): `df` has columns date, [geo,] channel spends, y; and
    `truth` holds the true parameters plus the true weekly contribution of
    each channel ("contribution", same layout as the spends), all in sales
    units, and the generator's channel scale ("channel_scale", (channel,), the
    largest spend over all geos and weeks): the true saturation_lam applies to
    spend divided by it. The first weeks are kept: the fitted model sees the same zero
    carry-over at the start as the generator, so nothing is misspecified.
    """
    import pymc as pm
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.multidimensional import MMM

    rng = np.random.default_rng(seed)
    channels = [f"x{i + 1}" for i in range(n_channels)]
    dates = pd.date_range(start, freq="W-MON", periods=n_weeks)
    geo_list = list(geos) if geos is not None else [None]
    frames = []
    shared = _draw_spend(n_weeks, n_channels, rng) if common_spend else None
    for g in geo_list:
        spend = shared.copy() if common_spend else _draw_spend(n_weeks, n_channels, rng)
        if media_start and g in media_start:
            spend[: media_start[g]] = 0.0
        frame = pd.DataFrame(spend, columns=channels)
        frame.insert(0, "date", dates)
        if g is not None:
            frame.insert(1, "geo", g)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    dims = ("geo",) if geos is not None else ()
    n_geo = len(geo_list)

    priors = generator_priors(1.0, dims=dims)
    if truth is None:
        truth = {}
    truth = dict(truth)
    draw = {
        "intercept": lambda: (rng.normal(5.0, 1.0, n_geo) if dims else float(rng.normal(5.0, 1.0))),
        "adstock_alpha": lambda: rng.beta(1, 3, n_channels),
        "saturation_lam": lambda: rng.gamma(2, 1, n_channels),
        "saturation_beta": lambda: np.abs(rng.normal(0, 2.0, (n_channels, n_geo) if dims else n_channels)),
        "gamma_fourier": lambda: rng.laplace(0, 0.2, (n_geo, 2 * n_fourier) if dims else 2 * n_fourier),
        "y_sigma": lambda: float(np.abs(rng.normal(0, 0.5))),
    }
    for key, fn in draw.items():
        truth.setdefault(key, fn())

    gen = MMM(date_column="date", target_column="y", channel_columns=channels,
              dims=dims or None, adstock=GeometricAdstock(l_max=l_max),
              saturation=LogisticSaturation(), yearly_seasonality=n_fourier,
              model_config=priors)
    X = df.drop(columns=[]).copy()
    y_dummy = pd.Series(np.ones(len(df)), name="y")   # target scale = 1: sales units
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen.build_model(X, y_dummy)
        channel_scale_true = np.asarray(gen.get_scales_as_xarray()["channel_scale"], dtype=float)
        gen.add_original_scale_contribution_variable(var=["channel_contribution", "y"])
        fixed = {
            "intercept_contribution": np.asarray(truth["intercept"], dtype=float),
            "adstock_alpha": np.asarray(truth["adstock_alpha"], dtype=float),
            "saturation_lam": np.asarray(truth["saturation_lam"], dtype=float),
            "saturation_beta": np.asarray(truth["saturation_beta"], dtype=float),
            "gamma_fourier": np.asarray(truth["gamma_fourier"], dtype=float),
            "y_sigma": np.asarray(truth["y_sigma"], dtype=float),
        }
        model = pm.do(gen.model, fixed)
        with model:
            prior = pm.sample_prior_predictive(
                draws=1, var_names=["y_original_scale", "channel_contribution_original_scale"],
                random_seed=rng)
    y = prior.prior["y_original_scale"].isel(chain=0, draw=0)
    contrib = prior.prior["channel_contribution_original_scale"].isel(chain=0, draw=0)
    if dims:
        y_frame = y.to_dataframe(name="y").reset_index()[["date", "geo", "y"]]
        df = df.merge(y_frame, on=["date", "geo"], how="left")
        c = contrib.transpose("date", "geo", "channel").to_numpy()
        truth["contribution"] = {g: pd.DataFrame(c[:, k, :], columns=channels, index=dates)
                                 for k, g in enumerate(geo_list)}
    else:
        df["y"] = y.to_numpy()
        truth["contribution"] = pd.DataFrame(contrib.transpose("date", "channel").to_numpy(),
                                             columns=channels, index=dates)
    truth["channels"] = channels
    truth["channel_scale"] = channel_scale_true      # spend divided by this enters lam (generator units)
    truth["l_max"] = l_max
    truth["n_fourier"] = n_fourier
    return df, truth
