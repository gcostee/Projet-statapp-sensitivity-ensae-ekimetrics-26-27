"""Open data loaders for Meridian sample datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Point to ../open_data relative to the package root (matching original open_mmm.py).
OPEN_DATA = Path(__file__).resolve().parent.parent.parent / "open_data"

MERIDIAN_CHANNELS = [f"Channel{i}" for i in range(5)]

__all__ = ["OPEN_DATA", "MERIDIAN_CHANNELS", "load_meridian_national", "load_meridian_geo"]


def load_meridian_national():
    """Google Meridian's simulated national sample (156 weeks, 5 channels).

    Returns a frame with date, Channel0..4 (spend), y (revenue =
    conversions x revenue per conversion) and the three controls.
    """
    raw = pd.read_csv(OPEN_DATA / "meridian_national_all_channels.csv")
    df = pd.DataFrame({"date": pd.to_datetime(raw["time"])})
    for c in MERIDIAN_CHANNELS:
        df[c] = raw[f"{c}_spend"].to_numpy()
    for c in ["competitor_sales_control", "sentiment_score_control", "Promo"]:
        df[c] = raw[c].to_numpy()
    df["y"] = (raw["conversions"] * raw["revenue_per_conversion"]).to_numpy()
    return df


def load_meridian_geo():
    """Google Meridian's simulated geo sample (40 geos x 156 weeks, 5 channels).

    Same columns as `load_meridian_national`, plus geo and population.
    """
    raw = pd.read_csv(OPEN_DATA / "meridian_geo_all_channels.csv", index_col=0)
    df = pd.DataFrame({"date": pd.to_datetime(raw["time"]), "geo": raw["geo"]})
    for c in MERIDIAN_CHANNELS:
        df[c] = raw[f"{c}_spend"].to_numpy()
    for c in ["competitor_sales_control", "sentiment_score_control", "Promo", "population"]:
        df[c] = raw[c].to_numpy()
    df["y"] = (raw["conversions"] * raw["revenue_per_conversion"]).to_numpy()
    return df
