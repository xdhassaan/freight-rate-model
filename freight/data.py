"""Loading and cleaning. Every fix is counted so the report can say what changed."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def straight_line_miles(df):
    lat1, lon1 = np.radians(df["pickup_lat"]), np.radians(df["pickup_lon"])
    lat2, lon2 = np.radians(df["delivery_lat"]), np.radians(df["delivery_lon"])
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 3959 * np.arcsin(np.sqrt(h))


def clean_inputs(df, typical_weight):
    """Fix weight and market_index. Returns (clean copy, counts of what was fixed).

    typical_weight has to come from training rows only.
    """
    out = df.copy()
    log = {}

    # A load can't weigh -30,000 lb. With the sign removed these rows are priced
    # exactly like normal ones, so it is a sign error and not a bad row.
    negative = out["weight"] < 0
    log["negative_weight"] = int(negative.sum())
    out["weight"] = out["weight"].abs()

    missing = out["weight"].isna()
    log["missing_weight"] = int(missing.sum())
    out["weight"] = out["weight"].fillna(typical_weight)

    # The index is a daily series with a little noise per row, so the same day's
    # average is a much better guess than an overall average.
    missing = out["market_index"].isna()
    log["missing_market_index"] = int(missing.sum())
    by_day = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(by_day)

    # distance is left alone on purpose. The extreme distance / straight-line ratios
    # are very short trips sitting on a 70 mile minimum.
    return out, log


def typical_weight(df):
    return float(df["weight"].abs().median())
