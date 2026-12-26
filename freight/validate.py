"""Validation. Three questions, three tests:

1. Can it price months it has never seen?      -> train to a cutoff, test the next months
2. Does it survive quote_signal turning to noise? -> August, when that already happened
3. Can it price cities it has never seen?      -> hold whole cities out
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .baselines import LightGBM, LightGBMTimeFeatures, MedianLookup
from .model import RateModel

# The real task is: data up to the end of a quarter's first month, predict its other
# two months. The first two rows below copy that shape exactly.
FORWARD = {
    "May-Jun": ("2025-05-01", "2025-07-01"),
    "Aug-Sep": ("2025-08-01", "2025-10-01"),
    "Aug only": ("2025-08-01", "2025-09-01"),
    "Oct (new market step)": ("2025-10-01", "2025-11-01"),
}
MODELS = {
    "Median lookup": MedianLookup,
    "LightGBM with quote_signal": lambda: LightGBM(use_quote=True),
    "LightGBM without quote_signal": lambda: LightGBM(use_quote=False),
    "LightGBM with my time features": LightGBMTimeFeatures,
    "Final model": RateModel,
}
ABLATIONS = {
    "Final model": {},
    "without quarter-end surge": {"quarter_end": False},
    "without market steps": {"steps": False},
    "without trend": {"trend": False},
    "without lane premium": {"lanes": False},
}


def score(test, predicted, good):
    """MAE on every row, plus MAE / MAPE / bias on rows whose price isn't corrupted."""
    error = np.abs(test["posted_rate"].to_numpy() - predicted)
    actual = test["posted_rate"].to_numpy()
    ok = good.loc[test.index].to_numpy()
    return {
        "mae_all": error.mean(),
        "mae_clean": error[ok].mean(),
        "mape_clean": 100 * (error / actual)[ok].mean(),
        "bias_clean": 100 * (predicted / actual - 1)[ok].mean(),
    }


def forward(df, good, models=MODELS):
    rows = []
    for window, (start, end) in FORWARD.items():
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]
        for name, make in models.items():
            rows.append({"test": window, "model": name, "loads": len(test),
                         **score(test, make().fit(train).predict(test), good)})
    return pd.DataFrame(rows)


def random_split(df, good):
    """What most people would report. Only here to show how misleading it is."""
    train, test = train_test_split(df, test_size=0.2, random_state=0)
    return pd.DataFrame(
        [{"test": "Random 80/20", "model": name, "loads": len(test),
          **score(test, make().fit(train).predict(test), good)} for name, make in MODELS.items()]
    )


def unseen_cities(df, good, groups=8, seed=0):
    """Eight cities at a time, the same number that are new in validation.csv."""
    cities = np.random.RandomState(seed).permutation(sorted(set(df["pickup"]) | set(df["delivery"])))
    rows = []
    for held_out in np.array_split(cities, groups):
        touches = df["pickup"].isin(held_out) | df["delivery"].isin(held_out)
        for name, make in MODELS.items():
            test = df[touches]
            rows.append({"test": "Unseen cities", "model": name, "loads": len(test),
                         **score(test, make().fit(df[~touches]).predict(test), good)})
    out = pd.DataFrame(rows)
    return out.groupby(["test", "model"], sort=False).mean(numeric_only=True).reset_index()


def ablation(df, good):
    models = {name: (lambda kw=kw: RateModel(**kw)) for name, kw in ABLATIONS.items()}
    out = forward(df, good, models)
    return out[out["test"].isin(["May-Jun", "Aug-Sep"])]


def by_segment(df, good):
    """Where the errors sit, on the two windows that match the real task."""
    parts = []
    for window in ("May-Jun", "Aug-Sep"):
        start, end = FORWARD[window]
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)].copy()
        test["predicted"] = RateModel().fit(train).predict(test)
        parts.append(test[good.loc[test.index]])
    t = pd.concat(parts)
    t["error"] = (t["posted_rate"] - t["predicted"]).abs()
    t["pct"] = 100 * t["error"] / t["posted_rate"]
    t["distance_band"] = pd.cut(t["distance"], [0, 250, 500, 1000, 2000, 4000]).astype(str)
    t["weight_known"] = np.where(t["weight"].isna(), "missing", "present")
    rows = []
    for column in ("equipment", "distance_band", "weight_known"):
        for value, g in t.groupby(column):
            rows.append({"segment": column, "value": value, "loads": len(g),
                         "mae": g["error"].mean(), "mape": g["pct"].mean()})
    return pd.DataFrame(rows)
