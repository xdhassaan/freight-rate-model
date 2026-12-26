"""Things to beat: a lookup table, and LightGBM used the usual way."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import clean_inputs
from .model import BAD_PRICE_FACTOR, START, days_to_quarter_end, find_market_steps


class MedianLookup:
    """Median rate per mile for the equipment type and distance band, times miles."""

    bands = [0, 150, 250, 400, 600, 900, 1300, 1900, 1e9]

    def _key(self, df):
        return pd.MultiIndex.from_arrays(
            [df["equipment"], pd.cut(df["distance"], self.bands, labels=False)]
        )

    def fit(self, df):
        per_mile = pd.Series((df["posted_rate"] / df["distance"]).to_numpy(), index=self._key(df))
        self.table_ = per_mile.groupby(level=[0, 1]).median()
        return self

    def predict(self, df):
        return self.table_.reindex(self._key(df)).to_numpy() * df["distance"].to_numpy()


class LightGBM:
    """Raw columns plus calendar features, target log(rate per mile), MAE objective."""

    def __init__(self, use_quote):
        self.use_quote = use_quote

    def _features(self, df):
        X = df[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                "distance", "weight", "market_index"]].copy()
        X["weight"] = X["weight"].abs()
        X["equipment"] = df["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
        X["weekday"] = df["date"].dt.dayofweek
        X["month"] = df["date"].dt.month
        X["day_of_year"] = df["date"].dt.dayofyear
        if self.use_quote:
            X["quote_signal"] = df["quote_signal"]
        return X

    def fit(self, df):
        per_mile = df["posted_rate"] / df["distance"]
        band = pd.cut(df["distance"], MedianLookup.bands, labels=False)
        usual = per_mile.groupby([df["equipment"], band]).transform("median")
        ok = np.abs(np.log(per_mile / usual)) < np.log(BAD_PRICE_FACTOR * 1.3)
        self.model_ = lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=40,
            objective="l1", random_state=0, n_jobs=2, verbose=-1,
        ).fit(self._features(df[ok]), np.log(per_mile[ok]))
        return self

    def predict(self, df):
        return np.exp(self.model_.predict(self._features(df))) * df["distance"].to_numpy()


class LightGBMTimeFeatures(LightGBM):
    """LightGBM handed the time features from the final model, to keep the comparison fair."""

    def __init__(self):
        super().__init__(use_quote=False)

    def _features(self, df):
        X = super()._features(df).drop(columns=["month", "day_of_year"])
        X["days_to_quarter_end"] = days_to_quarter_end(df["date"])
        X["days_since_start"] = (df["date"] - START).dt.days
        X["market_steps_so_far"] = sum((df["date"] >= day).astype(int) for day in self.step_dates_)
        return X

    def fit(self, df):
        clean, _ = clean_inputs(df, typical_weight=0)
        self.step_dates_ = find_market_steps(clean.groupby("date")["market_index"].mean())
        return super().fit(df)
