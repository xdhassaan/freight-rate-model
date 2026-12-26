"""The pricing model: a linear regression on log(rate per mile).

    log(rate per mile) = distance curve + weight curve + equipment
                       + location(pickup) + location(delivery)
                       + market index + trend + market steps
                       + quarter-end surge (its own size per equipment type)
                       + lane premium (pickup -> delivery, shrunk towards zero)

quote_signal is not used. See the report for why.
"""
import numpy as np
import pandas as pd

from .data import clean_inputs, typical_weight

DISTANCE_KNOTS = [90, 120, 160, 220, 300, 400, 550, 750, 1000, 1400, 2000]
WEIGHT_KNOTS = [15_000, 20_000, 25_000, 30_000, 35_000, 40_000, 44_000]
QUARTER_END_KNOTS = [45, 30, 20, 10, 5]  # days left in the quarter
START = pd.Timestamp("2025-01-01")

# Corrupted prices are off by a factor of 2.2 or more, normal ones by a few percent.
# Nothing sits in between, so any cut from about 1.15x to 2x picks the same rows.
BAD_PRICE_FACTOR = 1.5


def hinges(x, knots):
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.clip(x - k, 0, None) for k in knots])


def location_terms(lat, lon, degree):
    """Smooth surface over the map, so cities we never trained on still get a value."""
    u = (np.asarray(lat, dtype=float) - 35) / 8
    v = (np.asarray(lon, dtype=float) + 95) / 26
    return np.column_stack(
        [u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i) if i + j]
    )


def days_to_quarter_end(dates):
    end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return (end - dates).dt.days.to_numpy()


def find_market_steps(daily_index, jump=0.08):
    """Dates where the index jumps compared with the same weekday a week earlier.

    Comparing with a week earlier cancels the strong weekday cycle. Prices are not used.
    """
    daily_index = daily_index.sort_index().asfreq("D").interpolate()
    big = (daily_index - daily_index.shift(7)).abs() > jump
    starts = []
    for day in big.index[big]:
        if not starts or (day - starts[-1]).days > 7:
            starts.append(day)
    return starts


def lane_key(df):
    return pd.MultiIndex.from_arrays([df["pickup"], df["delivery"]])


def shrunk_lane_premium(residuals, lanes):
    """Average leftover per lane, pulled towards zero when a lane has few loads.

    The amount of pull is not tuned. It comes from comparing how much loads differ
    within a lane (noise) with how much lanes differ from each other (signal).
    """
    stats = pd.Series(residuals, index=lanes).groupby(level=[0, 1]).agg(["mean", "var", "size"])
    many = stats[stats["size"] > 1]
    noise = np.average(many["var"], weights=many["size"] - 1)
    signal = np.average(many["mean"] ** 2 - noise / many["size"], weights=many["size"])
    if signal <= 0:
        return stats["mean"] * 0.0, noise, 0.0
    premium = stats["mean"] * stats["size"] / (stats["size"] + noise / signal)
    return premium, noise, signal


class RateModel:
    def __init__(self, degree=4, quarter_end=True, steps=True, trend=True, lanes=True):
        self.degree = degree
        self.lanes = lanes
        self.quarter_end = quarter_end
        self.steps = steps
        self.trend = trend

    def _design(self, df):
        reefer = (df["equipment"] == "Reefer").to_numpy(float)
        flatbed = (df["equipment"] == "Flatbed").to_numpy(float)
        log_miles = np.log(df["distance"].to_numpy(float))
        tons = df["weight"].to_numpy(float) / 10_000

        parts = [
            np.ones(len(df)),
            log_miles,
            hinges(log_miles, np.log(DISTANCE_KNOTS)),
            tons,
            hinges(tons, np.array(WEIGHT_KNOTS) / 10_000),
            reefer,
            flatbed,
            # one shared surface: a city is worth the same at either end of the trip
            location_terms(df["pickup_lat"], df["pickup_lon"], self.degree)
            + location_terms(df["delivery_lat"], df["delivery_lon"], self.degree),
            df["market_index"].to_numpy(float),
        ]
        self.index_position_ = sum(1 if p.ndim == 1 else p.shape[1] for p in parts) - 1
        if self.trend:
            parts.append((df["date"] - START).dt.days.to_numpy(float) / 90)
        if self.steps:
            parts += [(df["date"] >= day).to_numpy(float) for day in self.step_dates_]
        if self.quarter_end:
            surge = hinges(-days_to_quarter_end(df["date"]), [-k for k in QUARTER_END_KNOTS]) / 10
            parts += [surge, surge * reefer[:, None], surge * flatbed[:, None]]
        return np.column_stack(parts)

    def fit(self, raw):
        self.typical_weight_ = typical_weight(raw)
        df, self.cleaning_log_ = clean_inputs(raw, self.typical_weight_)
        self.step_dates_ = find_market_steps(df.groupby("date")["market_index"].mean())

        X = self._design(df)
        y = np.log(df["posted_rate"] / df["distance"]).to_numpy()

        lanes = lane_key(df)
        keep = np.ones(len(y), dtype=bool)
        premium = np.zeros(len(y))

        # Fit, drop prices that are wildly off, update lane premiums, and repeat.
        # Settles in a handful of rounds.
        for _ in range(8):
            coef, *_ = np.linalg.lstsq(X[keep], (y - premium)[keep], rcond=None)
            left = y - X @ coef
            if self.lanes:
                self.lane_premium_, self.noise_var_, self.lane_var_ = shrunk_lane_premium(
                    left[keep], lanes[keep]
                )
                premium = self._lane(df)
            keep = np.abs(left - premium) < np.log(BAD_PRICE_FACTOR)
        self.coef_ = coef
        self.kept_ = pd.Series(keep, index=raw.index)
        self.residuals_ = pd.Series(left - premium, index=raw.index)
        return self

    def _lane(self, df):
        """Zero for a lane we have never seen."""
        return self.lane_premium_.reindex(lane_key(df)).fillna(0.0).to_numpy()

    def predict(self, raw):
        df, _ = clean_inputs(raw, self.typical_weight_)
        log_rate = self._design(df) @ self.coef_
        if self.lanes:
            log_rate = log_rate + self._lane(df)
        return np.exp(log_rate) * df["distance"].to_numpy(float)
