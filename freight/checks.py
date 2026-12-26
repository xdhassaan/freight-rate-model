"""Data findings as numbers, so nothing in the report is typed in by hand."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from .data import straight_line_miles
from .model import find_market_steps


def daily_corr(df, a, b):
    return df.groupby("date")[[a, b]].apply(lambda g: g[a].corr(g[b]))


def surge_by_31_december(model, train):
    """Quarter-end surge on 31 December in percent, with the yearly trend taken out."""
    one = train.head(1)
    days = pd.to_datetime(["2025-11-10", "2025-12-31"])
    trend = model.coef_[model.index_position_ + 1] * (days[1] - days[0]).days / 90
    out = {}
    for equipment in ("Dry Van", "Reefer", "Flatbed"):
        early, late = model.predict(pd.concat([one, one]).assign(date=days, equipment=equipment, market_index=1.0))
        out[equipment] = 100 * (late / early / np.exp(trend) - 1)
    return out


def data_findings(train, valid, model, valid_pred):
    good = model.kept_
    t = train.assign(per_mile=train["posted_rate"] / train["distance"])
    clean = t[good]
    vs_price = daily_corr(clean, "quote_signal", "per_mile")
    vs_miles = daily_corr(train, "quote_signal", "distance")
    vs_miles_valid = daily_corr(valid, "quote_signal", "distance")
    factor = np.exp(model.residuals_[~good])
    new = (set(valid["pickup"]) | set(valid["delivery"])) - (set(train["pickup"]) | set(train["delivery"]))
    touches_new = valid["pickup"].isin(new) | valid["delivery"].isin(new)
    ratio = train["distance"] / straight_line_miles(train)

    known = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index"]
    small = lgb.LGBMRegressor(n_estimators=100, num_leaves=15, learning_rate=0.05, verbose=-1, n_jobs=2)
    both = pd.concat([train.groupby("date")["market_index"].mean(), valid.groupby("date")["market_index"].mean()])

    return {
        "quote_vs_price_by_month": vs_price.groupby(vs_price.index.month).mean().round(3).to_dict(),
        "quote_vs_miles_by_month": vs_miles.groupby(vs_miles.index.month).mean().round(3).to_dict(),
        "quote_vs_miles_valid_min": vs_miles_valid.min(),
        "quote_vs_miles_valid_max": vs_miles_valid.max(),
        "quote_vs_our_price_valid": float(np.corrcoef(valid["quote_signal"], valid_pred / valid["distance"])[0, 1]),
        "quote_r2_from_other_columns_valid": float(
            cross_val_score(small, valid[known], valid["quote_signal"], cv=4).mean()),
        "bad_prices": int((~good).sum()),
        "bad_share": float((~good).mean()),
        "bad_too_high": int((factor > 1).sum()),
        "bad_too_low": int((factor < 1).sum()),
        "bad_smallest_factor": float(np.exp(np.abs(np.log(factor))).min()),
        "good_largest_factor": float(np.exp(model.residuals_[good].abs()).max()),
        "cleaning_train": model.cleaning_log_,
        "negative_weight_valid": int((valid["weight"] < 0).sum()),
        "missing_weight_valid": int(valid["weight"].isna().sum()),
        "missing_index_valid": int(valid["market_index"].isna().sum()),
        "at_70_miles_train": int((train["distance"] == 70).sum()),
        "odd_distance_ratio": int((ratio > 1.6).sum()),
        "odd_distance_ratio_over_100mi": int(((ratio > 1.6) & (train["distance"] > 100)).sum()),
        "new_cities": sorted(new),
        "loads_with_new_city": int(touches_new.sum()),
        "loads_with_laredo": int((valid["pickup"].eq("Laredo") | valid["delivery"].eq("Laredo")).sum()),
        "market_steps_train_and_valid": [str(d.date()) for d in find_market_steps(both)],
        "lane_noise_pct": 100 * model.noise_var_**0.5,
        "lane_premium_pct": 100 * model.lane_var_**0.5,
        "lane_shrinkage_loads": model.noise_var_ / model.lane_var_,
        "lane_premium_lexington_fort_wayne_pct": 100 * (np.exp(
            model.lane_premium_[("Lexington", "Fort Wayne")]) - 1),
        "lexington_fort_wayne_loads": int((train["pickup"].eq("Lexington") & train["delivery"].eq("Fort Wayne")).sum()),
        "market_index_slope": float(model.coef_[model.index_position_]),
        "trend_pct_per_quarter": 100 * (np.exp(model.coef_[model.index_position_ + 1]) - 1),
        "surge_by_31_december_pct": surge_by_31_december(model, train),
        "steps_pct": {str(d.date()): 100 * (np.exp(c) - 1) for d, c in zip(
            model.step_dates_, model.coef_[model.index_position_ + 2:])},
    }
