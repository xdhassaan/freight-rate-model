import numpy as np
import pandas as pd
import pytest

from freight.data import clean_inputs, load, straight_line_miles
from freight.model import RateModel, days_to_quarter_end, find_market_steps, shrunk_lane_premium


@pytest.fixture(scope="module")
def train():
    return load("train_test.csv")


@pytest.fixture(scope="module")
def valid():
    return load("validation.csv")


@pytest.fixture(scope="module")
def model(train):
    return RateModel().fit(train)


def test_cleaning_fixes_what_it_says(train):
    before = train.copy()
    fixed, log = clean_inputs(train, typical_weight=31_000)
    assert (fixed["weight"] > 0).all()
    assert fixed[["weight", "market_index"]].notna().all().all()
    assert log == {"negative_weight": 292, "missing_weight": 300, "missing_market_index": 374}
    assert fixed["distance"].equals(train["distance"])
    pd.testing.assert_frame_equal(train, before)  # input not modified


def test_missing_index_uses_the_same_day():
    df = pd.DataFrame({"weight": [1.0, 1.0, 1.0], "market_index": [1.0, np.nan, 5.0],
                       "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"])})
    assert clean_inputs(df, 1)[0]["market_index"].tolist() == [1.0, 1.0, 5.0]


def test_straight_line_distance():
    # one degree of latitude is about 69 miles
    df = pd.DataFrame({"pickup_lat": [40.0], "pickup_lon": [-90.0], "delivery_lat": [41.0], "delivery_lon": [-90.0]})
    assert straight_line_miles(df).iloc[0] == pytest.approx(69.1, abs=0.2)


def test_days_to_quarter_end():
    dates = pd.Series(pd.to_datetime(["2025-03-31", "2025-04-01", "2025-12-01", "2025-12-31"]))
    assert days_to_quarter_end(dates).tolist() == [0, 90, 30, 0]


def test_step_finder_ignores_weekday_cycle():
    days = pd.date_range("2025-01-01", periods=90)
    index = pd.Series(1 + 0.1 * np.sin(2 * np.pi * np.arange(90) / 7), index=days)
    assert find_market_steps(index) == []
    index[days >= "2025-02-10"] += 0.2
    assert find_market_steps(index) == [pd.Timestamp("2025-02-10")]


def test_no_market_step_in_the_months_we_predict(train, valid):
    index = pd.concat([d.groupby("date")["market_index"].mean() for d in (train, valid)])
    assert max(find_market_steps(index)) < pd.Timestamp("2025-11-01")


def test_thin_lanes_are_pulled_harder():
    rng = np.random.default_rng(0)
    names, left = [], []
    for i in range(300):
        size = 2 if i % 2 else 40
        names += [(f"A{i}", "B")] * size
        left += list(rng.normal(0, 0.01) + rng.normal(0, 0.014, size))
    lanes = pd.MultiIndex.from_tuples(names)
    premium, noise, signal = shrunk_lane_premium(np.array(left), lanes)
    raw = pd.Series(left, index=lanes).groupby(level=[0, 1]).mean()
    assert np.sqrt(noise) == pytest.approx(0.014, rel=0.1)
    assert np.sqrt(signal) == pytest.approx(0.010, rel=0.2)
    assert premium[("A1", "B")] / raw[("A1", "B")] < premium[("A0", "B")] / raw[("A0", "B")]


def test_finds_prices_we_corrupt_ourselves(train, model):
    """Break 200 good prices, refit, and see that exactly those get caught."""
    clean = train[model.kept_].copy()
    broken = clean.sample(200, random_state=1).index
    clean.loc[broken[:100], "posted_rate"] *= 3
    clean.loc[broken[100:], "posted_rate"] /= 3
    kept = RateModel().fit(clean).kept_
    assert set(kept.index[~kept]) == set(broken)


def test_quote_signal_has_no_effect(train, valid, model):
    scrambled = train.assign(quote_signal=-999.0)
    again = RateModel().fit(scrambled).predict(valid.drop(columns="quote_signal"))
    np.testing.assert_allclose(again, model.predict(valid))


def test_handles_new_cities_and_row_order(valid, model):
    predicted = pd.Series(model.predict(valid), index=valid.index)
    assert np.isfinite(predicted).all() and (predicted > 0).all()
    shuffled = valid.sample(frac=1, random_state=0)
    np.testing.assert_allclose(model.predict(shuffled), predicted[shuffled.index])
    laredo = valid["pickup"].eq("Laredo") | valid["delivery"].eq("Laredo")
    per_mile = predicted / valid["distance"]
    assert per_mile[laredo].median() == pytest.approx(per_mile.median(), rel=0.15)


def test_forward_error_stays_low(train, model):
    """Trained to July, tested on Aug-Sep. Fails if a change makes the model worse."""
    past = train[train["date"] < "2025-08-01"]
    test = train[(train["date"] >= "2025-08-01") & (train["date"] < "2025-10-01") & model.kept_]
    ratio = RateModel().fit(past).predict(test) / test["posted_rate"]
    assert (ratio - 1).abs().mean() < 0.0125
    assert abs(ratio.mean() - 1) < 0.002
