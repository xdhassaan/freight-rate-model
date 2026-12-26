"""Runs everything: findings, validation, charts, predictions, and Spotter's score.py.

    python run_all.py           about two minutes
    python run_all.py --quick   predictions only, a few seconds
"""
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from freight import charts, validate
from freight.checks import data_findings
from freight.data import DATA, ROOT, load
from freight.model import RateModel

OUT = ROOT / "outputs"
FIGURES = ROOT / "reports" / "figures"


def december_inputs(train, valid):
    """The chart file has no coordinates or market_index, so fill them from real data:
    city coordinates from training, and that day's average index from validation.csv."""
    df = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    where = pd.concat([train, valid]).groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    for side in ("pickup", "delivery"):
        df[f"{side}_lat"] = df[side].map(where["pickup_lat"])
        df[f"{side}_lon"] = df[side].map(where["pickup_lon"])
    df["market_index"] = df["date"].map(valid.groupby("date")["market_index"].mean())
    return df


def write_predictions(model, valid, december):
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    rate = pd.Series(model.predict(valid), index=valid["load_id"])
    template["predicted_rate"] = template["load_id"].map(rate).round(2)
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    chart["predicted_rate"] = np.round(model.predict(december), 2)
    chart.to_csv(OUT / "december_predictions.csv", index=False)
    return rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip validation and charts")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    train, valid = load("train_test.csv"), load("validation.csv")
    model = RateModel().fit(train)
    good = model.kept_
    december = december_inputs(train, valid)
    rate = write_predictions(model, valid, december)
    print(f"Trained on {good.sum():,} loads, set aside {(~good).sum()} with corrupted prices.")

    if not args.quick:
        findings = data_findings(train, valid, model, rate.to_numpy())
        (OUT / "findings.json").write_text(json.dumps(findings, indent=2, default=float))

        # `good` comes from the model fitted on all ten months. In the tests it only decides
        # which rows count as clean when scoring. Every model filters its own training rows.
        results = pd.concat(
            [validate.random_split(train, good), validate.forward(train, good), validate.unseen_cities(train, good)])
        results.round(3).to_csv(OUT / "validation_results.csv", index=False)
        print(results.round(2).to_string(index=False))
        validate.ablation(train, good).round(3).to_csv(OUT / "ablation.csv", index=False)
        validate.by_segment(train, good).round(3).to_csv(OUT / "error_by_segment.csv", index=False)

        charts.quote_signal(train, valid, good, FIGURES / "quote_signal.png")
        charts.bad_prices(model, FIGURES / "bad_prices.png")
        charts.price_through_year(train, valid, model, FIGURES / "price_through_year.png")
        charts.forward_test(train, good, FIGURES / "forward_test.png")
        charts.december_parts(december, model, FIGURES / "december_parts.png")

    subprocess.run(
        [sys.executable, "score.py", "--predictions", "validation_predictions.csv",
         "--december-predictions", "outputs/december_predictions.csv"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
