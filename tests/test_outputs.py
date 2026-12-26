"""Checks on the files that get submitted. Run after run_all.py."""
import pandas as pd

from freight.data import DATA, ROOT, load


def test_validation_predictions():
    out = pd.read_csv(ROOT / "validation_predictions.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert out["load_id"].equals(template["load_id"])
    assert (out["predicted_rate"] > 0).all()
    miles = load("validation.csv").set_index("load_id")["distance"]
    per_mile = out.set_index("load_id")["predicted_rate"] / miles
    assert per_mile.between(1.3, 4.5).all()


def test_december_predictions():
    out = pd.read_csv(ROOT / "outputs" / "december_predictions.csv")
    given = pd.read_csv(DATA / "december_chart_inputs.csv")
    assert list(out.columns) == list(given.columns)
    assert out.drop(columns="predicted_rate").equals(given.drop(columns="predicted_rate"))
    assert out["predicted_rate"].between(700, 1000).all()
