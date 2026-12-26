# Freight rate model

Predicts what a truckload will cost (`posted_rate`) for 12,000 loads in November and December 2025, trained on 48,000 loads from January to October. Written for Spotter's Machine Learning Engineer assessment.

The full write-up is in [`reports/report.pdf`](reports/report.pdf). The short version:

- `quote_signal` is a trap. Within a day it's almost a copy of the price, but the sign flips between months, and in August it's pure noise. It looks like noise in November and December too, so I don't use it.
- Prices rise towards the end of each quarter and drop back the next day. December ends a quarter, and a tree model with calendar features doesn't pick this up.
- 677 training prices are corrupted, all off by 2.2x or more. They're left out of training.
- The model is a linear regression on log(rate per mile), plus a small premium for each lane.

| Trained up to | Tested on | Final model | LightGBM, no `quote_signal` | LightGBM, all columns |
|---|---|---|---|---|
| 30 April | May-June | **$30** (1.24%) | $59 (2.44%) | $77 (3.16%) |
| 31 July | August-September | **$28** (1.19%) | $48 (2.04%) | $92 (4.38%) |

Mean absolute error, and mean absolute percentage error, on loads with valid prices. Counting the corrupted ones as well, the final model's MAE is $84 and $79.

## Run it

Needs Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
python -m pytest
```

`run_all.py` rebuilds everything in about two minutes: validation tables, charts, both prediction files, and Spotter's `score.py` at the end. Add `--quick` for the predictions only.

## Where things are

```
freight/data.py        loading and cleaning
freight/model.py       the model
freight/baselines.py   median lookup and LightGBM, for comparison
freight/validate.py    the validation tests
freight/checks.py      the numbers behind the data findings
freight/charts.py      report figures
run_all.py             runs it all
score.py               Spotter's scorer, unchanged
validation_predictions.csv          the 12,000 predictions
outputs/                            December predictions and result tables
scorer_results/candidate_december.png
```

If you only read one file, make it `freight/model.py`.
