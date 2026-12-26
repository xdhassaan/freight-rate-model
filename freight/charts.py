"""Figures for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baselines import LightGBM
from .checks import daily_corr
from .model import START, RateModel

BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": GREY, "text.color": INK,
    "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def quote_signal(train, valid, good, path):
    clean = train[good].assign(per_mile=lambda d: d["posted_rate"] / d["distance"])
    price = daily_corr(clean, "quote_signal", "per_mile")
    miles = pd.concat([daily_corr(train, "quote_signal", "distance"), daily_corr(valid, "quote_signal", "distance")])
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    axes[0].plot(price.index, price, ".", color=BLUE, ms=5)
    axes[0].set_title("Daily correlation of quote_signal with rate per mile", loc="left", fontsize=10.5)
    axes[0].text(pd.Timestamp("2025-12-01"), 0, "prices hidden", ha="center", va="center", color=GREY)
    axes[1].plot(miles.index, miles, ".", color=BLUE, ms=5)
    axes[1].set_title("Daily correlation of quote_signal with distance (visible all year)", loc="left", fontsize=10.5)
    for ax in axes:
        ax.set_ylim(-1.15, 1.15)
        ax.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)
        _months(ax)
    axes[1].text(pd.Timestamp("2025-12-01"), 0.75, "to predict", ha="center", color=GREY)
    _save(fig, path)


def bad_prices(model, path):
    factor = np.exp(model.residuals_)
    bins = np.geomspace(0.12, 8, 90)
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.hist(factor[model.kept_], bins, color=BLUE, label="kept")
    ax.hist(factor[~model.kept_], bins, color=ORANGE, label=f"removed from training ({(~model.kept_).sum()})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.2, 0.3, 0.5, 1, 2, 3, 5], ["0.2x", "0.3x", "0.5x", "1x", "2x", "3x", "5x"])
    ax.minorticks_off()
    ax.set_xlabel("posted rate / what the model expects")
    ax.set_ylabel("loads (log scale)")
    ax.legend(loc="upper left")
    _save(fig, path)


def price_level(df, model):
    """Average price per day after removing what each load is, leaving what the day is."""
    flat = df.assign(date=START, market_index=1.0)
    ratio = np.log(df["posted_rate"] / model.predict(flat))
    return 100 * np.exp(ratio.groupby(df["date"]).mean())


def price_through_year(train, valid, model, path):
    good = train[model.kept_]
    level = {e: price_level(good[good["equipment"] == e], model) for e in ("Dry Van", "Reefer", "Flatbed")}
    base = level["Dry Van"].iloc[:30].mean()
    index = pd.concat([train.groupby("date")["market_index"].mean(), valid.groupby("date")["market_index"].mean()])
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, height_ratios=[1.5, 1])
    for (name, line), colour in zip(level.items(), (BLUE, ORANGE, AQUA)):
        smooth = 100 * line / base
        axes[0].plot(smooth.index, smooth, color=colour, lw=1.4, label=name)
    axes[0].set_title("Price of the same load through the year (dry van, January = 100)", loc="left", fontsize=10.5)
    axes[0].legend(loc="upper left", ncols=3)
    axes[0].set_ylim(95, 124)
    for day in ("2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"):
        for ax in axes:
            ax.axvline(pd.Timestamp(day), color="#aaaaaa", lw=0.9, ls="--")
    axes[0].text(pd.Timestamp("2025-06-28"), 96, "dashed = quarter end", ha="right", color=GREY, fontsize=9)
    axes[0].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)
    axes[1].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)
    axes[0].text(pd.Timestamp("2025-12-01"), 109, "to predict", ha="center", color=GREY)
    axes[1].plot(index.index, index, color=INK, lw=1.2)
    axes[1].set_title("market_index, daily average. Triangles: the three jumps where prices also stepped",
                      loc="left", fontsize=10.5)
    axes[1].plot(model.step_dates_, index.loc[model.step_dates_], "v", color=ORANGE, ms=8)
    _months(axes[1])
    _save(fig, path)


def forward_test(train, good, path):
    """Aug-Sep priced by models that stop at 31 July."""
    past = train[train["date"] < "2025-08-01"]
    test = train[(train["date"] >= "2025-08-01") & (train["date"] < "2025-10-01") & good]
    fig, ax = plt.subplots(figsize=(8, 3))
    ends = {}
    for name, model, colour in (
        ("Final model", RateModel(), BLUE),
        ("LightGBM without quote_signal", LightGBM(False), ORANGE),
    ):
        gap = 100 * (model.fit(past).predict(test) / test["posted_rate"] - 1)
        ends[name] = gap.groupby(test["date"]).mean()
        ax.plot(ends[name].index, ends[name], color=colour, lw=2, label=name)
    ax.axhline(0, color="#999999", lw=0.9)
    ax.set_ylabel("average error that day (%)")
    ax.legend(loc="lower left")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _save(fig, path)
    return ends


def december_parts(december, model, path):
    """Same 31 predictions, with each time effect frozen in turn."""
    full = pd.Series(model.predict(december), index=december["date"])
    flat_index = pd.Series(
        model.predict(december.assign(market_index=december["market_index"].mean())), index=december["date"])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(full.index, full, color=BLUE, lw=2, label="prediction")
    ax.plot(flat_index.index, flat_index, color=ORANGE, lw=2, ls="--",
            label="with market_index held at its December average")
    ax.set_ylabel("predicted rate ($)")
    ax.legend(loc="upper left")
    ax.set_ylim(full.min() - 8, full.max() + 14)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _save(fig, path)
    return full, flat_index
