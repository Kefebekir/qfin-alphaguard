"""What a round trip costs on the day it is paid, for the initiative (step 4 in TECHNIQUES.md).

Every screen before charged a row its instrument's mean spread in its part of the day, over the
cost study's moments of 2016-2021 (net_harness.signal_costs). The same moments say that a spread
is not the same every day: after a VIX of 20 or more a stock's was 1.24 times that mean, and
after one below 13 0.86 times (144 days of quotes). An initiative that learns to like storms
would look better than it is at the mean price. So here the charge follows the day:

    the row's charge × level × (VIX / USUAL) ^ power

The VIX is its last close before the session, which the row's own inputs hold. Stocks and ETFs
each have a level and a power, fitted on the cost study's moments (`fitted`): of each day, the
sum of the spreads quoted over the sum charged for the same moments; the power by least squares
on logs, each day counting once; then the level, so that over the study's days the charges add
up to what was quoted. No price move and no forecast is read.

A row's charge holds QQQ's spread too, for the hedge. The whole charge is multiplied by the
instrument's own factor, which on a stormy day asks a little more of a stock than was quoted.

    PYTHONPATH=src data/llmenv/bin/python research/kutbit/day_costs.py [DATA]
"""

import sys
from pathlib import Path

import costs
import net_harness
import numpy as np
import polars as pl
import skill

from qfin_alphaguard.kutbit.features import SCALARS

USUAL = 15.0  # the VIX a factor's level is given at
KINDS = ("stock", "etf")


def days_of(moments: pl.DataFrame, vix: pl.DataFrame) -> pl.DataFrame:
    """Each sampled day and kind: the `quoted` spreads' sum, the sum `charged` for the same
    moments (each instrument's mean spread in that part of the day), and the day's `vix`.
    `moments` are costs.valid_moments'; `vix` gives each `day` its last close before it. QQQ
    is left out: it is only ever the hedge."""
    return (
        moments.filter(pl.col("ticker") != skill.MARKET)
        .with_columns(
            pl.col("spread").mean().over("ticker", "part").alias("charged"),
        )
        .group_by("day", "etf")
        .agg(
            pl.col("spread").sum().alias("quoted"),
            pl.col("charged").sum(),
        )
        .join(vix, on="day", how="inner")
        .sort("etf", "day")
    )


def fitted(days: pl.DataFrame) -> dict:
    """For each of KINDS its `power` and `level`, and the `days` they were fitted on."""
    found = {}
    for kind in KINDS:
        mine = days.filter(pl.col("etf") == (kind == "etf"))
        quoted, charged = mine["quoted"].to_numpy(), mine["charged"].to_numpy()
        x = np.log(mine["vix"].to_numpy() / USUAL)
        y = np.log(quoted / charged)
        apart = x - x.mean()
        power = float(apart @ y / (apart @ apart))
        level = float(quoted.sum() / (charged * np.exp(power * x)).sum())
        found[kind] = {"power": power, "level": level, "days": len(mine)}
    return found


def factor(vix: np.ndarray, etf: np.ndarray, found: dict) -> np.ndarray:
    """What the mean charge is multiplied by after a VIX of `vix`, for ETFs where `etf`."""
    x = np.asarray(vix, dtype=np.float64) / USUAL
    stock, fund = (
        found[kind]["level"] * x ** found[kind]["power"] for kind in ("stock", "etf")
    )
    return np.where(etf, fund, stock)


def load(data: Path) -> dict:
    """The fit on the cost study's moments in DATA."""
    days = pl.read_parquet(
        data / "kutbit" / "days.parquet", columns=["day", "ticker", "etf", "vix"]
    )
    etfs = set(days.filter(pl.col("etf"))["ticker"].unique())
    moments = costs.valid_moments(
        costs.load(data / "kutbit" / "costs" / "moments", costs.MOMENT_SCHEMA), etfs
    )
    vix = days.group_by("day").agg(pl.col("vix").first())
    return fitted(days_of(moments, vix.with_columns(pl.col("day").cast(pl.Date))))


def charges(cost: np.ndarray, table: dict, found: dict) -> np.ndarray:
    """Each row's round trip in bps on its own day: `cost`, net_harness.signal_costs' charge,
    times its factor. `table` is net_data.load's."""
    scalars = table["scalars"]
    vix = np.exp(scalars[:, SCALARS.index("vix")].astype(np.float64))
    etf = scalars[:, SCALARS.index("etf")] > 0.5
    return np.asarray(cost, dtype=np.float64) * factor(vix, etf, found)


if __name__ == "__main__":
    fit = load(Path(sys.argv[1]) if len(sys.argv) > 1 else net_harness.DATA)
    for kind, f in fit.items():
        print(
            f"{kind}: {f['level']:.3f} × (VIX / {USUAL:g})^{f['power']:.2f}, "
            f"on {f['days']} days; "
            + ", ".join(
                f"VIX {v}: ×{float(factor(np.array(v), kind == 'etf', fit)):.2f}"
                for v in (10, 13, 16, 20, 28, 40)
            )
        )
