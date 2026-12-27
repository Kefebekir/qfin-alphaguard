"""What a round trip costs on the day it is paid (research/kutbit/day_costs.py)."""

import importlib.util
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dc = loaded("kutbit_day_costs", HERE / "day_costs.py")
costs, SCALARS = dc.costs, dc.SCALARS
MONDAY, TUESDAY = date(2016, 3, 7), date(2016, 3, 8)


def moments_of(*rows) -> pl.DataFrame:
    """Moments as valid_moments gives them, from (day, ticker, etf, part, spread)."""
    return pl.DataFrame(
        rows, schema=["day", "ticker", "etf", "part", "spread"], orient="row"
    )


def test_each_day_s_quotes_beside_the_usual_charge_for_the_same_moments():
    moments = moments_of(
        (MONDAY, "A", False, "open", 6.0),
        (TUESDAY, "A", False, "open", 10.0),  # its usual at the open: 8
        (MONDAY, "A", False, "between", 2.0),  # its usual between: 3
        (MONDAY, "A", False, "between", 4.0),
        (TUESDAY, "B", False, "open", 20.0),  # its only one, so its usual
        (MONDAY, "F", True, "open", 1.0),
        (TUESDAY, "F", True, "open", 3.0),  # its usual: 2
        (MONDAY, "QQQ", True, "open", 99.0),  # only ever the hedge
    )
    vix = pl.DataFrame({"day": [MONDAY, TUESDAY], "vix": [12.0, 24.0]})
    found = dc.days_of(moments, vix).to_dicts()
    assert found == [
        {"day": MONDAY, "etf": False, "quoted": 12.0, "charged": 14.0, "vix": 12.0},
        {"day": TUESDAY, "etf": False, "quoted": 30.0, "charged": 28.0, "vix": 24.0},
        {"day": MONDAY, "etf": True, "quoted": 1.0, "charged": 2.0, "vix": 12.0},
        {"day": TUESDAY, "etf": True, "quoted": 3.0, "charged": 2.0, "vix": 24.0},
    ]


def days_with(level, power, noise=0.0, seed=3) -> pl.DataFrame:
    """Forty days of each kind whose quotes are the charge × level × (VIX / 15)^power, but for
    `noise`; `level` and `power` are (stock, ETF)."""
    rng = np.random.default_rng(seed)
    parts = []
    for etf, m, p in zip((False, True), level, power, strict=True):
        vix, charged = rng.uniform(9, 40, 40), rng.uniform(50, 400, 40)
        quoted = charged * m * (vix / 15) ** p * np.exp(rng.normal(0, noise, 40))
        parts.append(
            pl.DataFrame(
                {"quoted": quoted, "charged": charged, "vix": vix}
            ).with_columns(pl.lit(etf).alias("etf"))
        )
    return pl.concat(parts)


def test_the_fit_finds_a_level_and_a_power_planted_for_each_kind():
    found = dc.fitted(days_with(level=(0.96, 1.1), power=(0.42, 0.06)))
    assert list(found) == ["stock", "etf"]
    for kind, level, power in (("stock", 0.96, 0.42), ("etf", 1.1, 0.06)):
        assert found[kind]["level"] == pytest.approx(level, rel=1e-9)
        assert found[kind]["power"] == pytest.approx(power, rel=1e-9)
        assert found[kind]["days"] == 40


def test_over_the_study_s_days_the_charges_add_up_to_what_was_quoted():
    days = days_with(level=(0.96, 1.1), power=(0.42, 0.06), noise=0.3)
    found = dc.fitted(days)
    for etf, kind in ((False, "stock"), (True, "etf")):
        mine = days.filter(pl.col("etf") == etf)
        vix, charged = mine["vix"].to_numpy(), mine["charged"].to_numpy()
        now = charged * dc.factor(vix, np.full(40, etf), found)
        assert now.sum() == pytest.approx(mine["quoted"].sum(), rel=1e-12)
        # the power is the slope of a line through the days' logs, each day once
        slope = np.polyfit(
            np.log(vix), np.log(mine["quoted"].to_numpy() / charged), deg=1
        )[0]
        assert found[kind]["power"] == pytest.approx(slope, rel=1e-9)


FIT = {
    "stock": {"level": 0.9, "power": 0.5, "days": 1},
    "etf": {"level": 1.2, "power": 0.0, "days": 1},
}


def test_a_factor_follows_the_vix_and_the_kind():
    assert dc.factor(np.array([15.0]), np.array([False]), FIT) == pytest.approx([0.9])
    found = dc.factor(np.array([60.0, 60.0]), np.array([False, True]), FIT)
    assert found == pytest.approx([0.9 * 2, 1.2])  # 60 is four times 15


def test_a_row_is_charged_by_its_own_vix_and_kind():
    scalars = np.full((3, len(SCALARS)), 7.0, dtype=np.float32)
    scalars[:, SCALARS.index("vix")] = np.log([15.0, 60.0, 60.0])
    scalars[:, SCALARS.index("etf")] = [0, 0, 1]
    found = dc.charges(np.array([2.0, 3.0, 4.0]), {"scalars": scalars}, FIT)
    assert found.dtype == np.float64
    assert found == pytest.approx([2 * 0.9, 3 * 1.8, 4 * 1.2], rel=1e-6)


def test_the_fit_on_the_cost_study_s_own_files(tmp_path):
    """load reads the moments with a quote, each day's VIX and which instruments are ETFs."""
    folder = tmp_path / "kutbit" / "costs" / "moments"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(8)
    days = [date(2016, 3, 1 + i) for i in range(12)]
    vix = dict(zip(days, rng.uniform(10, 35, 12), strict=True))
    empty = dict.fromkeys(costs.MOMENT_SCHEMA)
    kept = []
    for day in days:
        rows = [
            empty
            | {
                "day": day,
                "minute": minute,
                "ticker": ticker,
                "bid": 99.0,
                "ask": 101.0,
                "bid_size": 1,
                "ask_size": 1,
                "spread": float(rng.uniform(1, 9)) if known else None,
            }
            for ticker in ("A", "B", "F", "QQQ")
            for minute, known in ((3, True), (200, True), (380, ticker != "B"))
        ]
        kept += [r for r in rows if r["spread"] is not None]
        pl.DataFrame(rows, schema=costs.MOMENT_SCHEMA).write_parquet(
            folder / f"{day}.parquet"
        )
    pl.DataFrame(
        [
            {"day": d, "ticker": t, "etf": t in ("F", "QQQ"), "vix": v}
            for d, v in vix.items()
            for t in ("A", "B", "F", "QQQ")
        ]
    ).write_parquet(tmp_path / "kutbit" / "days.parquet")
    found = dc.load(tmp_path)
    part = {3: "open", 200: "between", 380: "close"}
    moments = moments_of(
        *(
            (
                r["day"],
                r["ticker"],
                r["ticker"] in ("F", "QQQ"),
                part[r["minute"]],
                r["spread"],
            )
            for r in kept
        )
    )
    wanted = dc.fitted(
        dc.days_of(moments, pl.DataFrame({"day": list(vix), "vix": list(vix.values())}))
    )
    assert json.dumps(found) == json.dumps(wanted)
    assert found["stock"]["days"] == found["etf"]["days"] == 12
    assert math.isfinite(found["stock"]["power"])
