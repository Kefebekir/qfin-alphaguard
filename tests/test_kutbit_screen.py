"""The KUTBIT tree's screen (research/kutbit/screen.py): every horizon KUTBIT's karne on days it
never saw, each specialist against a ruler of its own.

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_screen.py
"""

import importlib.util
import itertools
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


screen = loaded("kutbit_screen", HERE / "screen.py")
curve_tests = loaded(
    "kutbit_curve_tests_for_screen", Path(__file__).parent / "test_kutbit_curve_data.py"
)
import curve_data
import net_data
import skill
import tree_data


def quiet(*_):
    pass


def small(mp) -> None:
    """Horizons 1 to 64 in four bands, two penalties and chunks of 7 rows, so that a horizon's
    rows go in over several chunks; sessions of 61 minutes leave 61 to 64 asleep."""
    mp.setattr(screen, "MOST", 64)
    mp.setattr(screen, "BANDS", ((1, 5), (6, 15), (16, 30), (31, 64)))
    mp.setattr(screen, "PENALTIES", (0.1, 10.0))
    mp.setattr(screen, "SAMPLE", 150)
    mp.setattr(screen, "RANGE_SAMPLE", 200)
    mp.setattr(screen, "CHUNK", 7)


def made_up(
    seed: int, year: int, sessions: int, length: int = 61, start: date | None = None
):
    """Made-up sessions of a stock and QQQ, one a day from `start`, or from the 4th of January
    of `year`: the network's rows (random inputs), their curve and their round trips."""
    first = (start or date(year, 1, 4)).toordinal()
    rng = np.random.default_rng(seed)
    parts, days = [], []
    for i in range(sessions):
        own = curve_tests.session(rng, length, beta=1.3)
        market = curve_tests.session(rng, length, beta=0.0)
        parts.append(curve_data.session_fields(own, market))
        days.append(np.full(length - 1, first + i))
    curve = {k: np.concatenate([p[k] for p in parts]) for k in curve_data.FIELDS}
    n = len(curve["o"])
    starts = np.flatnonzero(np.r_[True, curve["left"][:-1] == 0])
    session_of = np.cumsum(np.isin(np.arange(n), starts)) - 1
    net = {
        "channels": rng.normal(size=(n, len(net_data.CHANNELS))).astype(np.float32),
        "scalars": rng.normal(size=(n, len(net_data.SCALARS))).astype(np.float32),
        "z": rng.normal(size=(n, 5)),
        "minute": (curve["left"][starts][session_of] - curve["left"]).astype(np.int16),
        "day": np.concatenate(days).astype(np.int32),
    }
    return net, curve, rng.uniform(1.0, 3.0, n)


def joined(*tables):
    nets, curves, paid = zip(*tables, strict=True)
    return (
        {k: np.concatenate([t[k] for t in nets]) for k in nets[0]},
        {k: np.concatenate([t[k] for t in curves]) for k in curves[0]},
        np.concatenate(paid),
    )


def learning_tables():
    """Four sessions of 2016, two of January 2017 and two of its last quarter."""
    return joined(
        made_up(1, 2016, 4),
        made_up(2, 2017, 2),
        made_up(4, 2017, 2, start=date(2017, 10, 2)),
    )


def judged_tables():
    return made_up(3, 2018, 4)


def feeds_on_cpu(monkeypatch, learn, judge):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    return screen.feeds(learn, judge)


def standardised(net: dict, rows: np.ndarray, feed) -> np.ndarray:
    """The inputs of `rows` as a feed gives them: standardised in float32, then in float64."""
    raw = net_data.inputs_of(net, rows).astype(np.float32)
    mean = feed.inputs.mean.cpu().numpy()
    scale = feed.inputs.scale.cpu().numpy()
    return ((raw - mean) / scale).astype(np.float64)


# --- the settings ---------------------------------------------------------------------------


def test_the_settings():
    assert screen.LEARN_YEARS == (2016, 2017)
    assert (screen.FIT_YEAR, screen.CHOOSE_YEAR, screen.JUDGE_YEAR) == (
        2016,
        2017,
        2018,
    )
    assert screen.MOST == 389 and screen.INPUTS == 971
    assert screen.BANDS == ((1, 5), (6, 15), (16, 30), (31, 60), (61, 120), (121, 389))
    screen.checked_bands()
    assert screen.PENALTIES == skill.PENALTIES
    assert (screen.SEEDS, screen.EPOCHS, screen.DECAY) == ((1, 2, 3, 4, 5), 10, 0.1)
    assert screen.PATIENCE == 2 and screen.WAYS == ("last", "average")
    assert screen.CHECK_FROM == date(2017, 10, 1)
    assert screen.CHOSEN_BY == (
        "up",
        "z",
        "size",
        "worst",
        "best",
        "low",
        "high",
        "rise",
        "fall",
        "beyond",
        "sized",
        "soft",
    )
    assert screen.JUDGE_CHANCES == ("beyond_up", "beyond_down")
    assert screen.STEP1 == ("lean", "pair lean", "old lean")
    assert screen.STEP1B == ("sized lean", "soft lean")
    assert screen.VIEWS == screen.STEP1 + screen.STEP1B
    assert screen.LEANS == ("lean", "sized lean", "soft lean")
    assert len(screen.SCALES) == 200 and screen.SCALES[0] == 0.01
    assert screen.SCALES[-1] == 2.0 and 1.0 in screen.SCALES
    assert np.allclose(np.diff(screen.SCALES), 0.01)
    assert screen.STRONGEST == 0.01 and screen.QUANTILES == (0.1, 0.9)
    assert screen.PROOF == 2.0 and screen.PLACEBO_T == skill.PLACEBO_T == 3.0
    assert all((HERE / name).exists() for name in screen.CODE)
    assert set(screen.STOCK) | set(screen.MARKET) == set(screen.VALUES) | set(
        screen.CHANCES
    )


@pytest.mark.parametrize(
    "bands", [((1, 5), (7, 389)), ((1, 5), (5, 389)), ((1, 5), (6, 388)), ((2, 389),)]
)
def test_the_bands_must_hold_every_horizon_once(monkeypatch, bands):
    monkeypatch.setattr(screen, "BANDS", bands)
    with pytest.raises(ValueError, match="once each"):
        screen.checked_bands()


def test_qqq_s_columns_are_its_moves_and_the_market_s_add_the_time_the_minutes_left_and_vix():
    channels, scalars = len(net_data.CHANNELS), len(net_data.SCALARS)
    n = 300
    stored = {  # each value tells its row and its channel or scalar
        "channels": (np.arange(channels)[None, :] + 10.0 * np.arange(n)[:, None]),
        "scalars": (1e5 + np.arange(scalars)[None, :] + 100.0 * np.arange(n)[:, None]),
        "minute": np.full(n, 200),
    }
    rows = np.array([150, 299])
    x = net_data.inputs_of(stored, rows)
    market = net_data.CHANNELS.index("market")
    for i, r in enumerate(rows):
        window = market + 10.0 * (r - 119 + np.arange(120))  # oldest minute first
        assert x[i, list(screen.QQQ_COLUMNS)].tolist() == window.tolist()
        wanted = [
            stored["scalars"][r, net_data.SCALARS.index(s)]
            for s in ("time", "left", "vix")
        ]
        assert x[i, list(screen.MARKET_COLUMNS)].tolist() == window.tolist() + wanted
    others = np.setdiff1d(np.arange(120 * channels), screen.QQQ_COLUMNS)
    assert (x[:, others] % 10 != market).all()


def test_a_horizon_s_awake_rows_are_those_with_its_minutes_left():
    left = np.array([0, 0, 3, 388, 5, 400, 1])
    found = screen.awake_counts(left)
    assert len(found) == 389
    for h in (1, 2, 4, 5, 6, 7, 389):
        assert found[h - 1] == (left >= h - 1).sum(), h


def test_each_row_s_year_and_the_sample():
    days = np.array([date(2016, 12, 30), date(2017, 1, 3), date(2016, 1, 4)])
    assert screen.years_of(np.array([d.toordinal() for d in days])).tolist() == [
        2016,
        2017,
        2016,
    ]
    first, again = screen.sample(1000, 10), screen.sample(1000, 10)
    assert np.array_equal(first, again) and (np.diff(first) > 0).all()
    assert np.array_equal(screen.sample(5, 10), np.arange(5))


def test_tables_keep_each_year_s_first_days_whole(monkeypatch):
    learn = learning_tables()
    monkeypatch.setattr(screen.tree_data, "load", lambda data, source, years: learn)
    net, curve, paid = screen.tables(Path("nowhere"), "random", (2016, 2017), days=2)
    kept_days = np.unique(net["day"])
    firsts = [
        date(2016, 1, 4),
        date(2017, 1, 4),
        date(2017, 10, 2),
    ]  # and the quarter's
    wanted = [d.toordinal() + i for d in firsts for i in range(2)]
    assert kept_days.tolist() == wanted
    assert len(net["day"]) == len(curve["o"]) == len(paid) == 6 * 60
    assert (
        curve["left"].max() == 59 and (curve["left"] == 0).sum() == 6
    )  # whole sessions
    every = screen.tables(Path("nowhere"), "random", (2016, 2017))
    assert all(
        a is b for a, b in zip(every, learn, strict=True)
    )  # without days, all of them


# --- the measures, from sums ----------------------------------------------------------------


def pinball(miss, q):
    return np.maximum(q * miss, (q - 1) * miss)


def reference_sums(day, awake, targets, gross, paid, forecasts, cut, base):
    """What screen.judged sums, reckoned pair by pair in numpy. `targets` holds every value and
    chance at each horizon, `gross` the hedged return in bps, `paid` each row's round trip,
    `forecasts` each forecaster's forecasts, `cut` its cuts and `base` each chance's rate."""
    days, where = np.unique(day, return_inverse=True)

    def add(values):
        out = np.zeros((len(days), awake.shape[1]))
        np.add.at(out, where, values)
        return out

    y = {v: np.where(awake, targets[v], 0.0) for v in screen.VALUES + screen.CHANCES}
    s = {("n",): add(awake.astype(float))}
    for v in screen.VALUES + screen.CHANCES:
        s[("y", v)], s[("yy", v)] = add(y[v]), add(y[v] ** 2)
    for c in screen.CHANCES:
        s[("base", "brier", c)] = add(
            np.where(awake, (base[c][None, :] - y[c]) ** 2, 0.0)
        )
    tenths = {}
    for name, out in forecasts.items():
        for v in screen.VALUES:
            if v in out:
                f = np.where(awake, out[v], 0.0)
                s[(name, "f", v)], s[(name, "ff", v)] = add(f), add(f * f)
                s[(name, "fy", v)], s[(name, "se", v)] = (
                    add(f * y[v]),
                    add((f - y[v]) ** 2),
                )
        for c in screen.CHANCES:
            if c not in out:
                continue
            p = np.where(awake, out[c], 0.0)
            s[(name, "f", c)], s[(name, "ff", c)], s[(name, "fy", c)] = (
                add(p),
                add(p * p),
                add(p * y[c]),
            )
            s[(name, "brier", c)] = add((p - y[c]) ** 2)
            found = np.zeros((len(screen.BANDS), screen.TENTHS, 3))
            for b, (lo, hi) in enumerate(screen.BANDS):
                inside = awake[:, lo - 1 : hi]
                chances = out[c][:, lo - 1 : hi][inside]
                tenth = np.searchsorted(cut[name]["tenths"][c][b], chances, side="left")
                np.add.at(found[b, :, 0], tenth, 1.0)
                np.add.at(found[b, :, 1], tenth, chances)
                np.add.at(found[b, :, 2], tenth, targets[c][:, lo - 1 : hi][inside])
            tenths[(name, c)] = found
        if "low" in out:
            z = targets["z"]
            s[(name, "below")] = add((awake & (z < out["low"])).astype(float))
            s[(name, "above")] = add((awake & (z > out["high"])).astype(float))
            lost = pinball(z - out["low"], 0.1) + pinball(z - out["high"], 0.9)
            s[(name, "pinball")] = add(np.where(awake, lost, 0.0))
        f = out["z"]
        chosen = awake & (f != 0) & (np.abs(f) >= cut[name]["strongest"][None, :])
        s[(name, "signals")] = add(chosen.astype(float))
        gain = np.sign(f) * gross - paid[:, None]
        s[(name, "net")] = add(np.where(chosen, gain, 0.0))
    return s, tenths


def made_up_pairs(seed: int, days: int = 30, rows: int = 40, horizons: int = 64):
    """Pairs of rows and horizons over `days` days, about 80% awake: every target, and two
    forecasters: `close`, the return near what came, and `noise`, nothing to do with it."""
    rng = np.random.default_rng(seed)
    n = days * rows
    day = np.repeat(np.arange(days) * 3 + 700_000, rows)
    awake = rng.random((n, horizons)) < 0.8
    z = rng.normal(size=(n, horizons))
    m = rng.normal(size=(n, horizons))
    targets = {
        "z": z,
        "up": (z > 0).astype(float),
        "size": np.abs(z),
        "worst": -np.abs(z) - rng.random((n, horizons)),
        "best": np.abs(z) + rng.random((n, horizons)),
        "market_move": m,
        "market_up": (m > 0).astype(float),
        "market_size": np.abs(m),
        "market_worst": -np.abs(m),
    }

    def forecaster(guess):
        chance = 1 / (1 + np.exp(-guess))
        return {
            "z": guess,
            "up": chance,
            "size": np.abs(guess) + 0.5,
            "worst": -np.abs(guess) - 0.5,
            "best": np.abs(guess) + 0.5,
            "low": guess - 1.0,
            "high": guess + 1.0,
            "market_move": 0.1 * guess,
            "market_up": chance,
            "market_size": np.abs(guess),
            "market_worst": -np.abs(guess),
        }

    forecasts = {
        "close": forecaster(z + rng.normal(size=(n, horizons))),
        "noise": forecaster(rng.normal(size=(n, horizons))),
    }
    inner = np.arange(1, screen.TENTHS) / screen.TENTHS
    cut = {
        name: {
            "strongest": np.quantile(np.abs(out["z"]), 0.95, axis=0),
            "tenths": {
                c: np.array(
                    [
                        np.quantile(out[c][:, lo - 1 : hi], inner)
                        for lo, hi in screen.BANDS
                    ]
                )
                for c in screen.CHANCES
            },
        }
        for name, out in forecasts.items()
    }
    gross = 10 * z + rng.normal(size=(n, horizons))
    paid = rng.uniform(1, 3, n)
    base = {c: np.full(horizons, 0.5) for c in screen.CHANCES}
    sums, tenths = reference_sums(
        day, awake, targets, gross, paid, forecasts, cut, base
    )
    return {
        "day": day,
        "awake": awake,
        "targets": targets,
        "forecasts": forecasts,
        "gross": gross,
        "paid": paid,
        "sums": sums,
        "tenths": tenths,
    }


def test_each_day_s_correlation_from_the_sums_is_skill_s_daily_correlation(monkeypatch):
    small(monkeypatch)
    p = made_up_pairs(1)
    for name in ("close", "noise"):
        for v in ("z", "up", "worst", "market_move", "market_up"):
            per_day = screen.per_day_correlation(p["sums"], name, v)
            for h in (1, 7, 30, 64):
                a = p["awake"][:, h - 1]
                keys, wanted = skill.grouped_correlations(
                    p["forecasts"][name][v][a, h - 1],
                    p["targets"][v][a, h - 1],
                    p["day"][a],
                    about_all=True,
                )
                found = per_day[:, h - 1]
                np.testing.assert_allclose(found[np.isfinite(found)], wanted, rtol=1e-9)
                assert np.isfinite(found).sum() == len(keys)
                daily = skill.daily_correlation(
                    p["forecasts"][name][v][a, h - 1],
                    p["targets"][v][a, h - 1],
                    p["day"][a],
                )
                at = screen.by_horizon(per_day)
                assert at["mean"][h - 1] == pytest.approx(daily["mean"], rel=1e-9)
                assert at["t"][h - 1] == pytest.approx(daily["t"], rel=1e-9)


def test_a_day_with_too_few_pairs_or_a_flat_forecast_has_no_correlation(monkeypatch):
    small(monkeypatch)
    p = made_up_pairs(2, days=3)
    s = dict(p["sums"])
    for k in ("f", "ff", "fy"):
        s[("flat", k, "z")] = np.zeros_like(s[("close", k, "z")])
    assert np.isnan(screen.per_day_correlation(s, "flat", "z")).all()
    s[("n",)] = s[("n",)].copy()
    s[("n",)][0] = 1.0
    assert np.isnan(screen.per_day_correlation(s, "close", "z")[0]).all()


def test_a_band_takes_each_day_s_mean_over_its_horizons_first(monkeypatch):
    small(monkeypatch)
    rng = np.random.default_rng(3)
    per_day = rng.normal(size=(20, 64))
    per_day[0, :5] = np.nan  # a day without the first band
    per_day[1, 2] = np.nan
    found = screen.by_band(per_day)
    for (lo, hi), band in zip(screen.BANDS, found, strict=True):
        days = [
            np.nanmean(row[lo - 1 : hi])
            for row in per_day
            if np.isfinite(row[lo - 1 : hi]).any()
        ]
        wanted = skill.mean_and_t(np.array(days))
        assert band["mean"] == pytest.approx(wanted["mean"], rel=1e-12)
        assert band["t"] == pytest.approx(wanted["t"], rel=1e-12)
        assert band["n"] == wanted["n"]
    assert found[0]["n"] == 19


@pytest.mark.parametrize(
    "spec", ["z", "up", "size", "worst", "best", "range", "market_up"]
)
def test_a_margin_in_loss_is_the_other_s_loss_less_one_s_own_day_by_day(
    monkeypatch, spec
):
    small(monkeypatch)
    p = made_up_pairs(4)
    found = screen.margin(p["sums"], "close", "noise", spec, "loss")
    n = p["sums"][("n",)]
    mine = p["sums"][screen.loss_key("close", spec)] / n
    theirs = p["sums"][screen.loss_key("noise", spec)] / n
    for h in (1, 20, 64):
        wanted = skill.mean_and_t(theirs[:, h - 1] - mine[:, h - 1])
        assert found["mean"][h - 1] == pytest.approx(wanted["mean"], rel=1e-12)
        assert found["t"][h - 1] == pytest.approx(wanted["t"], rel=1e-12)
    if spec == "z":
        assert min(found["t"]) > 5  # the close forecaster's square error is the smaller
    corr = screen.margin(p["sums"], "close", "noise", "z", "corr")
    wanted = screen.per_day_correlation(
        p["sums"], "close", "z"
    ) - screen.per_day_correlation(p["sums"], "noise", "z")
    assert corr["mean"][9] == pytest.approx(skill.mean_and_t(wanted[:, 9])["mean"])


def test_the_strongest_after_cost_is_skill_s_clustered_mean(monkeypatch):
    small(monkeypatch)
    p = made_up_pairs(5)
    s = p["sums"]
    for h in (1, 33):
        f = p["forecasts"]["close"]["z"][:, h - 1]
        limit = np.quantile(np.abs(f), 0.95)
        chosen = p["awake"][:, h - 1] & (np.abs(f) >= limit)
        values = np.sign(f[chosen]) * p["gross"][chosen, h - 1] - p["paid"][chosen]
        wanted = skill.clustered_mean(values, p["day"][chosen])
        found = screen.clustered(
            s[("close", "net")][:, h - 1], s[("close", "signals")][:, h - 1], 30
        )
        assert found["net"] == pytest.approx(wanted["mean"], rel=1e-12)
        assert found["t"] == pytest.approx(wanted["t"], rel=1e-12)
        assert found["signals_a_day"] == pytest.approx(chosen.sum() / 30)
    none = screen.clustered(np.zeros(4), np.array([0.0, 1.0, 0.0, 0.0]), 4)
    assert (
        math.isnan(none["net"])
        and math.isnan(none["t"])
        and none["signals_a_day"] == 0.25
    )


def test_each_tenth_s_chance_and_how_often_up_came(monkeypatch):
    small(monkeypatch)
    found = np.zeros((4, 10, 3))
    found[0, :, 0] = 10
    found[0, :, 1] = np.arange(10) + 0.5  # chances 0.05, 0.15, ...
    found[0, :, 2] = np.arange(10)  # ups 0, 1, ... in ten
    found[0, 3, 2] = 6  # the fourth tenth said 0.35 and came 0.6
    tenths = screen.tenths_of(found)
    assert tenths[0]["chance"][0] == pytest.approx(0.05)
    assert tenths[0]["came"][3] == pytest.approx(0.6)
    assert tenths[0]["gap"] == pytest.approx(0.25)
    assert math.isnan(tenths[1]["gap"]) and math.isnan(tenths[1]["chance"][0])


def test_the_karne_marks_each_horizon_and_keeps_each_forecaster_s_measures(monkeypatch):
    small(monkeypatch)
    p = made_up_pairs(6)
    k = screen.karne_of(
        p["sums"],
        p["tenths"],
        ["close", "noise"],
        [("close", "noise"), ("noise", "close"), ("close", "base")],
    )
    ahead, behind = k["margins"]["close over noise"], k["margins"]["noise over close"]
    assert set(ahead) == set(screen.SPECS + screen.MARKET_SPECS)
    assert ahead["z"]["measure"] == ahead["up"]["measure"] == "corr"
    assert ahead["size"]["measure"] == ahead["range"]["measure"] == "loss"
    assert ahead["up"]["mark"] == [1] * 64  # the close forecaster's chances track up
    assert ahead["z"]["mark"] == [1] * 64 and behind["z"]["mark"] == [-1] * 64
    for spec in ahead:
        t = np.array(ahead[spec]["t"])
        mark = np.array(ahead[spec]["mark"])
        assert ((t >= 2) == (mark == 1)).all() and ((t <= -2) == (mark == -1)).all()
    assert set(k["margins"]["close over base"]) == {"up", "market_up"}
    assert (
        k["margins"]["close over base"]["up"]["measure"] == "loss"
    )  # the rate is flat
    mine = k["forecasters"]["close"]
    assert set(mine) == set(screen.VALUES) | set(screen.CHANCES) | {
        "range",
        "strongest",
    }
    assert mine["range"]["below_bands"][0] == pytest.approx(
        (
            p["awake"][:, :5]
            & (p["targets"]["z"][:, :5] < p["forecasts"]["close"]["low"][:, :5])
        ).sum()
        / p["awake"][:, :5].sum()
    )
    assert len(mine["up"]["tenths"]) == 4 and k["days"] == 30
    assert k["pairs"] == p["awake"].sum(axis=0).tolist()


def karne_with(t: float, where: str, views: tuple[str, ...] = ()) -> dict:
    """A karne with every t at 0.5 but one: `where` names it; with the direction study's
    leans in `views`, theirs too."""
    bands = [{"mean": 0.0, "t": 0.5, "n": 250} for _ in screen.BANDS]

    def at(name):
        found = [dict(b) for b in bands]
        if name == where:
            found[2]["t"] = t
        return found

    forecasters = {
        name: {
            spec: {"corr_bands": at(f"{name} {spec}")}
            for spec in ("z", "up", "market_move", "market_up")
        }
        | {"strongest": {"bands": at(f"{name} strongest")}}
        for name in ("tree", "ruler")
    }
    margins = {  # losses, which the placebo does not ask
        f"{name} over base": {
            c: {"bands": at(f"{name} {c} base")} for c in screen.CHANCES
        }
        for name in ("tree", "ruler")
    }
    margins["tree over ruler"] = {
        "z": {"bands": at("tree over ruler z")},
        "up": {"bands": at("tree over ruler up")},
        "size": {"bands": at("tree over ruler size")},
    }
    for lean in views:
        forecasters[lean] = {
            "z": {"corr_bands": at(f"{lean} z")},
            "strongest": {"bands": at(f"{lean} strongest")},
        }
        margins[f"{lean} over old lean"] = {"z": {"bands": at(f"{lean} over old lean")}}
    return {"forecasters": forecasters, "margins": margins}


@pytest.mark.parametrize(
    "where",
    [
        "tree z",
        "ruler z",
        "tree up",
        "ruler up",
        "tree market_move",
        "ruler market_up",
        "tree strongest",
        "tree over ruler z",
        "tree over ruler up",
    ],
)
def test_the_placebo_fails_where_a_direction_measure_reaches_three(where):
    assert screen.verdict(karne_with(0.5, where))["passed"]
    found = screen.verdict(karne_with(3.0, where))
    assert not found["passed"] and len(found["reached"]) == 1
    assert "16-30 min" in found["reached"][0][0]
    two_sided = "strongest" not in where
    assert screen.verdict(karne_with(-3.2, where))["passed"] is not two_sided
    assert screen.verdict(karne_with(2.99, where))["passed"]
    assert screen.verdict(karne_with(float("nan"), where))["passed"]


@pytest.mark.parametrize(
    "where",
    [
        f"{lean} {part}"
        for lean in ("lean", "sized lean", "soft lean")
        for part in ("z", "strongest", "over old lean")
    ],
)
def test_the_placebo_also_asks_each_lean(where):
    leans = screen.LEANS
    assert screen.verdict(karne_with(0.5, where, views=leans))["passed"]
    found = screen.verdict(karne_with(3.0, where, views=leans))
    assert not found["passed"] and len(found["reached"]) == 1
    assert found["reached"][0][0].startswith(
        where.removesuffix(" z").removesuffix(" strongest")
    )
    two_sided = "strongest" not in where
    assert (
        screen.verdict(karne_with(-3.2, where, views=leans))["passed"] is not two_sided
    )
    # for each lean, six bands of its correlation, its strongest 1% and its margin over the
    # old direction, beside the rest: 126 in all
    assert found["checked"] == 2 * (4 + 1) * 6 + 2 * 6 + 3 * 3 * 6 == 126


def test_the_placebo_of_a_record_from_before_step_1b_asks_the_judge_s_lean_alone():
    found = screen.verdict(karne_with(3.0, "lean over old lean", views=("lean",)))
    assert not found["passed"] and found["checked"] == 90
    assert screen.verdict(karne_with(3.0, "sized lean z", views=("lean",)))["passed"]


@pytest.mark.parametrize(
    "where", ["tree over ruler size", "tree up base", "ruler up base"]
)
def test_the_placebo_asks_no_loss(where):
    found = screen.verdict(karne_with(9.0, where))
    assert found["passed"] and found["checked"] == 2 * (4 + 1) * 6 + 2 * 6


# --- the runs' order and their records ------------------------------------------------------


def test_a_full_screen_s_time_from_a_smaller_run(monkeypatch):
    small(monkeypatch)  # SAMPLE 150, RANGE_SAMPLE 200
    smaller = screen.work_of(
        {"learning": 100, "judged": 50, "before": 60, "quarter": 40}, 1, 1
    )
    full = screen.work_of(
        {"learning": 1000, "judged": 500, "before": 900, "quarter": 100}, 10, 3
    )
    assert set(smaller) == {
        "load",
        "moments",
        "fits",
        "choice",
        "range",
        "choose",
        "check",
        "scales",
        "refit",
        "cuts",
        "karne",
    }
    t = {step: 1.0 for step in smaller} | {"fits": 50.0}
    # load, moments, choice and karne x10 rows; fits once; range x2 (200 of 1000 against
    # 100); choose x15 rows (900 against 60) x10 epochs; check x2.5 rows (100 against 40) x10
    # epochs; the scales x2.5 rows, once; refit x10 rows x3 epochs; cuts x3 (150 of 500
    # against 50)
    assert screen.estimated(t, smaller, full) == pytest.approx(
        10 + 10 + 50 + 10 + 2 + 150 + 25 + 2.5 + 30 + 3 + 10
    )
    assert smaller["check"] == 40 * 1 * 2  # the quarter, after each epoch, in both ways
    # a full screen: the first epoch kept, so PATIENCE more learned, or all ten learned and
    # kept, from a smaller run that learned two epochs and kept one
    rows = {"learning": 100, "judged": 50, "before": 60, "quarter": 40}
    full = {"learning": 1000, "judged": 500, "before": 900, "quarter": 100}
    fewest, most = screen.estimates(t, rows, {"run": 2, "epochs": 1}, full)
    # choose x15 rows x3/2 epochs, check x2.5 x3/2; refit x10 rows x1 epoch
    assert fewest == pytest.approx(
        10 + 10 + 50 + 10 + 2 + 22.5 + 3.75 + 2.5 + 10 + 3 + 10
    )
    # choose x15 rows x10/2 epochs, check x2.5 x10/2; refit x10 rows x10 epochs
    assert most == pytest.approx(10 + 10 + 50 + 10 + 2 + 75 + 12.5 + 2.5 + 100 + 3 + 10)


def epochs_of(*pairs) -> list[dict]:
    """Each epoch's losses on the quarter, part by part, from its two totals: the weights as
    they stand, then their average."""
    return [
        {
            way: {part: total / len(screen.CHOSEN_BY) for part in screen.CHOSEN_BY}
            | {"market_up": 0.7}
            for way, total in zip(screen.WAYS, pair, strict=True)
        }
        for pair in pairs
    ]


def test_the_epoch_and_way_kept_are_those_whose_kutbit_losses_add_up_least():
    assert screen.kept_choice(epochs_of((3.0, 2.9), (2.5, 2.6), (2.7, 2.7))) == (
        2,
        "last",
    )
    assert screen.kept_choice(epochs_of((3.0, 2.4), (2.5, 2.6))) == (1, "average")
    # a tie keeps the earlier epoch, and in an epoch the weights as they stand
    assert screen.kept_choice(epochs_of((2.5, 2.5), (2.6, 2.5))) == (1, "last")
    assert screen.kept_choice(epochs_of((2.0, 2.1))) == (1, "last")
    found = epochs_of((3.0, 3.0), (2.9, 3.0))
    found[1]["last"]["market_up"] = 100.0  # the market expert's loss does not choose
    assert screen.kept_choice(found) == (2, "last")
    found = epochs_of((3.0, 3.0), (2.9, 3.0))
    found[1]["last"]["low"] += 0.2  # every KUTBIT part does
    assert screen.kept_choice(found) == (1, "last")


def test_each_band_keeps_the_scale_whose_loss_over_its_pairs_is_least(monkeypatch):
    small(monkeypatch)  # four bands: 1-5, 6-15, 16-30 and 31-64 minutes
    grid = np.array((0.0, *screen.SCALES))  # row 0 is the rate itself
    pairs = np.zeros(64)
    losses = np.zeros((len(grid), 64))

    def put(h: int, n: float, per_pair: np.ndarray) -> None:
        pairs[h - 1] = n
        losses[:, h - 1] = n * per_pair

    # 1-5: 90 pairs at 1 minute like 0.2 best and 10 at 2 minutes like 0.8, so pooled pair by
    # pair the best is 0.26, while the horizons' own means would put it at 0.5
    put(1, 90, 0.69 + (grid - 0.2) ** 2)
    put(2, 10, 0.69 + (grid - 0.8) ** 2)
    # 6-15: two scales equally least, 0.5 and 0.6: the smaller is kept
    for h in range(6, 16):
        put(h, 7, 0.68 + np.minimum((grid - 0.5) ** 2, (grid - 0.6) ** 2))
    # 16-30: the rate itself is least of all, but it is never kept: the least scale is
    for h in range(16, 31):
        put(h, 3, 0.69 + grid)
    # 31-64: no pairs, so the tree's own chances, a scale of 1
    other = {"market_up": losses[:, ::-1].copy()}
    found = screen.chosen_scales({"up": losses} | other, pairs)
    up = found["up"]
    assert up["scale"] == [0.26, 0.5, 0.01, 1.0]
    assert up["loss"][0] == pytest.approx(0.69 + 0.9 * 0.06**2 + 0.1 * 0.54**2)
    assert up["tree"][0] == pytest.approx(0.69 + 0.9 * 0.8**2 + 0.1 * 0.2**2)
    assert up["rate"][0] == pytest.approx(0.69 + 0.9 * 0.2**2 + 0.1 * 0.8**2)
    assert up["loss"][1] == pytest.approx(0.68) and up["tree"][1] == pytest.approx(
        0.68 + 0.4**2
    )
    assert up["loss"][2] == pytest.approx(0.70) and up["rate"][2] == pytest.approx(0.69)
    assert all(math.isnan(up[k][3]) for k in ("loss", "tree", "rate"))
    assert set(found) == {"up", "market_up"} and len(found["market_up"]["scale"]) == 4


def test_the_fingerprint_marks_a_file_not_written_yet(tmp_path):
    (tmp_path / "screen.py").write_text("x = 1\n")
    found = screen.fingerprint(tmp_path)
    assert set(found) == set(screen.CODE)
    assert found["screen.py"] is not None and found["tree.py"] is None


def test_runs_wait_for_their_turn(tmp_path):
    code = {name: "a" for name in screen.CODE}
    assert screen.refusal(tmp_path, "screen", code) == "run the placebo first"
    placebo = {"verdict": {"passed": False}, "code": code}
    (tmp_path / "placebo.json").write_text(json.dumps(placebo))
    assert "placebo failed" in screen.refusal(tmp_path, "screen", code)
    placebo["verdict"]["passed"] = True
    (tmp_path / "placebo.json").write_text(json.dumps(placebo))
    other = code | {"tree.py": "b"}
    assert screen.refusal(tmp_path, "screen", other) == (
        "the placebo ran on other code (tree.py changed since); run the placebo again"
    )
    assert screen.refusal(tmp_path, "screen", code) is None
    assert screen.refusal(tmp_path, "without-qqq", code) == "run the screen first"
    first = {"run_utc": "2026-12-01 09:00", "code": other}
    (tmp_path / "screen-2026-12-01-0900.json").write_text(json.dumps(first))
    assert "run the screen again" in screen.refusal(tmp_path, "without-qqq", code)
    second = {"run_utc": "2026-12-01 10:00", "code": code}
    (tmp_path / "screen-2026-12-01-1000.json").write_text(json.dumps(second))
    assert "missing" in screen.refusal(tmp_path, "without-qqq", code)
    (tmp_path / "tree.pt").write_bytes(b"")
    np.savez(tmp_path / "ruler.npz", stamp=np.array("2026-12-01 09:00"))
    assert "not the latest screen's" in screen.refusal(tmp_path, "without-qqq", code)
    np.savez(tmp_path / "ruler.npz", stamp=np.array("2026-12-01 10:00"))
    assert screen.refusal(tmp_path, "without-qqq", code) is None


def record_of(p: dict, names: list[str], pairs: list[tuple[str, str]]) -> dict:
    karne = screen.karne_of(p["sums"], p["tenths"], names, pairs)
    return {
        "run_utc": "2026-12-01 10:00",
        "settings": screen.settings(10),
        "rows": {"learning": 960, "judged": 1200, "before": 720, "quarter": 240},
        "ruler": {
            "choice": {
                "stock": {
                    n: [{"penalty": 0.1, "scores": []}] * 4 for n in screen.STOCK
                },
                "market": {
                    n: [{"penalty": 10.0, "scores": []}] * 4 for n in screen.MARKET
                },
            }
        },
        "tree": {
            "epochs": 2,
            "way": "average",
            "run": 3,
            "check": [
                {
                    way: {part: value for part in screen.CHOSEN_BY} | {"market_up": 0.7}
                    for way, value in zip(screen.WAYS, pair, strict=True)
                }
                for pair in ((0.30, 0.305), (0.292, 0.29), (0.31, 0.30))
            ],
            "scales": {
                c: {
                    "scale": [0.37, 0.52, 1.0, 0.01],
                    "loss": [0.69301, 0.69302, math.nan, 0.69304],
                    "tree": [0.69401, 0.69402, math.nan, 0.69404],
                    "rate": [0.69311, 0.69312, math.nan, 0.69314],
                }
                for c in screen.CHANCES
            },
        },
        "judged_loss": {
            "tree": {"up": 0.6950, "z": 0.6264, "low": 0.1356},
            "ruler": {"up": 0.6944, "z": 0.6244, "low": 0.1375},
        },
        "karne": karne,
    }


def renamed(p: dict, names: dict) -> dict:
    """`p` with each forecaster's sums and tenths also under the new names given."""
    sums, tenths = dict(p["sums"]), dict(p["tenths"])
    for new, old in names.items():
        sums |= {(new, *key[1:]): v for key, v in p["sums"].items() if key[0] == old}
        tenths |= {(new, key[1]): v for key, v in p["tenths"].items() if key[0] == old}
    return p | {"sums": sums, "tenths": tenths}


def test_the_page_shows_the_screen_the_tree_without_qqq_and_the_placebo(
    tmp_path, monkeypatch
):
    import html

    small(monkeypatch)
    p = renamed(
        made_up_pairs(7),
        {
            "tree": "close",
            "ruler": "noise",
            "without QQQ": "close",
            "one tree": "noise",
            "lean": "close",
            "pair lean": "noise",
            "old lean": "noise",
            "sized lean": "close",
            "soft lean": "noise",
        },
    )
    screen_record = record_of(
        p,
        ["tree", "one tree", "ruler", *screen.VIEWS],
        [
            ("tree", "ruler"),
            ("tree", "base"),
            ("ruler", "base"),
            ("tree", "one tree"),
            ("one tree", "ruler"),
            ("lean", "old lean"),
            ("lean", "pair lean"),
            ("lean", "ruler"),
            ("pair lean", "old lean"),
            ("sized lean", "old lean"),
            ("soft lean", "old lean"),
            ("sized lean", "ruler"),
            ("soft lean", "ruler"),
        ],
    )
    placebo = screen_record | {"verdict": screen.verdict(screen_record["karne"])}
    assert not placebo["verdict"]["passed"]  # the close forecaster sees what came
    screen.write(tmp_path, "placebo", placebo)
    screen.write(
        tmp_path,
        "screen-2026-12-01-0900",
        screen_record | {"run_utc": "2026-12-01 09:00"},
    )
    blind = record_of(
        p,
        ["without QQQ", "tree", "ruler"],
        [("without QQQ", "tree"), ("without QQQ", "ruler"), ("tree", "ruler")],
    )
    path = screen.write(
        tmp_path, "without-qqq-2026-12-01-1100", blind | {"run_utc": "2026-12-01 11:00"}
    )
    path = screen.write(tmp_path, "screen-2026-12-01-1000", screen_record)
    page = path.read_text()
    assert (
        "chosen on the learning years' last quarter: 2 kept, the weights their average"
        in page
    )
    assert (
        "The direction study, step 1: the judge's lean against the old direction"
        in page
    )
    assert ">the judge against the old direction<" in page
    assert ">the judge&#x27;s lean: its correlation<" in page
    assert "<td>pair lean</td>" in page and "<td>old lean</td>" in page  # their 1%
    assert (
        "The direction study, step 1b: the old direction taught by the move's size"
        in page
    )
    assert ">weighed by the move&#x27;s size, against the old direction<" in page
    assert ">the soft label, against the ridge&#x27;s return<" in page
    assert ">the soft label Φ(z): its correlation<" in page
    assert "<td>sized lean</td>" in page and "<td>soft lean</td>" in page  # their 1%
    tips = []  # step 1b's strip: each row its own lean's margin over the old direction
    for name, key in (
        ("weighed by the move's size", "sized lean over old lean"),
        ("the soft label Φ(z)", "soft lean over old lean"),
    ):
        m = screen_record["karne"]["margins"][key]["z"]
        mean, t = screen.signed(m["mean"][63], 4), screen.signed(m["t"][63], 1)
        tips.append(html.escape(f"KUTBIT-64, {name}|margin {mean}, t {t}"))
        assert tips[-1] in page, name
    assert tips[0].split("|")[1] != tips[1].split("|")[1]  # so a swap is seen
    assert "The chances' scales, chosen on the learning years' last quarter" in page
    assert page.count("direction (Yön): its scale") == 1 and ">0.37<" in page
    assert ">0.69301<" in page and ">0.69404<" in page and ">0.69311<" in page
    assert (
        "epoch 2, their average|the KUTBITs&#x27; loss on the quarter 3.48000|kept"
        in page
    )
    assert (
        "epoch 2, as they stand|the KUTBITs&#x27; loss on the quarter 3.50400" in page
    )
    assert page.count("stroke-dasharray='6 4'") == 1  # the average's line, dashed
    assert page.count(">kept</text>") == 1
    assert "range, its 10%" in page and "−1.38%" in page
    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    assert "The screen of 2026-12-01 10:00 UTC" in page
    assert "Without QQQ, 2026-12-01 11:00 UTC" in page
    assert "The placebo failed" in page
    assert "screen-2026-12-01-0900" in page and "screen-2026-12-01-1000" in page
    # the screen's two strips, the judge's, step 1b's, what its seeds add, and the tree
    # without QQQ
    assert page.count("<svg class=strip") == 6 and "KUTBIT-64, return (Getiri)" in page
    assert "An ensemble of 5 seeds (1, 2, 3, 4, 5)" in page
    assert "What the seeds add: the ensemble against one tree" in page
    assert (
        "<th>one tree</th>" not in page and ">one tree<" in page
    )  # a row of each table
    assert "return (Getiri)" in page and "direction (Yön)" in page
    json.loads(
        (tmp_path / "screen-2026-12-01-1000.json").read_text()
    )  # a record reads back
    only = tmp_path / "only"
    path = screen.write(only, "placebo", placebo)
    assert "The screen of" not in path.read_text() and "The placebo" in path.read_text()
    before = {
        k: v for k, v in screen_record.items() if k not in ("tree", "judged_loss")
    }
    before |= {"curve": [{"up": 0.70, "z": 0.9}], "ruler_loss": {"up": 0.69, "z": 0.89}}
    path = screen.write(only, "screen-2026-12-01-1200", before)  # a record from before
    assert "its loss on a sample of the judged days" in path.read_text()
    k = screen_record["karne"]
    step1 = screen_record | {  # a record of #146's: the judge, but not step 1b
        "karne": k
        | {
            "forecasters": {
                n: v for n, v in k["forecasters"].items() if n not in screen.STEP1B
            },
            "margins": {
                n: v for n, v in k["margins"].items() if n not in screen.STEP1B_PAIRS
            },
        }
    }
    found = screen.write(only, "screen-2026-12-01-1250", step1).read_text()
    assert "The direction study, step 1:" in found and "step 1b" not in found
    assert found.count("<svg class=strip") == 4
    unscaled = (
        screen_record
        | {  # a record of #139's: one way, no scales, no rise and fall
            "tree": {
                "epochs": 2,
                "check": [
                    {
                        p: v
                        for p, v in e["last"].items()
                        if p not in ("rise", "fall", "beyond", "sized", "soft")
                    }
                    for e in screen_record["tree"]["check"]
                ],
            },
            "karne": k
            | {
                "forecasters": {
                    n: v for n, v in k["forecasters"].items() if n not in screen.VIEWS
                },
                "margins": {
                    n: v
                    for n, v in k["margins"].items()
                    if n not in screen.VIEW_PAIRS | screen.STEP1B_PAIRS
                },
            },
        }
    )
    path = screen.write(only, "screen-2026-12-01-1300", unscaled)
    found = path.read_text()
    assert "2 kept, the weights as they stand" in found
    assert "The chances' scales" not in found  # a record from before the scales
    assert "The direction study" not in found  # nor the judge
    assert (  # its seven parts, 0.292 each
        "epoch 2, as they stand|the KUTBITs&#x27; loss on the quarter 2.04400|kept"
        in found
    )
    assert "their average" not in found


def test_the_views_table_counts_each_comparison_s_horizons():
    import html
    import re

    def banded(mean):  # each band its own number, so that none can stand in for another
        return [
            {"mean": mean + 0.0001 * j, "t": 0.5 * j - 1.0, "n": 250}
            for j in range(len(screen.BANDS))
        ]

    def margin(marks, t, mean):
        return {"z": {"mark": marks, "t": t, "bands": banded(mean), "measure": "corr"}}

    corr = {n: banded(0.001 * i) for i, n in enumerate(screen.VIEW_NAMES, start=1)}
    karne = {
        "margins": {
            # two ahead, one neither, one behind; two horizons not measured
            "lean over old lean": margin(
                [1, 1, 0, -1, 0, 0], [2.5, 3.0, 0.1, -2.2, None, math.nan], 0.012
            ),
            "lean over pair lean": margin([0] * 6, [0.5] * 6, 0.0),
            "pair lean over old lean": margin([-1] * 6, [-2.5] * 6, -0.01),
            "lean over ruler": margin([1, 0, 0, 0, 0, 0], [2.1] + [1.0] * 5, 0.001),
        },
        "forecasters": {n: {"z": {"corr_bands": corr[n]}} for n in screen.VIEW_NAMES},
    }
    found = screen.views_table(karne)
    rows = [
        re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", found)
    ]
    bands = [screen.label(b) for b in screen.BANDS]
    assert rows[0] == ["", "ahead", "neither", "behind", *bands]
    bands_of = {
        key: [screen.with_t(b) for b in m["z"]["bands"]]
        for key, m in karne["margins"].items()
    }
    assert rows[1:5] == [
        ["the judge against the old direction", "2", "1", "1"]
        + bands_of["lean over old lean"],
        ["the judge against rise and fall without it", "0", "6", "0"]
        + bands_of["lean over pair lean"],
        ["rise and fall against the old direction", "0", "0", "6"]
        + bands_of["pair lean over old lean"],
        ["the judge against the ridge&#x27;s return", "1", "5", "0"]
        + bands_of["lean over ruler"],
    ]
    assert [r[0] for r in rows[5:]] == [
        "the judge&#x27;s lean: its correlation",
        "rise − fall: its correlation",
        "the old direction: its correlation",
        "the return specialist: its correlation",
        "the ridge&#x27;s return: its correlation",
    ]
    # a view has no horizons to count; its correlation in each band is its own
    assert rows[5:] == [
        [html.escape(f"{name}: its correlation"), "", "", ""]
        + [screen.with_t(b) for b in corr[key]]
        for key, name in screen.VIEW_NAMES.items()
    ]
    # the karne's own table counts its horizons the same way
    table = screen.karne_table(
        {"z": karne["margins"]["lean over old lean"]["z"]}, ["z"]
    )
    assert "<td class=num>2</td><td class=num>1</td><td class=num>1</td>" in table
    # step 1b's pairs and views, given
    corr |= {n: banded(0.01 * i) for i, n in enumerate(screen.STEP1B, start=1)}
    karne["margins"] |= {
        "sized lean over old lean": margin([1] * 6, [2.5] * 6, 0.003),
        "soft lean over old lean": margin(
            [0, 0, 0, 0, 0, -1], [0.5] * 5 + [-2.1], -0.002
        ),
        "sized lean over ruler": margin([-1] * 6, [-2.5] * 6, -0.004),
        "soft lean over ruler": margin([0] * 6, [0.1] * 6, 0.0005),
    }
    karne["forecasters"] |= {n: {"z": {"corr_bands": corr[n]}} for n in screen.STEP1B}
    found = screen.views_table(karne, screen.STEP1B_PAIRS, screen.STEP1B_NAMES)
    rows = [
        re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", found)
    ]
    assert rows[1:5] == [
        [html.escape(name), *counts]
        + [screen.with_t(b) for b in karne["margins"][key]["z"]["bands"]]
        for (key, name), counts in zip(
            screen.STEP1B_PAIRS.items(),
            [["6", "0", "0"], ["0", "5", "1"], ["0", "0", "6"], ["0", "6", "0"]],
            strict=True,
        )
    ]
    assert rows[5:] == [
        [html.escape(f"{name}: its correlation"), "", "", ""]
        + [screen.with_t(b) for b in corr[key]]
        for key, name in screen.STEP1B_NAMES.items()
    ]


# --- with PyTorch ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ruler_parts():
    """The small ruler on the made-up learning rows, fitted once for the tests below."""
    pytest.importorskip("torch")
    with pytest.MonkeyPatch.context() as mp:
        small(mp)
        learn, judge = learning_tables(), judged_tables()
        import torch

        mp.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
        feed, judge_feed = screen.feeds(learn, judge)
        year = screen.years_of(learn[0]["day"])
        found = screen.fitted(feed, year == 2016, log=quiet)
        choice = screen.chosen(feed, year == 2017, found, log=quiet)
    return {
        "learn": learn,
        "judge": judge,
        "feed": feed,
        "judge_feed": judge_feed,
        "year": year,
        "found": found,
        "choice": choice,
    }


def every_target(tables, feed) -> dict:
    _, curve, cost = tables
    rows = np.arange(len(curve["o"]))
    return tree_data.tree_targets(
        curve, rows, range(1, screen.MOST + 1), feed.unit, cost
    )


def test_each_horizon_s_moments_are_its_awake_rows_own(monkeypatch, ruler_parts):
    small(monkeypatch)
    feed, learn, year = ruler_parts["feed"], ruler_parts["learn"], ruler_parts["year"]
    x = standardised(learn[0], np.arange(feed.count), feed)
    t = every_target(learn, feed)
    seen = list(screen.moments_each(feed, year == 2016))
    assert [h for h, _ in seen] == list(range(64, 0, -1))
    for h, each in seen:
        awake = t["awake"][:, h - 1] > 0
        for kind, (columns, names) in screen.KINDS.items():
            mine = x if columns is None else x[:, list(columns)]
            y = np.stack([t[n][:, h - 1] for n in names], axis=1)
            for part, rows in (("early", awake & (year == 2016)), ("final", awake)):
                m = each[(kind, part)]
                assert m.n == rows.sum(), (h, kind, part)
                np.testing.assert_allclose(
                    m.s, mine[rows].sum(axis=0), rtol=1e-12, atol=1e-9
                )
                np.testing.assert_allclose(
                    m.q, mine[rows].T @ mine[rows], rtol=1e-12, atol=1e-9
                )
                np.testing.assert_allclose(
                    m.r, mine[rows].T @ y[rows], rtol=1e-12, atol=1e-9
                )
                np.testing.assert_allclose(
                    m.t, y[rows].sum(axis=0), rtol=1e-12, atol=1e-9
                )
    assert seen[0][1][("stock", "final")].n == 0  # 64 minutes ahead is past every close


def test_each_horizon_s_ridges_are_skill_s_fit_of_its_moments(monkeypatch, ruler_parts):
    small(monkeypatch)
    found, feed, year = ruler_parts["found"], ruler_parts["feed"], ruler_parts["year"]
    for h, each in screen.moments_each(feed, year == 2016):
        if h not in (1, 9, 60, 61):
            continue
        for (kind, part), m in each.items():
            fits = found[(kind, part)]
            assert fits["rows"][h - 1] == m.n
            for p, penalty in enumerate(screen.PENALTIES):
                ridge = skill.fit(m, penalty) if m.n >= 2 else None
                if ridge is None:  # past the close: a ridge forecasting nothing
                    assert not fits["intercept"][p, h - 1].any()
                    assert not fits["beta"][p, :, h - 1].any()
                    assert np.isnan(fits["mean"][h - 1]).all()
                    continue
                assert np.array_equal(fits["intercept"][p, h - 1], ridge.intercept)
                assert np.array_equal(fits["beta"][p, :, h - 1], ridge.beta)
                assert np.array_equal(fits["mean"][h - 1], m.t / m.n)


def test_the_penalty_kept_is_the_one_whose_ridges_forecast_the_second_year_best(
    monkeypatch, ruler_parts
):
    small(monkeypatch)
    found, choice = ruler_parts["found"], ruler_parts["choice"]
    feed, learn, year = ruler_parts["feed"], ruler_parts["learn"], ruler_parts["year"]
    late = np.flatnonzero(year == 2017)
    x = standardised(learn[0], late, feed)
    t = every_target(learn, feed)
    for kind, (columns, names) in screen.KINDS.items():
        mine = x if columns is None else x[:, list(columns)]
        fits = found[(kind, "early")]
        for k, name in enumerate(names):
            for (lo, hi), kept in zip(screen.BANDS, choice[kind][name], strict=True):
                scores = []
                for p in range(len(screen.PENALTIES)):
                    each = []
                    for h in range(lo, hi + 1):
                        awake = t["awake"][late, h - 1] > 0
                        f = (
                            fits["intercept"][p, h - 1, k]
                            + mine @ fits["beta"][p, :, h - 1, k]
                        )
                        each.append(
                            skill.correlation(f[awake], t[name][late, h - 1][awake])
                            if awake.sum() > 1
                            else np.nan
                        )
                    scores.append(
                        np.nanmean(each) if np.isfinite(each).any() else np.nan
                    )
                np.testing.assert_allclose(kept["scores"], scores, rtol=1e-4, atol=1e-6)
                best = 0 if np.isnan(scores).all() else int(np.nanargmax(scores))
                assert kept["penalty"] == screen.PENALTIES[best], (kind, name, lo)
    picked = {
        b["penalty"]
        for kind in choice.values()
        for bands in kind.values()
        for b in bands
    }
    assert picked <= set(screen.PENALTIES)


def test_a_tie_keeps_the_smaller_penalty(monkeypatch):
    pytest.importorskip("torch")
    small(monkeypatch)
    learn = learning_tables()
    feed, _ = feeds_on_cpu(monkeypatch, learn, judged_tables())
    year = screen.years_of(learn[0]["day"])
    fits = {}
    for kind, (_, names) in screen.KINDS.items():
        beta = np.zeros((2, screen.inputs_of(kind), 64, len(names)))
        beta[:, -1] = 0.3  # a scalar that varies, weighed alike at both penalties
        fits[(kind, "early")] = {
            "intercept": np.zeros((2, 64, len(names))),
            "beta": beta,
        }
    choice = screen.chosen(feed, year == 2017, fits, log=quiet)
    assert all(
        b["penalty"] == 0.1
        for kind in choice.values()
        for bands in kind.values()
        for b in bands
    )
    assert all(
        math.isfinite(b["scores"][0]) and b["scores"][0] == b["scores"][1]
        for kind in choice.values()
        for bands in kind.values()
        for b in bands
    )


def in_chunks(forecaster, x: np.ndarray, size: int) -> dict:
    """`forecaster`'s forecasts of the standardised inputs `x`, made in chunks of `size` rows,
    as the harness makes them, so float32 sums meet in the same order, in float64."""
    import torch

    parts = [
        forecaster(torch.as_tensor(x[start : start + size], dtype=torch.float32))
        for start in range(0, len(x), size)
    ]
    return {k: torch.cat([p[k] for p in parts]).double().numpy() for k in parts[0]}


def the_ruler(monkeypatch, ruler_parts):
    small(monkeypatch)
    arrays = screen.ruler_of(ruler_parts["found"], ruler_parts["choice"])
    feed = ruler_parts["feed"]
    arrays["low"], arrays["high"] = screen.range_points(
        feed, screen.Ruler(arrays, feed.device)
    )
    return arrays


def test_the_ruler_keeps_each_band_s_chosen_ridge_and_the_rate_of_up(
    monkeypatch, ruler_parts
):
    arrays = the_ruler(monkeypatch, ruler_parts)
    found, choice = ruler_parts["found"], ruler_parts["choice"]
    for kind, (_, names) in screen.KINDS.items():
        fits = found[(kind, "final")]
        for k, name in enumerate(names):
            for (lo, hi), kept in zip(screen.BANDS, choice[kind][name], strict=True):
                p = screen.PENALTIES.index(kept["penalty"])
                for h in (lo, hi):
                    assert (
                        arrays[f"{kind}_intercept"][h - 1, k]
                        == fits["intercept"][p, h - 1, k]
                    )
                    assert np.array_equal(
                        arrays[f"{kind}_beta"][:, h - 1, k],
                        fits["beta"][p, :, h - 1, k],
                    )
    t = every_target(ruler_parts["learn"], ruler_parts["feed"])
    for h in (1, 30, 60):
        awake = t["awake"][:, h - 1] > 0
        assert arrays["base_up"][h - 1] == pytest.approx(
            t["up"][awake, h - 1].mean(), rel=1e-12
        )
        assert arrays["base_market_up"][h - 1] == pytest.approx(
            t["market_up"][awake, h - 1].mean(), rel=1e-12
        )


def test_the_ruler_forecasts_each_horizon_and_its_range(monkeypatch, ruler_parts):
    torch = pytest.importorskip("torch")
    arrays = the_ruler(monkeypatch, ruler_parts)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    rows = np.arange(0, feed.count, 3)
    x = standardised(learn[0], rows, feed)
    out = screen.Ruler(arrays, feed.device).forecast(
        torch.as_tensor(x, dtype=torch.float32)
    )
    assert set(out) == set(screen.VALUES) | set(screen.CHANCES) | {"low", "high"}
    for kind, (columns, names) in screen.KINDS.items():
        mine = x if columns is None else x[:, list(columns)]
        for k, name in enumerate(names):
            wanted = (
                arrays[f"{kind}_intercept"][:, k]
                + mine @ arrays[f"{kind}_beta"][:, :, k]
            )
            if name in screen.CHANCES:
                wanted = np.clip(wanted, 0, 1)
            np.testing.assert_allclose(out[name].numpy(), wanted, rtol=1e-4, atol=1e-5)
    width = np.maximum(out["size"].numpy(), screen.FLOOR)
    np.testing.assert_allclose(
        out["low"].numpy(),
        out["z"].numpy() + arrays["low"] * width,
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        out["high"].numpy(),
        out["z"].numpy() + arrays["high"] * width,
        rtol=1e-5,
        atol=1e-6,
    )


def test_the_range_s_points_are_where_the_learning_rows_fell(monkeypatch, ruler_parts):
    pytest.importorskip("torch")
    arrays = the_ruler(monkeypatch, ruler_parts)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    rows = screen.sample(feed.count, screen.RANGE_SAMPLE)
    x = standardised(learn[0], rows, feed)
    bare = {k: v for k, v in arrays.items() if k not in ("low", "high")}
    out = in_chunks(screen.Ruler(bare, feed.device).forecast, x, screen.CHUNK)
    t = tree_data.tree_targets(learn[1], rows, range(1, 65), feed.unit, learn[2])
    apart = (t["z"] - out["z"]) / np.maximum(out["size"], screen.FLOOR)
    apart[t["awake"] == 0] = np.nan
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        wanted = np.nanquantile(apart, [0.1, 0.9], axis=0)
    np.testing.assert_array_equal(arrays["low"], wanted[0])
    np.testing.assert_array_equal(arrays["high"], wanted[1])
    assert np.isfinite(arrays["low"][:60]).all() and np.isnan(arrays["low"][60:]).all()
    assert (arrays["low"][:60] < 0).all() and (arrays["high"][:60] > 0).all()


class StandIn:
    """Made-up forecasts of every horizon from six of the inputs, by a fixed rule of single
    products and sums, so they are the same made in chunks of any size."""

    def __init__(self, seed: int):
        import torch

        g = torch.Generator().manual_seed(seed)
        self.columns = torch.randperm(971, generator=g)[:6]
        self.w = torch.rand(6, generator=g) + 0.5

    def __call__(self, x, cost=None):
        import torch

        a = x[:, self.columns] * self.w
        h = torch.linspace(1, -1, screen.MOST)[None, :]
        z = a[:, :1] * h
        size = a[:, 2:3].abs() + 0.5 + 0 * h
        return {
            "z": z,
            "up": torch.sigmoid(a[:, 1:2] * h),
            "size": size,
            "worst": -size,
            "best": size,
            "low": z - size,
            "high": z + size,
            "market_move": a[:, 3:4] * h,
            "market_up": torch.sigmoid(a[:, 4:5] + h),
            "market_size": a[:, 5:6].abs() + 0 * h,
            "market_worst": -(a[:, 5:6].abs()) - h**2,
        }


def test_the_cuts_are_the_sample_s_strongest_and_tenths(monkeypatch, ruler_parts):
    pytest.importorskip("torch")
    small(monkeypatch)
    judge, feed = ruler_parts["judge"], ruler_parts["judge_feed"]
    rows = screen.sample(feed.count, screen.SAMPLE)
    stand_in = StandIn(1)
    found = screen.cuts(feed, rows, stand_in)
    out = in_chunks(stand_in, standardised(judge[0], rows, feed), screen.CHUNK)
    awake = np.arange(64)[None, :] <= judge[1]["left"][rows][:, None]
    size = np.where(awake, np.abs(out["z"]), np.nan)
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        wanted = np.nanquantile(size, 0.99, axis=0)
    np.testing.assert_array_equal(found["strongest"], wanted)
    inner = np.arange(1, 10) / 10
    for c in screen.CHANCES:
        chance = np.where(awake, out[c], np.nan)
        for b, (lo, hi) in enumerate(screen.BANDS):
            np.testing.assert_array_equal(
                found["tenths"][c][b], np.nanquantile(chance[:, lo - 1 : hi], inner)
            )


def test_the_karne_s_sums_are_each_pair_s_own(monkeypatch, ruler_parts):
    pytest.importorskip("torch")
    arrays = the_ruler(monkeypatch, ruler_parts)
    judge, feed = ruler_parts["judge"], ruler_parts["judge_feed"]
    ruler = screen.Ruler(arrays, feed.device)
    forecasters = {"stand-in": StandIn(2), "ruler": ruler.forecast}
    rows = screen.sample(feed.count, screen.SAMPLE)
    cut = {name: screen.cuts(feed, rows, f) for name, f in forecasters.items()}
    base = {c: arrays[f"base_{c}"] for c in screen.CHANCES}
    sums, tenths, days = screen.judged(
        feed, judge[0]["day"], forecasters, cut, base, log=quiet
    )
    every = np.arange(feed.count)
    t = tree_data.tree_targets(judge[1], every, range(1, 65), feed.unit, judge[2])
    x = standardised(judge[0], every, feed)
    forecasts = {
        name: in_chunks(f, x, screen.CHUNK // 2) for name, f in forecasters.items()
    }
    paid = judge[2].astype(np.float32).astype(np.float64)
    wanted, wanted_tenths = reference_sums(
        judge[0]["day"], t["awake"] > 0, t, t["apart"] * 1e4, paid, forecasts, cut, base
    )
    assert set(sums) == set(wanted)
    for key, value in wanted.items():
        np.testing.assert_allclose(
            sums[key], value, rtol=1e-9, atol=1e-9, err_msg=str(key)
        )
    assert set(tenths) == set(wanted_tenths)
    for key, value in wanted_tenths.items():
        np.testing.assert_allclose(
            tenths[key], value, rtol=1e-9, atol=1e-9, err_msg=str(key)
        )
    assert len(days) == 4 and sums[("n",)].sum() == (t["awake"] > 0).sum()
    assert sums[("stand-in", "signals")].sum() > 0


def test_the_tree_without_qqq_loses_only_qqq_s_moves(monkeypatch, ruler_parts):
    torch = pytest.importorskip("torch")
    import tree

    small(monkeypatch)
    feed = ruler_parts["feed"]
    blind = screen.WithoutQQQ(feed)
    index = torch.arange(0, 40)
    x, targets, paid = feed.batch(index, [1, 5])
    y, blind_targets, blind_paid = blind.batch(index, [1, 5])
    assert (y[:, list(screen.QQQ_COLUMNS)] == 0).all()
    others = np.setdiff1d(np.arange(971), screen.QQQ_COLUMNS)
    assert (
        torch.equal(y[:, others], x[:, others])
        and (x[:, list(screen.QQQ_COLUMNS)] != 0).any()
    )
    assert all(torch.equal(targets[k], blind_targets[k]) for k in targets)
    assert torch.equal(paid, blind_paid) and blind.count == feed.count
    g = torch.Generator().manual_seed(3)
    params = {  # a new tree forecasts nothing, whatever it sees: shaken, it answers its inputs
        k: v + 0.3 * torch.randn(v.shape, generator=g, dtype=v.dtype)
        for k, v in tree.init(g, torch.device("cpu")).items()
    }
    seen = screen.tree_forecaster(params, blind=True)(x)
    wanted = tree.forecast(params, y, range(1, 65))
    assert set(seen) == {
        "z",
        "up",
        "rise",
        "fall",
        "sized",
        "soft",
        "size",
        "worst",
        "best",
        "low",
        "high",
    }
    assert all(torch.equal(seen[k], wanted[k]) for k in seen)
    assert not torch.equal(
        x[:, list(screen.QQQ_COLUMNS)], y[:, list(screen.QQQ_COLUMNS)]
    )


def test_a_subset_is_its_rows_of_the_feed(monkeypatch, ruler_parts):
    torch = pytest.importorskip("torch")
    small(monkeypatch)
    feed = ruler_parts["feed"]
    rows = np.array([5, 70, 71, 300, 479])
    part = screen.Subset(feed, rows)
    assert part.count == 5 and part.device == feed.device
    x, targets, paid = part.batch(torch.tensor([4, 0, 2]), [1, 7])
    y, wanted, also = feed.batch(torch.as_tensor(rows[[4, 0, 2]]), [1, 7])
    assert torch.equal(x, y) and torch.equal(paid, also)
    assert set(targets) == set(wanted)
    assert all(torch.equal(targets[k], wanted[k]) for k in wanted)


def test_a_chance_is_pulled_toward_the_rate_of_up_by_its_band_s_scale(monkeypatch):
    torch = pytest.importorskip("torch")
    small(monkeypatch)  # four bands: 1-5, 6-15, 16-30 and 31-64 minutes
    rng = np.random.default_rng(5)
    out = {
        name: torch.as_tensor(rng.normal(size=(7, 64)), dtype=torch.float32)
        for name in ("up", "market_up", "z")
    }
    base = {"up": rng.uniform(0.3, 0.7, 64), "market_up": np.full(64, np.nan)}
    base["up"][3] = 0.0  # a rate of 0 is kept EDGE from it; no rate at all is one half
    scales = {"up": [0.5, 1.0, 0.01, 2.0], "market_up": [0.25] * 4}
    found = screen.calibrated(scales, base, torch.device("cpu"))(out)
    assert found["z"] is out["z"]  # values are left as they are
    band = np.repeat(np.arange(4), [5, 10, 15, 34])
    for c in screen.CHANCES:
        rate = np.clip(np.nan_to_num(base[c], nan=0.5), 1e-3, 1 - 1e-3)
        b = np.log(rate / (1 - rate))
        s = np.asarray(scales[c])[band]
        wanted = b + s * (out[c].numpy().astype(np.float64) - b)
        np.testing.assert_allclose(found[c].numpy(), wanted, rtol=1e-5, atol=1e-5)
    # at a scale of 1 the tree's own chance; at 0.01 nearly the rate; the order kept
    np.testing.assert_allclose(found["up"][:, 5:15], out["up"][:, 5:15], atol=1e-6)
    rate = np.clip(base["up"][15:30], 1e-3, 1 - 1e-3)
    assert (
        np.abs(found["up"][:, 15:30].numpy() - np.log(rate / (1 - rate))).max() < 0.05
    )
    for h in range(64):
        assert (
            np.argsort(found["up"][:, h].numpy()) == np.argsort(out["up"][:, h].numpy())
        ).all()


def judging_stand_in(seed: int):
    """A stand-in tree with the judge's and the pair's chances too, made by a fixed rule, and
    a count of the forecasts it made."""
    import torch

    stand_in, made = StandIn(seed), []

    def forecast(x, cost=None):
        made.append(1)
        out = stand_in(x)
        # from the scalars at the inputs' end, never padding: it varies by row and horizon
        a = torch.tanh(x[:, -11:].sum(dim=1, keepdim=True)) * torch.linspace(
            1, -1, screen.MOST
        )
        out |= {"rise": torch.sigmoid(a), "fall": torch.sigmoid(-2 * a)}
        out |= {"sized": torch.sigmoid(1.5 * a), "soft": torch.sigmoid(0.5 * a + 0.1)}
        if (
            cost is None
        ):  # as the tree's, a judge only where each row's round trip is given
            return out
        paid = torch.tanh(cost[:, None].to(a.dtype) / 10)
        return out | {
            "beyond_up": 0.3 + 0.2 * a - 0.1 * paid,
            "beyond_down": 0.3 - 0.1 * a,
        }

    return forecast, made


def test_five_views_of_the_direction_from_one_forecast_a_chunk(monkeypatch):
    torch = pytest.importorskip("torch")
    small(monkeypatch)
    forecast, made = judging_stand_in(4)
    tree_ = screen.cached(forecast)
    views = screen.views_of(tree_)
    assert set(views) == set(screen.VIEWS)
    x, cost = torch.randn(9, 971), torch.full((9,), 2.0)
    out = forecast(x, cost)
    made.clear()
    seen = {name: view(x, cost) for name, view in views.items()}
    assert len(made) == 1  # five views, one forecast
    assert torch.equal(seen["lean"]["z"], out["beyond_up"] - out["beyond_down"])
    assert torch.equal(seen["pair lean"]["z"], out["rise"] - out["fall"])
    assert torch.equal(seen["old lean"]["z"], 2 * out["up"] - 1)
    assert torch.equal(seen["sized lean"]["z"], 2 * out["sized"] - 1)
    assert torch.equal(seen["soft lean"]["z"], 2 * out["soft"] - 1)
    # each its own, so that none can stand in for another
    leans = [seen[n]["z"] for n in screen.VIEWS]
    assert all(not torch.equal(a, b) for a, b in itertools.combinations(leans, 2))
    assert all(set(found) == {"z"} for found in seen.values())
    tree_(x, cost)  # the same inputs: no new forecast
    assert len(made) == 1
    tree_(x, torch.full((9,), 2.0))  # the same rows, another round trip: a new one
    assert len(made) == 2
    tree_(x.clone(), cost)  # other inputs: a new one
    assert len(made) == 3
    assert "beyond_up" in screen.as_logits(forecast)(x, cost)  # the round trip passes
    assert "beyond_up" not in screen.as_logits(forecast)(x)


def test_a_view_judged_beside_its_tree_is_judged_as_alone(monkeypatch, ruler_parts):
    pytest.importorskip("torch")
    small(monkeypatch)
    judge, feed = ruler_parts["judge"], ruler_parts["judge_feed"]
    forecast, made = judging_stand_in(5)
    tree_ = screen.cached(forecast)
    together = {"tree": tree_} | screen.views_of(tree_)
    rows = screen.sample(feed.count, screen.SAMPLE)
    cut = {name: screen.cuts(feed, rows, f) for name, f in together.items()}
    base = {c: np.full(64, 0.5) for c in screen.CHANCES}
    made.clear()
    sums, _, _ = screen.judged(feed, judge[0]["day"], together, cut, base, quiet)
    chunks = -(-feed.count // (screen.CHUNK // 2))
    assert len(made) == chunks  # one forecast a chunk for the tree and its five views
    lean = screen.views_of(screen.cached(judging_stand_in(5)[0]))["lean"]
    alone, _, _ = screen.judged(
        feed, judge[0]["day"], {"lean": lean}, {"lean": cut["lean"]}, base, quiet
    )
    for key, value in alone.items():
        if key[0] == "lean":
            np.testing.assert_array_equal(value, sums[key], err_msg=str(key))
    assert sums[("lean", "signals")].sum() > 0


def test_the_tree_s_chances_are_scaled_before_they_become_chances(monkeypatch):
    torch = pytest.importorskip("torch")
    import tree

    assert screen.BY_SIZE == tree.BY_SIZE and screen.PAIR == tree.PAIR
    small(monkeypatch)
    g = torch.Generator().manual_seed(4)
    params = {  # shaken, so that a new tree forecasts something
        k: v + 0.3 * torch.randn(v.shape, generator=g, dtype=v.dtype)
        for k, v in tree.init(g, torch.device("cpu")).items()
    }
    x = torch.randn(40, 971, generator=g)
    base = {c: np.linspace(0.4, 0.6, 64) for c in screen.CHANCES}
    calibrate = screen.calibrated(
        {c: [0.5, 0.2, 1.5, 0.01] for c in screen.CHANCES}, base, torch.device("cpu")
    )
    raw = tree.forward(params, x, range(1, 65))
    wanted = calibrate(raw)
    seen = screen.tree_forecaster(params, calibrate=calibrate)(x)
    for c in screen.CHANCES:
        assert torch.equal(seen[c], torch.sigmoid(wanted[c]))
        assert not torch.equal(seen[c], torch.sigmoid(raw[c]))
    for v in ("z", "size", "worst", "best", "low", "high", "market_move"):
        assert torch.equal(seen[v], raw[v])
    logits = screen.tree_logits(params, calibrate)(x)
    assert all(torch.equal(logits[c], wanted[c]) for c in screen.CHANCES)
    plain = screen.tree_forecaster(params)(x)  # without scales, tree.forecast's own
    expected = tree.forecast(params, x, range(1, 65))
    assert set(plain) == set(expected)
    assert all(torch.equal(plain[k], expected[k]) for k in expected)
    # given each row's round trip, the judge's chances too, as tree.forecast gives them
    cost = 20 * torch.rand(40, generator=g)
    judged = screen.tree_forecaster(params)(x, cost)
    expected = tree.forecast(params, x, range(1, 65), cost)
    assert set(judged) == set(plain) | set(screen.JUDGE_CHANCES) == set(expected)
    assert all(torch.equal(judged[k], expected[k]) for k in expected)
    scaled = screen.tree_forecaster(params, calibrate=calibrate)(x, cost)
    for c in screen.JUDGE_CHANCES:  # the scales are up's and QQQ's alone
        assert torch.equal(scaled[c], expected[c])


def test_each_scale_s_loss_on_the_quarter_is_each_pair_s_own(monkeypatch, ruler_parts):
    pytest.importorskip("torch")
    small(monkeypatch)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    quarter = np.flatnonzero(learn[0]["day"] >= screen.CHECK_FROM.toordinal())
    rng = np.random.default_rng(8)
    base = {c: rng.uniform(0.4, 0.6, 64) for c in screen.CHANCES}
    base["up"][62:] = np.nan  # no learning row awake there
    stand_in = StandIn(3)
    losses, pairs = screen.scale_losses(feed, quarter, screen.as_logits(stand_in), base)
    out = in_chunks(
        screen.as_logits(stand_in), standardised(learn[0], quarter, feed), 3
    )
    t = tree_data.tree_targets(learn[1], quarter, range(1, 65), feed.unit, learn[2])
    awake = t["awake"] > 0
    np.testing.assert_array_equal(pairs, awake.sum(axis=0))
    grid = np.array((0.0, *screen.SCALES))
    assert set(losses) == set(screen.CHANCES)
    for c in screen.CHANCES:
        rate = np.clip(np.nan_to_num(base[c], nan=0.5), 1e-3, 1 - 1e-3)
        b = np.log(rate / (1 - rate))
        logit = b + grid[:, None, None] * (out[c] - b)  # [scales, rows, horizons]
        lost = np.logaddexp(0.0, logit) - logit * t[c]
        wanted = np.where(awake, lost, 0.0).sum(axis=1)
        assert losses[c].shape == (201, 64)
        np.testing.assert_allclose(losses[c], wanted, rtol=1e-5, atol=1e-4)
        at_rate = np.where(awake, np.logaddexp(0.0, b) - b * t[c], 0.0).sum(axis=0)
        np.testing.assert_allclose(losses[c][0], at_rate, rtol=1e-5, atol=1e-4)
    assert pairs[60:].sum() == 0 and pairs[:60].min() > 0


def stood(feed, epochs: int, seed: int | None = None) -> list[dict]:
    """The tree after each epoch, as tree.learning learns it on `feed`: copies of its weights
    as they stood and of their average."""
    import tree

    steps = tree.learning(feed, screen.DECAY, screen.SEEDS[0] if seed is None else seed)
    next(steps)
    found = []
    for _ in range(epochs):
        params, average = next(steps)
        found.append({"last": screen.copied(params), "average": screen.copied(average)})
    return found


def ensemble_stood(feed, epochs: int) -> list[dict]:
    """The ensemble after each epoch: for each way, its members' weights in the order of
    SEEDS, each as tree.learning learns it with its own seed."""
    each = [stood(feed, epochs, seed) for seed in screen.SEEDS]
    return [
        {way: [member[e][way] for member in each] for way in screen.WAYS}
        for e in range(epochs)
    ]


def two_seeds(monkeypatch) -> None:
    """An ensemble of two members, seeds 1 and 2, so that the tests run in seconds."""
    monkeypatch.setattr(screen, "SEEDS", (1, 2))


def stopped_right(losses: list[dict], epochs: int) -> bool:
    """Whether learning ran as long as it should: to `epochs`, or until PATIENCE epochs in a
    row brought no new least, and not one epoch further."""
    totals = [
        min(sum(e[way][p] for p in screen.CHOSEN_BY) for way in screen.WAYS)
        for e in losses
    ]
    since, least = 0, math.inf
    for i, total in enumerate(totals):
        since = 0 if total < least else since + 1
        least = min(least, total)
        if since >= screen.PATIENCE:
            return i == len(totals) - 1
    return len(totals) == epochs


def test_the_ensemble_s_epochs_and_way_are_chosen_on_the_quarter_then_it_learns_on_all_rows(
    monkeypatch, ruler_parts
):
    torch = pytest.importorskip("torch")
    import tree

    small(monkeypatch)
    tiny_tree(monkeypatch)
    two_seeds(monkeypatch)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    check = learn[0]["day"] >= screen.CHECK_FROM.toordinal()
    before, quarter = np.flatnonzero(~check), np.flatnonzero(check)
    assert len(quarter) == 120 and len(before) == 360
    calls, real = [], tree.learning

    def learning(f, decay, seed):
        calls.append((f, decay, seed))
        return real(f, decay, seed)

    monkeypatch.setattr(tree, "learning", learning)
    clock = {}
    base = rates(9)
    members, found = screen.learned_tree(feed, check, 3, base, log=quiet, clock=clock)
    # each seed first on the rows before the quarter, then each on all of them
    assert [c[1:] for c in calls] == [(screen.DECAY, 1), (screen.DECAY, 2)] * 2
    for f, _, _ in calls[:2]:
        assert isinstance(f, screen.Subset)
        assert np.array_equal(f.rows.numpy(), before)
    assert all(f is feed for f, _, _ in calls[2:])
    assert found["seeds"] == [1, 2]
    assert found["run"] == len(found["check"]) and stopped_right(found["check"], 3)
    assert (found["epochs"], found["way"]) == screen.kept_choice(found["check"])
    assert found["average"] == tree.AVERAGE
    monkeypatch.setattr(tree, "learning", real)
    states = ensemble_stood(screen.Subset(feed, before), found["run"])
    for state, losses in zip(states, found["check"], strict=True):
        for way in screen.WAYS:  # the ensemble's loss on the quarter, as it then stood
            assert losses[way] == screen.sample_losses(
                feed, quarter, screen.tree_logits(state[way])
            )
    # the scales, chosen on the quarter by the ensemble of the epoch and way kept, and one
    # tree's by its first member alone
    chooser = states[found["epochs"] - 1][found["way"]]
    assert found["scales"] == screen.chosen_scales(
        *screen.scale_losses(feed, quarter, screen.tree_logits(chooser), base)
    )
    assert found["one"] == screen.chosen_scales(
        *screen.scale_losses(feed, quarter, screen.tree_logits(chooser[:1]), base)
    )
    assert found["one"] != found["scales"]
    assert set(found["scales"]) == set(screen.CHANCES)
    wanted = ensemble_stood(feed, found["epochs"])[-1][found["way"]]
    assert len(members) == 2
    for member, mine in zip(members, wanted, strict=True):
        assert all(torch.equal(member[k], mine[k]) for k in mine)
    assert not torch.equal(members[0]["kutbit.eye"], members[1]["kutbit.eye"])
    assert set(clock) == {"choose", "check", "scales", "refit"}
    with pytest.raises(ValueError, match="before"):
        screen.learned_tree(feed, np.zeros(len(check), dtype=bool), 1, base, log=quiet)


def test_the_ensemble_learns_again_for_the_epoch_and_way_kept(monkeypatch, ruler_parts):
    torch = pytest.importorskip("torch")
    small(monkeypatch)
    tiny_tree(monkeypatch)
    two_seeds(monkeypatch)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    check = learn[0]["day"] >= screen.CHECK_FROM.toordinal()
    quarter = np.flatnonzero(check)
    seen = []

    base = rates(9)
    every = ensemble_stood(feed, 2)
    states = ensemble_stood(screen.Subset(feed, np.flatnonzero(~check)), 2)

    def scales_by(state):
        return screen.chosen_scales(
            *screen.scale_losses(feed, quarter, screen.tree_logits(state), base)
        )

    for way, other in (("average", "last"), ("last", "average")):

        def first(losses, way=way):  # the choice here, whatever the quarter said
            seen.append(len(losses))
            return 1, way

        monkeypatch.setattr(screen, "kept_choice", first)
        members, found = screen.learned_tree(feed, check, 2, base, log=quiet)
        assert seen[-1] == 2 and (found["epochs"], found["way"]) == (1, way)
        for member, mine, theirs in zip(
            members, every[0][way], every[0][other], strict=True
        ):
            assert all(torch.equal(member[k], v) for k, v in mine.items())
            assert not torch.equal(member["kutbit.eye"], theirs["kutbit.eye"])
        # the scales of the ensemble as it stood after the first epoch, not after the second
        assert found["scales"] == scales_by(states[0][way])
        assert found["scales"] != scales_by(states[1][way])
        assert found["one"] == scales_by(states[0][way][:1])


def test_an_ensemble_forecasts_its_members_mean(monkeypatch):
    torch = pytest.importorskip("torch")
    import tree

    small(monkeypatch)
    g = torch.Generator().manual_seed(6)
    members = [  # shaken, so that each forecasts something of its own
        {
            k: v + 0.3 * torch.randn(v.shape, generator=g, dtype=v.dtype)
            for k, v in tree.init(g, torch.device("cpu")).items()
        }
        for _ in range(3)
    ]
    x = torch.randn(30, 971, generator=g)
    hs = range(1, 65)
    each = [tree.forward(m, x, hs) for m in members]
    found = screen.forward_of(members, x, hs)
    assert set(found) == set(each[0])
    for (
        k
    ) in found:  # added up in their order, then divided by three: the logits averaged
        assert torch.equal(found[k], (each[0][k] + each[1][k] + each[2][k]) / 3)
    one = screen.forward_of(members[:1], x, hs)  # one member: its own, bit for bit
    assert all(torch.equal(one[k], each[0][k]) for k in one)
    base = {c: np.linspace(0.4, 0.6, 64) for c in screen.CHANCES}
    calibrate = screen.calibrated(
        {c: [0.5, 0.2, 1.5, 0.01] for c in screen.CHANCES}, base, torch.device("cpu")
    )
    seen = screen.tree_forecaster(members, calibrate=calibrate)(x)
    wanted = calibrate(found)
    for c in screen.CHANCES:
        assert torch.equal(seen[c], torch.sigmoid(wanted[c]))
    assert torch.equal(seen["z"], found["z"]) and torch.equal(seen["low"], found["low"])
    logits = screen.tree_logits(members, calibrate)(x)
    assert all(torch.equal(logits[c], wanted[c]) for c in screen.CHANCES)
    assert screen.members_of(members[0]) == [members[0]]


def test_learning_stops_once_the_quarter_goes_patience_epochs_without_a_new_least(
    monkeypatch, ruler_parts
):
    pytest.importorskip("torch")
    small(monkeypatch)
    tiny_tree(monkeypatch)
    feed, learn = ruler_parts["feed"], ruler_parts["learn"]
    check = learn[0]["day"] >= screen.CHECK_FROM.toordinal()

    def told(*totals):  # the quarter's totals in turn: the weights, then their average
        said = iter(totals)

        def sample_losses(f, rows, forecaster):
            total = next(said)
            return {
                part: total / len(screen.CHOSEN_BY) for part in screen.CHOSEN_BY
            } | {"market_up": 0.7}

        return sample_losses

    # a new least at epoch 1, none at 2, a new one at 3, which starts the wait again, none
    # at 4 and 5: it stops after 5, two epochs after the last new least
    monkeypatch.setattr(
        screen,
        "sample_losses",
        told(3.0, 3.1, 3.1, 3.2, 2.9, 3.0, 3.0, 3.05, 2.95, 3.0, 1.0, 1.0),
    )
    _, found = screen.learned_tree(feed, check, 9, rates(9), log=quiet)
    assert found["run"] == 5 and len(found["check"]) == 5
    assert (found["epochs"], found["way"]) == (3, "last")
    # a new least every epoch, but only by the average: it learns all the epochs it may
    monkeypatch.setattr(
        screen, "sample_losses", told(3.0, 2.9, 3.05, 2.8, 3.1, 2.7, 3.2, 2.6)
    )
    _, found = screen.learned_tree(feed, check, 4, rates(9), log=quiet)
    assert found["run"] == 4 and (found["epochs"], found["way"]) == (4, "average")


def test_screen_and_tree_agree_on_the_market_s_columns():
    pytest.importorskip("torch")
    import tree

    assert screen.MARKET_COLUMNS == tree.MARKET_COLUMNS and screen.INPUTS == tree.INPUTS
    assert screen.PAIR == tree.PAIR
    assert screen.QUANTILES == tree.QUANTILES and screen.MOST == tree.MOST


def rates(seed: int) -> dict:
    """Made-up rates of up at the small screen's 64 horizons, none at the last four."""
    rng = np.random.default_rng(seed)
    found = {c: rng.uniform(0.45, 0.55, 64) for c in screen.CHANCES}
    for rate in found.values():
        rate[60:] = np.nan
    return found


def tiny_tree(monkeypatch) -> None:
    import tree

    for name, value in {
        "EYE": 8,
        "STATE": 4,
        "IDENTITY": 4,
        "LINE": 4,
        "SPECIAL": 4,
        "MARKET_EYE": 4,
        "MARKET_STATE": 4,
        "MARKET_IDENTITY": 4,
        "MARKET_LINE": 4,
        "MARKET_SPECIAL": 4,
        "BATCH": 64,
        "HORIZONS_A_BATCH": 8,
    }.items():
        monkeypatch.setattr(tree, name, value)


def test_the_screen_end_to_end_learns_the_tree_as_tree_learning_does(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    small(monkeypatch)
    tiny_tree(monkeypatch)
    two_seeds(monkeypatch)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    learn, judge = learning_tables(), judged_tables()
    record, learned = screen.screened(learn, judge, epochs=2, log=quiet)
    feed, _ = screen.feeds(learn, judge)
    kept, way = record["tree"]["epochs"], record["tree"]["way"]
    members = learned["members"]
    again = ensemble_stood(feed, kept)[-1][way]
    for member, mine in zip(members, again, strict=True):
        assert all(torch.equal(member[k], mine[k]) for k in mine)
    assert kept in (1, 2) and len(record["tree"]["check"]) == 2
    assert record["settings"]["seeds"] == [1, 2]
    assert record["tree"]["run"] == 2 and way in screen.WAYS
    assert record["settings"]["patience"] == 2
    assert record["settings"]["ways"] == ["last", "average"]
    _, judge_feed = screen.feeds(learn, judge)
    picked = screen.sample(judge_feed.count, screen.SAMPLE)
    assert learned["scales"] == screen.scales_of(record["tree"]["scales"])
    base = {c: learned["arrays"][f"base_{c}"] for c in screen.CHANCES}
    calibrate = screen.calibrated(learned["scales"], base, torch.device("cpu"))
    assert record["judged_loss"]["tree"] == screen.sample_losses(
        judge_feed, picked, screen.tree_logits(members, calibrate)
    )
    assert (
        record["judged_loss"]["tree"]["up"]
        != screen.sample_losses(judge_feed, picked, screen.tree_logits(members))["up"]
    )  # the scales were used
    # one tree: the first member alone, with its own scales
    alone = screen.calibrated(
        screen.scales_of(record["tree"]["one"]), base, torch.device("cpu")
    )
    assert record["judged_loss"]["one tree"] == screen.sample_losses(
        judge_feed, picked, screen.tree_logits(members[:1], alone)
    )
    assert record["judged_loss"]["one tree"] != record["judged_loss"]["tree"]
    # in the karne, each forecaster's Brier score at each horizon is its own, pair by pair
    every = torch.arange(judge_feed.count)
    x, _ = judge_feed.inputs.batch(every)
    target = judge_feed.targets(every, range(1, 65))
    awake = target["awake"] > 0
    for name, judged_as in (
        ("tree", screen.tree_forecaster(members, calibrate=calibrate)),
        ("one tree", screen.tree_forecaster(members[:1], calibrate=alone)),
    ):
        p = judged_as(x)["up"].double()
        missed = torch.where(awake, (p - target["up"]) ** 2, 0.0).sum(dim=0)
        brier = (missed / awake.sum(dim=0)).numpy()
        np.testing.assert_allclose(
            record["karne"]["forecasters"][name]["up"]["loss"][:60],
            brier[:60],
            rtol=1e-5,
            err_msg=name,
        )
    assert all(len(s) == 4 for s in learned["scales"].values())
    assert record["settings"]["scales"] == [0.01, 2.0, 200]
    ruler = screen.Ruler(learned["arrays"], torch.device("cpu"))
    assert record["judged_loss"]["ruler"] == screen.sample_losses(
        judge_feed, picked, screen.as_logits(ruler.forecast)
    )
    k = record["karne"]
    assert k["days"] == 4 and k["pairs"][0] == 240 and k["pairs"][63] == 0
    assert set(k["margins"]) == {
        "tree over ruler",
        "tree over base",
        "ruler over base",
        "tree over one tree",
        "one tree over ruler",
        "lean over old lean",
        "lean over pair lean",
        "lean over ruler",
        "pair lean over old lean",
        "sized lean over old lean",
        "soft lean over old lean",
        "sized lean over ruler",
        "soft lean over ruler",
    }
    assert set(k["forecasters"]) == {"tree", "one tree", "ruler", *screen.VIEWS}
    for pair in (
        "lean over old lean",
        "sized lean over old lean",
        "soft lean over ruler",
    ):
        assert set(k["margins"][pair]) == {"z"}  # a view is only a return
    assert set(record["judged_loss"]["tree"]) >= {
        "rise",
        "fall",
        "beyond",
        "sized",
        "soft",
    }
    assert not {"beyond", "sized", "soft"} & set(record["judged_loss"]["ruler"])
    for part in ("sized", "soft"):  # the epochs were chosen by them too
        assert all(part in e["last"] for e in record["tree"]["check"])
    assert np.isfinite(
        k["margins"]["tree over ruler"]["z"]["mean"][:59]
    ).all()  # 2+ a day
    assert record["rows"] == {
        "learning": 480,
        "judged": 240,
        "before": 360,
        "quarter": 120,
    }
    assert set(record["timing"]) == {
        "load",
        "moments",
        "fits",
        "choice",
        "range",
        "choose",
        "check",
        "scales",
        "refit",
        "cuts",
        "karne",
    }
    assert record["gpu_peak_gb"] is None  # on the CPU
    found = screen.verdict(k)
    # and three for each of the three leans, in each of the four bands
    assert found["checked"] == 2 * (4 + 1) * 4 + 2 * 4 + 3 * 3 * 4
    record |= {
        "run_utc": "2026-12-01 10:00",
        "code": screen.fingerprint(),
        "verdict": found,
    }
    path = screen.write(tmp_path, "placebo", record)
    assert "The placebo" in path.read_text()
    screen.keep(tmp_path, "2026-12-01 10:00", learned)
    back = screen.kept(tmp_path, "2026-12-01 10:00", torch.device("cpu"))
    assert len(back["members"]) == 2
    for theirs, mine in zip(back["members"], members, strict=True):
        assert all(torch.equal(theirs[k], mine[k]) for k in mine)
    assert all(
        np.array_equal(back["arrays"][k], v, equal_nan=True)
        for k, v in learned["arrays"].items()
    )
    assert back["scales"] == learned["scales"]
    with pytest.raises(SystemExit, match="not the latest screen's"):
        screen.kept(tmp_path, "2026-12-01 11:00", torch.device("cpu"))


def test_the_tree_without_qqq_is_judged_beside_the_screen_s(monkeypatch):
    torch = pytest.importorskip("torch")
    small(monkeypatch)
    tiny_tree(monkeypatch)
    two_seeds(monkeypatch)
    monkeypatch.setattr(screen, "EPOCHS", 1)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    learn, judge = learning_tables(), judged_tables()
    first, learned = screen.screened(learn, judge, epochs=1, log=quiet)
    given, real = [], screen.calibrated

    def calibrated(scales, base, device):  # which scales each forecaster is given
        given.append(scales)
        return real(scales, base, device)

    monkeypatch.setattr(screen, "calibrated", calibrated)
    record = screen.blind_screened(learn, judge, learned, log=quiet)
    # the screen's tree with the screen's scales, the tree without QQQ with its own
    assert given == [learned["scales"], screen.scales_of(record["tree"]["scales"])]
    k = record["karne"]
    assert set(k["forecasters"]) == {"tree", "without QQQ", "ruler"}
    assert "market_move" not in k["forecasters"]["without QQQ"]
    assert set(k["margins"]["without QQQ over tree"]) == set(screen.SPECS)
    assert record["tree"]["epochs"] == 1 and len(record["tree"]["check"]) == 1
    feed, _ = screen.feeds(learn, judge)  # it learned without QQQ's moves, bit for bit
    way = record["tree"]["way"]
    blind = ensemble_stood(screen.WithoutQQQ(feed), 1)[0][way]
    for member, mine in zip(record["members"], blind, strict=True):
        assert all(torch.equal(member[k], mine[k]) for k in mine)
    # its scales chosen on the quarter by its own ensemble, which never saw QQQ's moves
    check = learn[0]["day"] >= screen.CHECK_FROM.toordinal()
    states = ensemble_stood(
        screen.Subset(screen.WithoutQQQ(feed), np.flatnonzero(~check)), 1
    )
    base = {c: learned["arrays"][f"base_{c}"] for c in screen.CHANCES}
    found = screen.scale_losses(
        screen.WithoutQQQ(feed),
        np.flatnonzero(check),
        screen.tree_logits(states[0][way]),
        base,
    )
    assert record["tree"]["scales"] == screen.chosen_scales(*found)
    # and the screen's tree beside it, with the screen's own scales, judged as the screen did
    np.testing.assert_array_equal(
        k["forecasters"]["tree"]["up"]["loss"],
        first["karne"]["forecasters"]["tree"]["up"]["loss"],
    )
