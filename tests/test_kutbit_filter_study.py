"""The study of a filter before the direction's eye (research/kutbit/filter_study.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_filter_study.py
"""

import html
import importlib.util
import json
import math
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fs = loaded("kutbit_filter_study", HERE / "filter_study.py")
screen, skill = fs.screen, fs.skill
CHANNELS, SCALARS = fs.CHANNELS, fs.SCALARS
KNOBS = fs.knobs()


def quiet(*_):
    pass


def rows_with(rng, count: int) -> np.ndarray:
    """Inputs that repeat one another within a channel, as minutes do, one never varying."""
    shared = rng.normal(size=(count, 1, 8))
    window = 0.6 * shared + rng.normal(size=(count, 120, 8)) * np.arange(1, 9)
    x = np.concatenate([window.reshape(count, 960), rng.normal(size=(count, 11))], 1)
    x[:, 967] = 3.0
    return x


def moments(x: np.ndarray, z: np.ndarray):
    return skill.Moments(len(x), x.sum(0), x.T @ x, x.T @ z, z.sum(0))


@pytest.fixture(scope="module")
def sample():
    """1,500 rows with an edge on two knobs' inputs, at every horizon asked."""
    rng = np.random.default_rng(3)
    x = rows_with(rng, 1500)
    x[:, KNOBS["apart 0-9"]] += rng.normal(size=(1500, 10))
    edge = -0.02 * x[:, KNOBS["apart 0-9"]].sum(1) + 0.12 * x[:, KNOBS["vix"]].sum(1)
    z = edge[:, None] + rng.normal(size=(1500, 45)) + 0.1
    return SimpleNamespace(x=x, z=z, m=moments(x, z))


# --- the settings and the filters -----------------------------------------------------------


def test_the_settings():
    es = loaded("kutbit_experts_screen_for_filter", HERE / "experts_screen.py")
    assert fs.ASKED == es.ASKED == (16, 60)  # the one number of the experts' screen
    assert fs.HORIZONS == tuple(range(16, 61))
    assert (fs.LEARN_YEAR, fs.JUDGE_YEAR) == (2016, 2017)
    assert fs.JUDGE_YEAR < screen.JUDGE_YEAR == 2018  # never read
    assert fs.CHECK_FROM == date(2016, 10, 1)
    assert fs.ARMS == ("all", "last30", "knobs") and fs.QUESTION == "knobs over all"
    assert fs.PAIRS == (("knobs", "all"), ("knobs", "last30"), ("last30", "all"))
    assert fs.BANDS == ((16, 30), (31, 60))
    assert fs.PROOF == 2.0 and fs.PLACEBO_T == 3.0
    assert list(fs.PENALTIES) == sorted(fs.PENALTIES)
    assert fs.PRICES[0] == 0.7 and list(fs.PRICES) == sorted(fs.PRICES, reverse=True)


def test_the_knobs_hold_every_input_once():
    assert len(KNOBS) == 8 * 12 + 11 == 107
    held = np.concatenate(list(KNOBS.values()))
    assert sorted(held) == list(range(971))
    for name in SCALARS:
        assert KNOBS[name].tolist() == [960 + SCALARS.index(name)]
    # the window's minutes are in order, the oldest first, each with its eight channels
    for channel, ago, minutes in (
        ("apart", "0-9", range(110, 120)),
        ("move", "110-119", range(10)),
        ("vwap", "20-29", range(90, 100)),
    ):
        found = KNOBS[f"{channel} {ago}"]
        assert (found // 8).tolist() == list(minutes)
        assert set(found % 8) == {CHANNELS.index(channel)}


def test_the_filter_by_hand_is_what_the_expert_last30_sees():
    torch = pytest.importorskip("torch")
    experts = importlib.import_module("experts")
    each = experts.seen(torch.eye(971))["last30"]  # a row for each input
    assert np.flatnonzero(each.abs().sum(1).numpy()).tolist() == fs.by_hand().tolist()
    assert len(fs.by_hand()) == 251


def test_the_inputs_on_one_scale(sample):
    corr, cross, over = fs.one_scale(sample.m)
    spread = sample.x.std(axis=0)
    live = np.flatnonzero(np.arange(971) != 967)
    np.testing.assert_allclose(over[live], 1 / spread[live], rtol=1e-9)
    standard = (sample.x - sample.x.mean(0))[:, live] / spread[live]
    np.testing.assert_allclose(
        corr[np.ix_(live, live)], standard.T @ standard / 1500, atol=1e-9
    )
    about = sample.z - sample.z.mean(0)
    np.testing.assert_allclose(cross[live], standard.T @ about / 1500, atol=1e-9)
    assert over[967] == 0 and not corr[967].any() and not cross[967].any()


# --- the knobs ------------------------------------------------------------------------------


def test_where_no_input_repeats_another_the_knobs_are_worked_by_hand():
    rng = np.random.default_rng(5)
    parts = [slice(0, 4), slice(4, 5), slice(5, 14)]
    cross = rng.normal(size=(14, 3))
    cross[4] = [0.3, 0.0, 0.4]  # its pull is 0.5 and its toll 0.5: closed
    left, b = cross.copy(), np.zeros((14, 3))
    fs.settled(np.eye(14), left, b, parts, [1.0, 1.0, 1.0], 0.5)
    for part, size in zip(parts, (4, 1, 9), strict=True):
        pull = np.linalg.norm(cross[part])
        kept = max(0.0, 1 - 0.5 * math.sqrt(size) / pull)
        np.testing.assert_allclose(b[part], kept * cross[part], atol=1e-12)
    assert not b[4].any() and b[0].any() and b[5].any()
    np.testing.assert_allclose(left, cross - b, atol=1e-12)


@pytest.fixture(scope="module")
def solved(sample):
    """The knobs at three prices, with the weights on the inputs' own scale."""
    closing = fs.closing_price(sample.m)
    prices = [closing * p for p in (0.95, 0.4, 0.15)]
    corr, cross, over = fs.one_scale(sample.m)
    spread = np.where(over > 0, 1 / np.where(over > 0, over, 1), 0)
    ridges = fs.filtered(sample.m, prices)
    return [
        SimpleNamespace(
            price=p, ridge=r, b=r.beta * spread[:, None], corr=corr, c=cross
        )
        for p, r in zip(prices, ridges, strict=True)
    ]


def test_no_change_to_any_knob_helps(solved):
    """The group lasso's conditions: what an open knob leaves unexplained pulls along its
    weights exactly as hard as the price; what a closed one leaves pulls no harder."""
    counts = []
    for s in solved:
        left = s.c - s.corr @ s.b
        shut = 0
        for name, g in KNOBS.items():
            toll, size = s.price * math.sqrt(len(g)), np.linalg.norm(s.b[g])
            if size > 0:
                np.testing.assert_allclose(
                    left[g], toll * s.b[g] / size, atol=2e-5, err_msg=name
                )
            else:
                shut += 1
                assert np.linalg.norm(left[g]) <= toll + 2e-5
        counts.append(107 - shut)
    assert 1 <= counts[0] < counts[1] < counts[2] < 107  # cheaper, so more of them open


def test_a_knob_and_the_weights_behind_it_share_the_price_evenly(solved):
    """The knob form of the same thing: with each knob at √|b|, a ridge on the inputs times
    their knobs, each group paying the price times its root size, gives weights A of that same
    size, and knob times A is b."""
    for s in solved:
        w, toll = np.zeros(971), np.zeros(971)
        for g in KNOBS.values():
            w[g] = math.sqrt(np.linalg.norm(s.b[g]))
            toll[g] = s.price * math.sqrt(len(g))
        behind = np.linalg.solve(
            w[:, None] * s.corr * w + np.diag(toll), w[:, None] * s.c
        )
        np.testing.assert_allclose(w[:, None] * behind, s.b, atol=2e-5)
        for g in KNOBS.values():
            assert np.linalg.norm(behind[g]) == pytest.approx(w[g][0], abs=2e-2)


def test_the_forecast_is_on_the_inputs_as_given(sample, solved):
    s = solved[1]
    mean, spread = sample.x.mean(0), sample.x.std(0)
    standard = (sample.x - mean) / np.where(spread > 1e-9, spread, 1)
    wanted = sample.z.mean(0) + standard @ s.b
    np.testing.assert_allclose(s.ridge(sample.x), wanted, atol=1e-7)
    assert not s.ridge.beta[967].any()


def test_the_closing_price_is_the_least_that_closes_every_knob(sample):
    closing = fs.closing_price(sample.m)
    shut, ajar = fs.filtered(sample.m, [closing * 1.0001, closing * 0.999])
    assert not shut.beta.any()
    assert fs.opened(fs.openings(sample.m, shut)) == 0
    assert fs.opened(fs.openings(sample.m, ajar)) == 1


def test_a_path_from_the_dearest_price_ends_where_a_fresh_start_does(sample, solved):
    fresh = fs.filtered(sample.m, [solved[2].price])[0]
    np.testing.assert_allclose(fresh.beta, solved[2].ridge.beta, atol=2e-5)


def test_how_far_each_knob_is_open(sample, solved):
    found = fs.openings(sample.m, solved[1].ridge)
    size = {k: math.sqrt(np.linalg.norm(solved[1].b[g])) for k, g in KNOBS.items()}
    assert found == pytest.approx({k: v / max(size.values()) for k, v in size.items()})
    # the edge was put on the last ten minutes of `apart` and on the VIX
    assert sorted(found, key=found.get)[-2:] in (
        ["vix", "apart 0-9"],
        ["apart 0-9", "vix"],
    )


def test_knobs_that_never_settle_are_refused(sample, monkeypatch):
    monkeypatch.setattr(fs, "SWEEPS", 1)
    with pytest.raises(RuntimeError, match="did not settle in 1 sweeps"):
        fs.filtered(sample.m, [fs.closing_price(sample.m) * 0.3])


def test_the_two_ridges_are_skill_s_on_what_each_sees(sample):
    every, some = (fs.fits(arm, sample.m, (0.1, 30.0)) for arm in ("all", "last30"))
    seen = fs.by_hand()
    cut = moments(sample.x[:, seen], sample.z)
    for k, penalty in enumerate((0.1, 30.0)):
        whole, part = skill.fit(sample.m, penalty), skill.fit(cut, penalty)
        np.testing.assert_allclose(every[k].beta, whole.beta, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(every[k].intercept, whole.intercept, rtol=1e-9)
        np.testing.assert_allclose(some[k].beta[seen], part.beta, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(
            some[k](sample.x), part(sample.x[:, seen]), atol=1e-7
        )
        assert not np.delete(some[k].beta, seen, axis=0).any()
    shares, closing = (0.5, 0.3), fs.closing_price(sample.m)
    wanted = fs.filtered(sample.m, [closing * p for p in shares])
    for a, b in zip(fs.fits("knobs", sample.m, shares), wanted, strict=True):
        assert np.array_equal(a.beta, b.beta)


def test_on_any_rows_a_knob_is_open_at_a_share_of_their_own_closing_price():
    """A price carried over as a number would close them all on rows that hold less chance."""
    rng = np.random.default_rng(12)
    x, z = rows_with(rng, 3000), rng.normal(size=(3000, 45))
    few, all_of_them = moments(x[:1000], z[:1000]), moments(x, z)
    for m in (few, all_of_them):
        ridge = fs.fits("knobs", m, (0.999,))[0]
        assert fs.opened(fs.openings(m, ridge)) == 1
    carried = fs.filtered(all_of_them, [0.999 * fs.closing_price(few)])[0]
    assert not carried.beta.any()


# --- the measures ---------------------------------------------------------------------------


def test_the_one_number_the_bands_and_the_quarters():
    rng = np.random.default_rng(8)
    days = np.array(
        [date(2017, m, d).toordinal() for m in (3, 4, 7, 12) for d in (5, 6, 7)]
    )
    values = rng.normal(size=(12, 45))
    values[4, 10] = np.nan  # a day with no correlation at one horizon
    found = fs.summary(values, days)

    def wanted(part):
        each = np.nanmean(part, axis=1)
        return each.mean(), each.mean() / (each.std(ddof=1) / math.sqrt(len(each)))

    def same(x, part):
        assert (x["mean"], x["t"]) == pytest.approx(wanted(part)) and x["n"] == len(
            part
        )

    same(found, values)
    same(found["bands"][0], values[:, :15])  # 16 to 30 minutes
    same(found["bands"][1], values[:, 15:])  # 31 to 60
    assert list(found["quarters"]) == ["2017 Q1", "2017 Q2", "2017 Q3", "2017 Q4"]
    for q, start in zip(found["quarters"].values(), range(0, 12, 3), strict=True):
        same(q, values[start : start + 3])


@pytest.mark.parametrize(
    ("scores", "kept"),
    [
        ([0.1, 0.3, 0.2], 1),
        ([0.3, 0.3], 0),
        ([math.nan, -0.1], 1),
        ([math.nan] * 2, 0),
    ],
)
def test_the_dial_kept_scored_highest(scores, kept):
    assert fs.best(scores) == kept


class Feed:
    """Rows already standardised, with their moves, as the study asks a feed for them."""

    def __init__(self, x, z, left):
        import torch

        self.device = torch.device("cpu")
        self.left = torch.as_tensor(left)
        self.x, self.z = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(z)
        self.inputs = SimpleNamespace(batch=lambda index: (self.x[index], None))

    def targets(self, index, horizons):
        assert tuple(horizons) == fs.HORIZONS
        return {"z": self.z[index]}


def test_each_day_s_correlation_pair_by_pair(monkeypatch, sample):
    pytest.importorskip("torch")
    monkeypatch.setattr(screen, "CHUNK", 7)
    rng = np.random.default_rng(6)
    left = rng.integers(40, 90, 400)
    day = np.sort(rng.integers(736000, 736005, 400))
    feed = Feed(sample.x[:400], sample.z[:400], left)
    rows = fs.asked_rows(feed)
    assert rows.tolist() == np.flatnonzero(left >= 59).tolist()  # an hour is left
    m = fs.moments_of(feed, rows)
    x, z = sample.x[rows].astype(np.float32).astype(np.float64), sample.z[rows]
    assert m.n == len(rows)
    np.testing.assert_allclose(m.q, x.T @ x, rtol=1e-9)
    np.testing.assert_allclose(m.r, x.T @ z, atol=1e-6)
    ridges = {
        name: skill.Ridge(rng.normal(size=45), 0.01 * rng.normal(size=(971, 45)))
        for name in ("one", "two")
    }
    found = fs.by_day(feed, rows, day, ridges)
    assert found["days"].tolist() == np.unique(day[rows]).tolist()
    for name, ridge in ridges.items():
        f, y = ridge(x), z - z.mean(0)
        f = f - f.mean(0)
        for i, d in enumerate(found["days"]):
            mine = day[rows] == d
            top = (f[mine] * y[mine]).sum(0)
            below = np.sqrt((f[mine] ** 2).sum(0) * (y[mine] ** 2).sum(0))
            np.testing.assert_allclose(found[name][i], top / below, atol=1e-5)


# --- the study ------------------------------------------------------------------------------


def planted(seed: int, year: int, months, edge: float):
    """A session's rows on three days of each month, with an edge on two knobs' inputs."""
    rng = np.random.default_rng(seed)
    day = np.repeat(
        [date(year, m, d).toordinal() for m in months for d in (4, 11, 18)], 150
    )
    x = rng.normal(size=(len(day), 971)).astype(np.float32)
    signal = -x[:, KNOBS["apart 0-9"]].sum(1) + x[:, KNOBS["vwap 10-19"]].sum(1)
    z = edge * signal[:, None] + rng.normal(size=(len(day), 45))
    return {"day": day}, Feed(x, z, np.full(len(day), 80))


def studied(monkeypatch, edge: float):
    learn_net, learn = planted(1, 2016, range(1, 13), edge)
    judge_net, judge = planted(2, 2017, range(1, 13), edge)
    monkeypatch.setattr(screen, "feeds", lambda *_: (learn, judge))
    monkeypatch.setattr(fs, "PENALTIES", (0.1, 3.0, 100.0))
    return fs.studied((learn_net,), (judge_net,), quiet)


def test_the_filter_finds_the_inputs_that_matter(monkeypatch):
    pytest.importorskip("torch")
    r = studied(monkeypatch, 0.05)
    found = r["knobs"]["2016"]
    # the two with an edge open, and every other stays closed
    assert {k for k, v in found.items() if v > 0} == {"apart 0-9", "vwap 10-19"}
    m = r["margins"]
    assert m["knobs over all"]["t"] > 5 and m["knobs over last30"]["t"] > 2
    assert r["levels"]["knobs"]["mean"] > 0.15 and r["levels"]["knobs"]["n"] == 36
    assert fs.answered(r) == "knobs"


def test_where_nothing_can_be_known_the_filter_finds_nothing(monkeypatch):
    pytest.importorskip("torch")
    r = studied(monkeypatch, 0.0)
    v = fs.verdict(r)
    assert v["passed"] and v["checked"] == 18
    assert fs.answered(r) == "all"


def test_the_dials_are_chosen_on_the_last_quarter_and_judged_on_the_year_after(
    monkeypatch,
):
    pytest.importorskip("torch")
    asked = {"moments": [], "days": [], "fits": []}
    moments_of, by_day, fits = fs.moments_of, fs.by_day, fs.fits

    def spied_moments(feed, rows):
        m = moments_of(feed, rows)
        asked["moments"].append((len(feed.x), rows, m))
        return m

    def spied_days(feed, rows, day, forecasts):
        found = by_day(feed, rows, day, forecasts)
        asked["days"].append(({date.fromordinal(d) for d in day[rows]}, forecasts))
        return found

    def spied_fits(arm, m, dials):
        asked["fits"].append((arm, m.n, tuple(dials)))
        return fits(arm, m, dials)

    monkeypatch.setattr(fs, "moments_of", spied_moments)
    monkeypatch.setattr(fs, "by_day", spied_days)
    monkeypatch.setattr(fs, "fits", spied_fits)
    r = studied(monkeypatch, 0.05)
    before, quarter, judged = (len(rows) for _, rows, _ in asked["moments"])
    assert (before, quarter, judged) == (27 * 150, 9 * 150, 36 * 150)
    assert r["rows"] == {"before": before, "quarter": quarter, "judged": judged}
    # the settings are tried by fits on the rows before October, on the days from then on
    tried, kept = asked["days"]
    assert {(d.year, d.month) for d in tried[0]} == {(2016, m) for m in (10, 11, 12)}
    assert {(d.year, d.month) for d in kept[0]} == {(2017, m) for m in range(1, 13)}
    assert len(tried[1]) == 3 + 3 + 12 and set(kept[1]) == set(fs.ARMS)
    first, final, last = asked["fits"][:3], asked["fits"][3:6], asked["fits"][6:]
    assert [(a, n) for a, n, _ in first] == [(a, before) for a in fs.ARMS]
    assert [(a, n) for a, n, _ in final] == [(a, before + quarter) for a in fs.ARMS]
    assert [d for _, _, d in first] == [fs.PENALTIES, fs.PENALTIES, fs.PRICES]
    for arm, (_, _, dials) in zip(fs.ARMS, final, strict=True):
        c = r["chosen"][arm]
        assert c["kept"] == int(np.nanargmax(c["scores"]))
        assert dials[-1] == c["dials"][c["kept"]]
        whole = asked["moments"][0][2] + asked["moments"][1][2]
        wanted = fits(arm, whole, c["dials"][: c["kept"] + 1])[-1]
        assert np.array_equal(kept[1][arm].beta, wanted.beta)
    # for information: the filter at the same share, learned on the judged year's rows instead
    after, prices = asked["moments"][2][2], r["chosen"]["knobs"]["dials"]
    later = fits("knobs", after, prices[: r["chosen"]["knobs"]["kept"] + 1])[-1]
    assert r["knobs"]["2017"] == fs.openings(after, later) != r["knobs"]["2016"]
    assert r["knobs"]["2016"] == fs.openings(whole, kept[1]["knobs"])
    assert [(a, n) for a, n, _ in last] == [("knobs", judged)]
    # each setting's score is its forecast's own on the quarter
    again = by_day(*planted_quarter(tried[1]))
    for arm in fs.ARMS:
        for k, score in enumerate(r["chosen"][arm]["scores"]):
            assert score == pytest.approx(
                fs.one_number(again[f"{arm} {k}"])["mean"], nan_ok=True
            )


def planted_quarter(forecasts):
    net, feed = planted(1, 2016, range(1, 13), 0.05)
    late = np.flatnonzero(net["day"] >= date(2016, 10, 1).toordinal())
    return feed, late, net["day"], forecasts


def test_on_made_up_sessions_the_study_reads_the_curve_s_own_moves(monkeypatch):
    pytest.importorskip("torch")
    helpers = loaded(
        "kutbit_screen_tests_for_filter",
        Path(__file__).parent / "test_kutbit_screen.py",
    )
    helpers.screen = screen
    learn = helpers.joined(
        helpers.made_up(1, 2016, 6, length=140),
        helpers.made_up(2, 2016, 3, length=140, start=date(2016, 10, 3)),
    )
    judge = helpers.made_up(3, 2017, 5, length=140)
    monkeypatch.setattr(
        screen.net_harness,
        "device",
        lambda: importlib.import_module("torch").device("cpu"),
    )
    monkeypatch.setattr(fs, "PENALTIES", (1.0, 50.0))
    monkeypatch.setattr(fs, "PRICES", (0.8, 0.6))
    r = fs.studied(learn, judge, quiet)
    # the arm on every input, worked again from the rows: skill's ridge at the penalty kept
    feeds = screen.feeds(learn, judge)
    x, z, day = [], [], []
    for (net, curve, cost), feed in zip((learn, judge), feeds, strict=True):
        rows = np.flatnonzero(curve["left"] >= 59)
        targets = screen.tree_data.tree_targets(curve, rows, fs.HORIZONS, 1.0, cost)
        assert targets["awake"].all()
        index = importlib.import_module("torch").as_tensor(rows)
        x.append(feed.inputs.batch(index)[0].numpy().astype(np.float64))
        z.append(targets["z"])
        day.append(net["day"][rows])
    penalty = fs.PENALTIES[r["chosen"]["all"]["kept"]]
    f = skill.fit(moments(x[0], z[0]), penalty)(x[1])
    each = [
        skill.daily_correlation(f[:, j], z[1][:, j], day[1])["mean"] for j in range(45)
    ]
    assert r["levels"]["all"]["mean"] == pytest.approx(np.mean(each), abs=1e-5)
    assert r["levels"]["all"]["n"] == 5 and r["rows"]["judged"] == 5 * 80


# --- the verdict, the rules and the page ----------------------------------------------------


def record_with(**t) -> dict:
    """A record whose every measure has a t of 1, but those named."""

    def found(name):
        def one(where):
            value = t.get(f"{name.replace(' ', '_')}{where}", 1.0)
            return {"mean": math.copysign(0.0123, value), "t": value, "n": 250}

        return one("") | {
            "bands": [one("_16"), one("_31")],
            "quarters": {f"2017 Q{q}": one(f"_q{q}") for q in (1, 2, 3, 4)},
        }

    opening = {name: 0.0 for name in KNOBS} | {"apart 0-9": 1.0, "vix": 0.37}
    return {
        "settings": {"learn": 2016, "judge": 2017},
        "levels": {arm: found(arm) for arm in fs.ARMS},
        "margins": {f"{a} over {b}": found(f"{a} over {b}") for a, b in fs.PAIRS},
        "knobs": {
            "2016": opening,
            "2017": opening | {"vix": 0.0, "gap": 0.52, "left": 0.004},
        },
        "chosen": {
            "all": {"dials": [0.1, 1000.0], "scores": [0.004, 0.0077], "kept": 1},
            "last30": {"dials": [0.1, 3.0], "scores": [0.0061, 0.005], "kept": 0},
            "knobs": {"dials": [0.05], "scores": [math.nan], "kept": 0},
        },
        "run_utc": "2026-12-26 08:00",
    }


@pytest.mark.parametrize(
    "name", [*fs.ARMS, *(f"{a} over {b}".replace(" ", "_") for a, b in fs.PAIRS)]
)
@pytest.mark.parametrize("where", ["", "_16", "_31"])
def test_the_placebo_fails_where_anything_reaches_three(name, where):
    for t, passed in ((2.99, True), (3.0, False), (-3.0, False), (math.nan, True)):
        v = fs.verdict(record_with(**{name + where: t}))
        assert v["passed"] is passed and v["checked"] == 18
        assert len(v["reached"]) == (not passed)
    assert fs.verdict(record_with(**{name + where: -2.5}))["largest"][1] == -2.5


@pytest.mark.parametrize(
    ("over_all", "over_hand", "answer"),
    [
        (2.0, 0.1, "knobs"),
        (1.99, 3.0, "all"),
        (-4.0, 3.0, "all"),
        (math.nan, 1.0, "all"),
        (2.5, -0.1, "last30"),
    ],
)
def test_the_rules_set_before_the_run(over_all, over_hand, answer):
    r = record_with(knobs_over_all=over_all, knobs_over_last30=over_hand)
    assert fs.answered(r) == answer
    words = {
        "knobs": "get the knobs",
        "last30": "get the simple cut",
        "all": "keep every input",
    }
    assert words[answer] in fs.said(r)
    assert sum(w in fs.said(r) for w in words.values()) == 1


def test_the_page_shows_the_answer_the_numbers_and_the_knobs():
    r = record_with(knobs_over_all=2.31, knobs_over_last30=1.4, last30_31=-1.7)
    placebo = record_with(all_16=2.8)
    placebo["verdict"] = fs.verdict(placebo)
    text = fs.page(placebo, r)
    assert html.escape(fs.said(r)) in text and "t +2.31" in text
    assert "−0.0123 (−1.7)" in text or "-0.0123 (-1.7)" in text
    head = [
        "",
        "16-60 min",
        "16-30 min",
        "31-60 min",
        *(f"2017 Q{q}" for q in range(1, 5)),
    ]
    assert "".join(f"<th class=num>{h}</th>" for h in head[1:]) in text
    cells = text[text.index("the last 30 minutes, by hand</td>") :].split("</tr>")[0]
    found = [
        float(c.split("(")[1].split(")")[0].replace("−", "-"))
        for c in cells.split("<td class=num>")[1:]
    ]
    assert found == [1.0, 1.0, -1.7, 1.0, 1.0, 1.0, 1.0]
    assert "learned on 2016: 2 of 107 knobs open" in text
    assert "learned on 2017 instead: 3 open, 1 of them in both years" in text
    assert ">&lt;0.01<" in text and ">0.00<" not in text  # barely open is not closed
    row = text[text.index("<td>apart</td>") :].split("</tr>")[0]
    assert row.count("<td class=num") == 12 and row.split("</td>")[1].endswith(">1.00")
    assert row.count(">·<") == 11
    assert ">0.37<" in text and ">0.52<" in text and "60%, transparent" in text
    # each setting in a row, the arms side by side, the one kept marked in each
    dials = text[text.index(">setting</th>") :].split("</table>")[0].split("<tr>")
    assert [c.split("</t")[0] for c in dials[0].split("<th class=num>")[1:]] == [
        *fs.ARMS
    ]
    found = [
        [c.split("</td>")[0] for c in r.split("<td class=num>")[1:]] for r in dials[1:]
    ]
    assert found[0][:2] == ["0.1: +0.0040", "0.1: +0.0061 kept"]
    assert found[0][2].startswith("0.05: ") and found[0][2].endswith(" kept")
    assert found[1] == ["1000: +0.0077 kept", "3: +0.0050", ""]
    assert "The placebo passed: of 18 measures" in text and "t +2.80" in text
    # a placebo that failed says so, and nothing of the real prices is there
    placebo["verdict"] = fs.verdict(record_with(knobs=3.4))
    failed = fs.page(placebo, None)
    assert "so the real prices were not read: knobs, 16-60 min (t +3.40)" in failed
    assert "On real prices" not in failed


def test_the_real_prices_wait_for_the_placebo_and_2018_is_never_read(
    monkeypatch, tmp_path, capsys
):
    asked = []

    def tables(data, source, years):
        asked.append((source, years))
        return source

    monkeypatch.setattr(screen, "tables", tables)
    walks = {"t": 3.2}
    monkeypatch.setattr(
        fs,
        "studied",
        lambda learn, judge: record_with(
            **({"knobs": walks["t"]} if learn == "random" else {"knobs_over_all": 2.4})
        ),
    )
    with pytest.raises(SystemExit, match="the placebo failed"):
        fs.main([str(tmp_path)])
    folder = tmp_path / "kutbit" / "filter"
    assert asked == [("random", (2016,)), ("random", (2017,))]
    assert [p.name for p in sorted(folder.iterdir())] == ["filter.html", "placebo.json"]
    assert "were not read" in (folder / "filter.html").read_text()

    walks["t"] = 1.0
    asked.clear()
    fs.main([str(tmp_path)])
    assert asked == [
        (source, (year,)) for source in ("random", "real") for year in (2016, 2017)
    ]
    kept = json.loads(next(folder.glob("study-*.json")).read_text())
    assert kept["source"] == "real" and kept["margins"]["knobs over all"]["t"] == 2.4
    assert json.loads((folder / "placebo.json").read_text())["verdict"]["passed"]
    assert "get the knobs" in capsys.readouterr().out
    assert "On real prices" in (folder / "filter.html").read_text()
