"""The screen of the initiative (research/kutbit/initiative_screen.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_initiative_screen.py
"""

import copy
import html
import importlib.util
import json
import math
import re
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


isc = loaded("kutbit_initiative_screen", HERE / "initiative_screen.py")
screen, ini = isc.screen, isc.initiative
experts_screen, crossfit = isc.experts_screen, isc.crossfit
CHANNELS, SCALARS = ini.CHANNELS, ini.SCALARS
helpers = loaded(
    "kutbit_screen_tests_for_the_initiative",
    Path(__file__).parent / "test_kutbit_screen.py",
)
helpers.screen = screen
WIDE, WIDTH = len(isc.HORIZONS), 1 + len(ini.KNOBS)
PRICES = {
    "stock": {"level": 0.9, "power": 0.5, "days": 144},
    "etf": {"level": 1.1, "power": 0.1, "days": 144},
}
CHOSEN = {"epochs": 1, "way": "average"}


def quiet(*_):
    pass


# --- the settings ---------------------------------------------------------------------------


def test_the_settings():
    assert isc.ASKED == (16, 60) and isc.QUESTION == ("arbiter", "simple")
    assert isc.PAIRS == (
        ("arbiter", "simple"),
        ("arbiter", "word"),
        ("simple", "word"),
    )
    assert isc.WHATS == ("net", "gross", "net_bps", "gross_bps")
    assert isc.IN_R == ("net", "gross") and isc.KINDS == ("best", "own")
    assert len(isc.TRAITS) == 8
    assert set(isc.KNOB_NAMES) == set(ini.KNOBS) and set(isc.MARKS) == set(ini.RULES)
    # writing them leaves the screen's records valid
    assert not set(isc.CODE) & set(screen.CODE)
    assert set(isc.fingerprint()) == {*screen.CODE, *isc.CODE}
    assert isc.settings()["knobs"] == list(ini.KNOBS)


def test_the_horizons_of_a_span():
    assert [isc.HORIZONS[i] for i in isc.at((16, 60))] == list(range(16, 61))
    assert [isc.HORIZONS[i] for i in isc.at((61, 120))] == list(range(65, 121, 5))
    whole = np.concatenate([isc.at(band) for band in screen.BANDS])
    assert whole.tolist() == list(range(WIDE))


# --- the measures ---------------------------------------------------------------------------


def trades_drawn(seed: int, days: int = 40) -> tuple[dict, dict]:
    """Made-up trades of the three rules: the sums an exam keeps, by day and horizon, and the
    trades themselves at the horizons ASKED, as (day, gross, paid, gross_bps, paid_bps)."""
    rng = np.random.default_rng(seed)
    sums, listed = {"looks": np.full((days, WIDE), 50.0)}, {}
    asked = set(isc.at(isc.ASKED))
    for r, rule in enumerate(ini.RULES):
        for kind in isc.KINDS:
            n = rng.poisson(1.5, (days, WIDE)) * (rng.random((days, 1)) < 0.8)
            each = {
                k: np.zeros((days, WIDE))
                for k in ("gross", "paid", "gross_bps", "paid_bps")
            }
            for d in range(days):
                luck = rng.normal(0, 0.3)  # a day's trades go together
                for h in range(WIDE):
                    for _ in range(n[d, h]):
                        trade = {
                            "gross": luck + 0.1 * r + rng.normal(),
                            "paid": rng.uniform(0.05, 0.2),
                            "gross_bps": 20 * luck + rng.normal(0, 30),
                            "paid_bps": rng.uniform(1, 5),
                        }
                        for name, v in trade.items():
                            each[name][d, h] += v
                        if h in asked:
                            listed.setdefault((rule, kind), []).append(
                                (d, *trade.values())
                            )
            sums |= {(rule, kind, name): found for name, found in each.items()}
            sums[(rule, kind, "trades")] = n.astype(float)
    return sums, {k: np.array(v) for k, v in listed.items()}


def test_what_a_trade_brought_and_its_t_with_the_days_as_clusters():
    sums, listed = trades_drawn(1)
    for (rule, kind), found in listed.items():
        day, gross, paid, gross_bps, paid_bps = found.T
        for what, each in (
            ("gross", gross),
            ("net", gross - paid),
            ("gross_bps", gross_bps),
            ("net_bps", gross_bps - paid_bps),
        ):
            mine = isc.a_trade(sums, rule, kind, what, isc.ASKED)
            assert mine["mean"] == pytest.approx(each.mean(), rel=1e-9)
            pulls = [each[day == d].sum() for d in range(40)]
            t = sum(pulls) / math.sqrt(sum(p**2 for p in pulls))
            assert mine["t"] == pytest.approx(t, rel=1e-9)
            assert mine["a_day"] == pytest.approx(len(day) / 40)


def test_a_margin_and_its_t_with_the_days_as_clusters():
    sums, listed = trades_drawn(2)
    for a, b in isc.PAIRS:
        found = isc.margin(sums, a, b, "net", isc.ASKED)
        # each trade about the mean of both rules' trades, the second rule's turned over, and
        # weighed so that together they are the margin; each day's sum is its pull
        nets = {r: np.subtract(*listed[(r, "best")].T[1:3]) for r in (a, b)}
        alike = np.concatenate(list(nets.values())).mean()
        pulls = np.zeros(40)
        for rule, sign in ((a, 1), (b, -1)):
            day = listed[(rule, "best")][:, 0].astype(int)
            np.add.at(pulls, day, sign * (nets[rule] - alike) / len(day))
        assert found["mean"] == pytest.approx(nets[a].mean() - nets[b].mean(), rel=1e-9)
        assert pulls.sum() == pytest.approx(found["mean"], rel=1e-9)
        assert found["t"] == pytest.approx(pulls.sum() / math.sqrt((pulls**2).sum()))
    same = isc.margin(sums, "simple", "simple", "net", isc.ASKED)
    assert same["mean"] == 0 and math.isnan(same["t"])


def test_a_margin_s_t_is_as_large_as_chance_makes_it():
    """Two rules that trade the same days and differ by nothing: the t's spread is about one."""
    rng, ts = np.random.default_rng(3), []
    for _ in range(400):
        luck = rng.normal(0, 1, (60, 1))
        sums = {}
        for rule in isc.QUESTION:
            n = rng.poisson(4.0, (60, WIDE)).astype(float)
            sums[(rule, "best", "trades")] = n
            sums[(rule, "best", "gross")] = n * luck + rng.normal(
                0, 3, n.shape
            ) * np.sqrt(n)
        ts.append(isc.margin(sums, *isc.QUESTION, "gross", isc.ASKED)["t"])
    assert np.std(ts) == pytest.approx(1.0, abs=0.12)
    assert abs(np.mean(ts)) < 0.2


def test_a_rule_without_a_trade_has_no_margin():
    sums, _ = trades_drawn(4)
    sums[("arbiter", "best", "trades")][:] = 0
    found = isc.margin(sums, "arbiter", "simple", "net", isc.ASKED)
    assert math.isnan(found["mean"]) and math.isnan(found["t"])
    assert not isc.ahead(
        isc.summary(
            sums
            | {("traits", w): np.zeros((1, 8)) for w in ("every look", *ini.RULES)}
            | {("chosen", w): np.zeros((1, 1)) for w in ("every look", *ini.RULES)}
        )
    )


def test_the_days_that_hold_half_of_the_trades():
    assert isc.half_days(np.array([1.0, 1.0, 1.0, 1.0])) == 2
    assert isc.half_days(np.array([0.0, 7.0, 1.0, 1.0, 1.0])) == 1
    assert (
        isc.half_days(np.array([3.0, 4.0, 2.0, 1.0])) == 2
    )  # 4 is short of 5, 4 + 3 is not


def test_the_promises_kept_in_each_tenth_of_the_trust():
    rng = np.random.default_rng(5)
    trust, m, z = rng.normal(size=(3, 20, 7, 30))  # days, tenths used, looks
    z += 0.5 * m
    tenths = np.zeros((20, 10, 3))
    tenths[:, :7] = np.stack([trust * m**2, m * z, m**2], axis=-1).sum(axis=2)
    found = isc.promises(tenths)
    assert len(found) == 10
    for t in range(7):
        weight = m[:, t] ** 2
        assert found[t]["given"] == pytest.approx(
            (trust[:, t] * weight).sum() / weight.sum()
        )
        kept = (m[:, t] * z[:, t]).sum() / weight.sum()
        pulls = (m[:, t] * (z[:, t] - kept * m[:, t])).sum(axis=1)
        assert found[t]["kept"] == pytest.approx(kept)
        assert found[t]["error"] == pytest.approx(
            math.sqrt((pulls**2).sum()) / weight.sum()
        )
    assert math.isnan(found[8]["given"]) and math.isnan(found[8]["kept"])


# --- with PyTorch: every look by hand -------------------------------------------------------


def as_they_are(found, seed: int):
    """Made-up tables whose scalars and headlines are of the kinds the initiative reads: a VIX
    a day, an ETF or a stock a session, whole headlines."""
    net, curve, paid = found
    rng = np.random.default_rng(seed)
    session = np.cumsum(net["minute"] == 0) - 1
    many = session[-1] + 1
    _, day = np.unique(net["day"], return_inverse=True)
    net = {k: v.copy() for k, v in net.items()}
    n = len(session)
    net["channels"][:, CHANNELS.index("news")] = np.log1p(rng.poisson(0.1, n))
    for name, each in (
        ("vix", np.log(rng.uniform(10, 35, day.max() + 1))[day]),
        ("etf", (rng.random(many) < 0.4)[session]),
        ("news_before", np.log1p(rng.poisson(1.0, many))[session]),
        ("beta", rng.uniform(0.5, 1.5, many)[session]),
    ):
        net["scalars"][:, SCALARS.index(name)] = each
    return net, curve, paid


STARTS = ((2016, 1, 4), (2016, 7, 5), (2017, 1, 4), (2017, 7, 5))


def learning_tables(sessions: int = 5):
    """Sessions of an hour in each half-year, the first half-year's second instrument with
    sessions of three and a half hours, so that the longer bands are awake too."""
    parts = [
        helpers.made_up(i, start[0], sessions, start=date(*start))
        for i, start in enumerate(STARTS, start=1)
    ] + [
        helpers.made_up(9 + i, start[0], 1, length=211, start=date(*start))
        for i, start in enumerate(STARTS)
    ]
    return as_they_are(helpers.joined(*parts), seed=21)


def judged_tables(sessions: int = 4):
    parts = (
        helpers.made_up(5, 2018, sessions),
        helpers.made_up(6, 2018, 1, length=211),
    )
    return as_they_are(helpers.joined(*parts), seed=22)


def tiny(monkeypatch) -> None:
    """Small trees, two to an ensemble, on the CPU, chunks of 97 rows, and an arbiter that
    learns from the fifteen days of three half-years."""
    torch = pytest.importorskip("torch")
    helpers.tiny_tree(monkeypatch)
    helpers.two_seeds(monkeypatch)
    monkeypatch.setattr(screen, "SAMPLE", 300)
    monkeypatch.setattr(screen, "RANGE_SAMPLE", 200)
    monkeypatch.setattr(screen, "CHUNK", 97)
    monkeypatch.setattr(ini, "LEAST_DAYS", 15)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))


def drawn_trees(seeds=(1, 2), size: float = 0.12) -> list[dict]:
    """Trees whose weights are drawn, the last layers too, so that they say something."""
    import torch
    import tree

    members = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        params = tree.init(generator, torch.device("cpu"))
        members.append(
            {
                k: v.detach() + size * torch.randn(v.shape, generator=generator)
                for k, v in params.items()
            }
        )
    return members


@pytest.fixture
def desk_and_groups(monkeypatch):
    """The learning rows' desk, and two groups of its rows with trees and weights of their own;
    a few rows are in neither."""
    tiny(monkeypatch)
    table = learning_tables()
    feed, _ = screen.feeds(table, judged_tables())
    charge = isc.day_costs.charges(table[2], table[0], PRICES)
    desk = isc.Desk(feed, table[0], charge)
    rng = np.random.default_rng(7)
    weights = [
        {rule: rng.normal(0.3, 0.2, (6, WIDTH)) for rule in ini.RULES} for _ in range(2)
    ]
    rows = np.arange(feed.count)
    groups = [
        isc.Group(rows[rows % 3 == 0], drawn_trees((1, 2)), weights[0]),
        isc.Group(rows[rows % 3 == 1], drawn_trees((3, 4)), weights[1]),
    ]
    return table, charge, desk, groups


def looks_by_hand(table, charge, groups, desk, usual=None) -> list[dict]:
    """Every awake look of the groups' rows, one at a time, from what the trees say of its row
    and what came of it, reckoned in plain Python."""
    import torch

    situation = ini.situation(table[0], charge)
    days = np.unique(table[0]["day"])
    found = []
    for group in groups:
        index = torch.as_tensor(group.rows)
        x, _ = desk.feed.inputs.batch(index)
        said = {k: v.numpy() for k, v in ini.opinion(group.members, x).items()}
        came = {k: v.numpy() for k, v in ini.outcomes(desk.feed, index).items()}
        for i, row in enumerate(group.rows):
            for j, h in enumerate(isc.HORIZONS):
                if not came["awake"][i, j]:
                    continue
                band = int(ini.band_of((h,))[0])
                knobs = np.array(
                    [*situation[row], *(said[k][i, j] for k in ini.PAIR_KNOBS)]
                )
                look = {
                    "row": row,
                    "day": int(np.searchsorted(days, table[0]["day"][row])),
                    "h": j,
                    "band": band,
                    "knobs": knobs,
                    "promise": said["promise"][i, j],
                    "risk": said["risk"][i, j],
                    "z": came["z"][i, j],
                    "bps": came["apart"][i, j] * 1e4,
                    "usual": came["usual"][i, j] * 1e4,
                    "cost": charge[row],
                }
                if usual is not None:
                    turned = (knobs - usual["mean"][band]) / usual["swing"][band]
                    look["dials"] = np.array([1.0, *np.clip(turned, -3, 3)])
                    size, risk = abs(look["promise"]), look["risk"]
                    look["value"], look["trust"] = {}, {}
                    for rule, w in group.weights.items():
                        t = float(w[band] @ look["dials"])
                        look["trust"][rule] = t
                        look["value"][rule] = (
                            t * size - look["cost"] / look["usual"]
                        ) / risk
                found.append(look)
    return found


def test_each_knob_s_usual_is_its_band_s(desk_and_groups):
    table, charge, desk, groups = desk_and_groups
    rows = np.arange(0, desk.count, 2)
    found = isc.usual_knobs(desk, groups, rows)
    looks = [
        look
        for look in looks_by_hand(table, charge, groups, desk)
        if look["row"] % 2 == 0
    ]
    for band in range(6):
        knobs = np.array([look["knobs"] for look in looks if look["band"] == band])
        if not len(knobs):  # nothing awake: no usual, and a swing of one
            assert not found["mean"][band].any() and (found["swing"][band] == 1).all()
            continue
        assert found["mean"][band] == pytest.approx(knobs.mean(axis=0), abs=1e-6)
        assert found["swing"][band] == pytest.approx(knobs.std(axis=0), abs=1e-5)
    assert {look["band"] for look in looks} == {0, 1, 2, 3, 4, 5}


def test_a_day_s_lessons_are_its_looks_added_up(desk_and_groups):
    table, charge, desk, groups = desk_and_groups
    usual = isc.usual_knobs(desk, groups, np.arange(0, desk.count, 2))
    xx, xy = isc.taught(desk, groups, usual)
    wanted_xx, wanted_xy = np.zeros_like(xx), np.zeros_like(xy)
    for look in looks_by_hand(table, charge, groups, desk, usual):
        seen = look["promise"] * look["dials"]
        wanted_xx[look["day"], look["band"]] += np.outer(seen, seen)
        wanted_xy[look["day"], look["band"]] += seen * look["z"]
    assert xx == pytest.approx(wanted_xx, rel=1e-5, abs=1e-4)
    assert xy == pytest.approx(wanted_xy, rel=1e-5, abs=1e-4)


def test_the_exam_is_every_look_added_up(desk_and_groups):
    """The marks from the sample's looks, then each rule's trades, traits and tenths, against
    the looks one at a time."""
    table, charge, desk, groups = desk_and_groups
    usual = isc.usual_knobs(desk, groups, np.arange(0, desk.count, 2))
    sample = np.arange(0, desk.count, 5)
    marked = isc.marks(desk, groups, usual, sample)
    looks = looks_by_hand(table, charge, groups, desk, usual)
    picked = [look for look in looks if look["row"] % 5 == 0]
    for rule in ini.RULES:
        for j in range(WIDE):
            values = [look["value"][rule] for look in picked if look["h"] == j]
            if values:
                wanted = np.quantile(values, 0.99)
                assert marked["cut"][rule][j] == pytest.approx(wanted, rel=1e-5)
            else:
                assert math.isnan(marked["cut"][rule][j])
    asked = set(isc.at(isc.ASKED))
    trusts = [look["trust"]["arbiter"] for look in picked if look["h"] in asked]
    assert marked["edges"] == pytest.approx(
        np.quantile(trusts, np.arange(1, 10) / 10), abs=1e-6
    )

    sums = isc.sat(desk, groups, usual, marked)
    days = len(desk.days)
    wanted = {"looks": np.zeros((days, WIDE)), "tenths": np.zeros((days, 10, 3))}
    for who in ("every look", *ini.RULES):
        wanted[("traits", who)], wanted[("chosen", who)] = (
            np.zeros((1, 8)),
            np.zeros((1, 1)),
        )
    for rule in ini.RULES:
        for kind in isc.KINDS:
            for what in ("trades", "gross", "paid", "gross_bps", "paid_bps"):
                wanted[(rule, kind, what)] = np.zeros((days, WIDE))
    vix = SCALARS.index("vix")
    for look in looks:
        d, j, row = look["day"], look["h"], look["row"]
        unit = look["risk"] * look["usual"]
        gross = math.copysign(1, look["promise"]) * look["bps"]
        wanted["looks"][d, j] += 1
        traits = [
            table[0]["scalars"][row, vix] >= math.log(20),
            table[0]["minute"][row] < 30,
            look["knobs"][4] == 1,
            look["knobs"][3] > 1e-6,
            look["usual"],
            look["cost"],
            abs(look["promise"]),
            look["risk"],
        ]
        if j in asked:
            wanted[("traits", "every look")][0] += traits
            wanted[("chosen", "every look")] += 1
            tenth = int(np.searchsorted(marked["edges"], look["trust"]["arbiter"]))
            m = look["promise"]
            wanted["tenths"][d, tenth] += (
                look["trust"]["arbiter"] * m**2,
                m * look["z"],
                m**2,
            )
        for rule in ini.RULES:
            best = look["value"][rule] >= marked["cut"][rule][j]
            for kind, trades in (("best", best), ("own", look["value"][rule] > 0)):
                if trades:
                    wanted[(rule, kind, "trades")][d, j] += 1
                    wanted[(rule, kind, "gross")][d, j] += gross / unit
                    wanted[(rule, kind, "paid")][d, j] += look["cost"] / unit
                    wanted[(rule, kind, "gross_bps")][d, j] += gross
                    wanted[(rule, kind, "paid_bps")][d, j] += look["cost"]
            if best and j in asked:
                wanted[("traits", rule)][0] += traits
                wanted[("chosen", rule)] += 1
    assert set(sums) == set(wanted)
    for key, found in sums.items():
        assert found == pytest.approx(wanted[key], rel=1e-5, abs=1e-5), key
    for rule in ini.RULES:  # there is something to compare
        assert sums[(rule, "best", "trades")].sum() > 100
        assert 0 < sums[(rule, "own", "trades")].sum() < sums["looks"].sum()


def test_marks_read_no_return(desk_and_groups):
    """The marks are the same whatever the prices do after each entry."""
    _, _, desk, groups = desk_and_groups
    usual = isc.usual_knobs(desk, groups, np.arange(0, desk.count, 2))
    sample = np.arange(0, desk.count, 5)
    before = isc.marks(desk, groups, usual, sample)
    prices = desk.feed.prices
    for name in ("c", "qc", "qlo"):
        prices[name] = prices[name].flip(0)
    after = isc.marks(desk, groups, usual, sample)
    for rule in ini.RULES:
        assert np.array_equal(before["cut"][rule], after["cut"][rule], equal_nan=True)
    assert np.array_equal(before["edges"], after["edges"])
    again = isc.usual_knobs(desk, groups, np.arange(0, desk.count, 2))
    assert all(np.array_equal(usual[k], again[k]) for k in usual)


# --- worlds where the answer is known -------------------------------------------------------


class Planted:
    """A feed, its trees' opinion and what came of it, all planted: thirty rows a day, one day
    in ten after a high VIX, a promise at each horizon, and a z that is the promise × the share
    `share_of` gives for the day and noise. Usual moves of 50 bps; a round trip of 2."""

    def __init__(self, seed: int, days: int, first: date, share_of):
        import torch

        rng = np.random.default_rng(seed)
        n = 30 * days
        stormy = rng.random(days) < 0.1
        vix = np.where(stormy, rng.uniform(24, 40, days), rng.uniform(10, 18, days))
        day = np.repeat(np.arange(days), 30)
        scalars = np.zeros((n, len(SCALARS)), dtype=np.float32)
        scalars[:, SCALARS.index("vix")] = np.log(vix)[day]
        self.table = {
            "day": first.toordinal() + day,
            "minute": np.tile(np.arange(30), days).astype(np.int16),
            "channels": np.zeros((n, len(CHANNELS)), dtype=np.float32),
            "scalars": scalars,
        }
        self.charge = np.full(n, 2.0)
        self.count, self.device, self.inputs = n, torch.device("cpu"), self
        self.minute = torch.from_numpy(self.table["minute"].astype(np.int64))
        promise = rng.normal(0, 0.15, (n, WIDE))
        z = share_of(stormy)[day][:, None] * promise + rng.normal(size=(n, WIDE))
        self.said = {
            "promise": promise,
            "risk": np.full((n, WIDE), 0.5),
            "strength": np.log(np.abs(promise) + 1e-3),
            "agree": rng.random((n, WIDE)),
            "chorus": rng.integers(-1, 2, (n, WIDE)).astype(float),
        }
        self.came = {
            "apart": z * 0.0050,
            "usual": np.full((n, WIDE), 0.0050),
            "z": z,
            "awake": np.ones((n, WIDE), dtype=bool),
        }
        for held in (self.said, self.came):
            held |= {k: torch.from_numpy(v) for k, v in held.items()}
        self.desk = isc.Desk(self, self.table, self.charge)

    def batch(self, index):
        return index, None

    def group(self, weights: dict):
        return isc.Group(np.arange(self.count), [self], weights)


def exam_of(monkeypatch, share_of) -> dict:
    """The rules learned on 300 planted days and their exam on another 250."""
    monkeypatch.setattr(
        ini, "opinion", lambda members, x: {k: v[x] for k, v in members[0].said.items()}
    )
    monkeypatch.setattr(
        ini, "outcomes", lambda feed, index: {k: v[index] for k, v in feed.came.items()}
    )
    learn = Planted(31, 300, date(2016, 1, 4), share_of)
    judge = Planted(32, 250, date(2018, 1, 2), share_of)
    some = np.arange(0, learn.count, 3)
    usual = isc.usual_knobs(learn.desk, [learn.group({})], some)
    rules = ini.learned(*isc.taught(learn.desk, [learn.group({})], usual))
    bench = [judge.group({rule: rules[rule] for rule in ini.RULES})]
    marked = isc.marks(judge.desk, bench, usual, np.arange(0, judge.count, 3))
    return isc.summary(isc.sat(judge.desk, bench, usual, marked)) | {"learned": rules}


def test_the_arbiter_finds_the_storms_the_tree_is_right_in(monkeypatch):
    pytest.importorskip("torch")
    found = exam_of(monkeypatch, lambda stormy: np.where(stormy, 0.6, 0.2))
    m = isc.asked_margin(found)
    assert isc.ahead(found) and isc.reached(m) and m["t"] > 3
    storms = {who: found["traits"][who][0] for who in found["traits"]}
    assert storms["every look"] == pytest.approx(0.1, abs=0.06)
    assert storms["arbiter"] > 0.7 and storms["arbiter"] > 2 * storms["simple"]
    storm = 1 + ini.KNOBS.index("storm")
    assert (found["learned"]["arbiter"][:, storm] > 0.05).all()
    # where it trusts the tree more, the tree keeps more
    tenths = found["promises"]
    assert tenths[9]["given"] > tenths[0]["given"] + 0.1
    assert tenths[9]["kept"] > tenths[0]["kept"] + 0.2


def test_where_no_situation_is_better_the_arbiter_is_not_ahead(monkeypatch):
    pytest.importorskip("torch")
    found = exam_of(monkeypatch, lambda stormy: np.full(len(stormy), 0.4))
    assert abs(isc.asked_margin(found)["t"]) < 3
    learned = found["learned"]
    assert learned["simple"][:, 0] == pytest.approx(0.4, abs=0.1)
    assert np.abs(learned["arbiter"][:, 1:]).max() < 0.1


# --- the whole screen, small ----------------------------------------------------------------


def screened(monkeypatch, learn=None, judge=None, **more):
    learn, judge = learn or learning_tables(), judge or judged_tables()
    kept = {"members": drawn_trees((5, 6))}
    return isc.screened(learn, judge, kept, CHOSEN, PRICES, log=quiet, **more), kept


def close(a, b) -> bool:
    """The same numbers through a record's lists and dictionaries, NaN like NaN."""
    if isinstance(a, dict):
        return set(a) == set(b) and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-12, nan_ok=True)
    return a == b


def test_each_half_year_is_judged_by_trees_and_rules_that_never_learned_it(monkeypatch):
    tiny(monkeypatch)
    learn, judge = learning_tables(), judged_tables()
    record, kept = screened(monkeypatch, learn, judge, both=True)
    feed, judge_feed = screen.feeds(learn, judge)
    desk = isc.Desk(feed, learn[0], isc.day_costs.charges(learn[2], learn[0], PRICES))
    half = crossfit.half_of(learn[0]["day"])
    some = screen.sample(feed.count, screen.SAMPLE)
    groups = []
    for i in range(4):
        rows = np.flatnonzero(half == i)
        others = np.flatnonzero(half != i)
        groups.append(
            isc.Group(rows, crossfit.ensemble(feed, others, 1, "average"), {})
        )
    usual = isc.usual_knobs(desk, groups, some)
    xx, xy = isc.taught(desk, groups, usual)
    of_day = crossfit.half_of(desk.days)
    exam = []
    for i, group in enumerate(groups):
        rules = ini.learned(xx[of_day != i], xy[of_day != i])
        assert close(record["apart"][i], {k: v.tolist() for k, v in rules.items()})
        mine = {rule: rules[rule] for rule in ini.RULES}
        exam.append(isc.Group(group.rows, group.members, mine))
    first = isc.summary(isc.sat(desk, exam, usual, isc.marks(desk, exam, usual, some)))
    assert close({k: v for k, v in record["first"].items() if k != "earned"}, first)
    assert record["first"]["earned"] is isc.ahead(first)

    # 2018: the tree the screen kept, by rules learned on both years
    rules = ini.learned(xx, xy)
    assert close(record["rules"], {k: v.tolist() for k, v in rules.items()})
    charge = isc.day_costs.charges(judge[2], judge[0], PRICES)
    court = isc.Desk(judge_feed, judge[0], charge)
    whole = np.arange(judge_feed.count)
    bench = [isc.Group(whole, kept["members"], {r: rules[r] for r in ini.RULES})]
    marked = isc.marks(court, bench, usual, screen.sample(len(whole), screen.SAMPLE))
    assert close(record["judged"], isc.summary(isc.sat(court, bench, usual, marked)))
    assert record["rows"] == {
        "learning": feed.count,
        "judged": judge_feed.count,
        "halves": [int((half == i).sum()) for i in range(4)],
    }
    assert record["trees"] == CHOSEN | {"learned_now": 4}
    assert set(record["judged"]["trades"]) == set(ini.RULES)


@pytest.mark.parametrize("earned", [True, False])
def test_an_arbiter_that_is_not_ahead_never_sees_the_judged_year(monkeypatch, earned):
    tiny(monkeypatch)
    monkeypatch.setattr(isc, "ahead", lambda exam: earned)
    seen, sat = [], isc.sat

    def watched(desk, groups, usual, marked):
        seen.append(set(groups[0].weights))
        return sat(desk, groups, usual, marked)

    monkeypatch.setattr(isc, "sat", watched)
    record, _ = screened(monkeypatch)
    rules = set(ini.RULES) if earned else {"word", "simple"}
    assert seen == [set(ini.RULES), rules]
    assert set(record["judged"]["trades"]) == rules
    assert record["first"]["earned"] is earned
    if not earned:
        assert isc.asked_margin(record["judged"]) is None
        assert record["judged"]["promises"] is None
        assert isc.initiative_of(record) == "simple"
        # on the walks both exams are sat whatever the first one says
        record, _ = screened(monkeypatch, both=True)
        assert set(record["judged"]["trades"]) == set(ini.RULES)


def test_nothing_learned_reads_the_judged_year(monkeypatch):
    tiny(monkeypatch)
    judge = judged_tables()
    record, _ = screened(monkeypatch, judge=judge, both=True)
    net, curve, paid = judge
    other = net | {"channels": net["channels"][::-1].copy()}
    turned = curve | {k: curve[k][::-1].copy() for k in ("c", "qc", "qlo")}
    again, _ = screened(monkeypatch, judge=(other, turned, 2 * paid), both=True)
    for part in ("usual", "rules", "apart", "first", "trees"):
        assert close(record[part], again[part]), part
    assert not close(record["judged"], again["judged"])


def test_the_tree_kept_must_give_the_screen_s_losses_again(monkeypatch):
    tiny(monkeypatch)
    learn, judge = learning_tables(), judged_tables()
    _, feed = screen.feeds(learn, judge)
    picked = screen.sample(feed.count, screen.SAMPLE)
    logits = screen.tree_logits(drawn_trees((5, 6)))
    wanted = screen.sample_losses(feed, picked, logits)
    screened(monkeypatch, learn, judge, wanted=wanted)
    with pytest.raises(SystemExit, match="the tree kept is not the screen's"):
        screened(monkeypatch, learn, judge, wanted=wanted | {"z": 1.01 * wanted["z"]})


# --- what is asked --------------------------------------------------------------------------


def one(mean: float, t) -> dict:
    return {"mean": mean, "t": t, "a_day": 30.0}


def exam_made_up(t: float = 1.0, rules=ini.RULES) -> dict:
    """An exam in which every measure is above zero with the same `t`."""

    def each(base: float) -> dict:
        return {
            "asked": one(base, t),
            "bands": [one(base + 0.001 * i, t) for i in range(6)],
        }

    scale = {"net": 0.01, "gross": 0.08, "net_bps": 0.4, "gross_bps": 2.4}
    trades = {
        rule: {
            # what it enters of its own accord brings a little less than its best
            kind: {what: each((1 + r - 0.1 * k) * scale[what]) for what in isc.WHATS}
            for k, kind in enumerate(isc.KINDS)
        }
        for r, rule in enumerate(rules)
    }
    margins = {
        f"{a} over {b}": {what: each(0.1 * scale[what]) for what in isc.WHATS}
        for a, b in isc.PAIRS
        if a in rules and b in rules
    }
    who = ("every look", *rules)
    return {
        "days": 251,
        "trades": trades,
        "margins": margins,
        "entered": {rule: [0.0012 * (r + 1)] * 7 for r, rule in enumerate(rules)},
        "traits": {w: [0.2, 0.1, 0.3, 0.7, 54.0, 2.1, 0.2, 0.5] for w in who},
        "half_days": {w: 100 - 20 * i for i, w in enumerate(who)},
        "promises": [
            {"given": 0.1 * i, "kept": 0.08 * i + 0.05, "error": 0.03}
            for i in range(10)
        ]
        if "arbiter" in rules
        else None,
    }


def record_made_up(t: float = 1.0) -> dict:
    drawn = np.random.default_rng(9).normal(0, 0.1, (6, WIDTH))
    return {
        "run_utc": "2026-12-27 10:00",
        "tree": "2026-12-25 16:48",
        "prices": PRICES,
        "rules": {
            "arbiter": drawn.tolist(),
            "kept": [0.4] * 6,
            "kept_t": [t] * 6,
            "t": (10 * drawn).tolist(),
        },
        "first": exam_made_up(t) | {"earned": True},
        "judged": exam_made_up(t),
    }


@pytest.mark.parametrize(
    ("t", "yes"),
    [
        (2.0, True),
        (5.0, True),
        (1.999, False),
        (-3.0, False),
        (math.nan, False),
        (None, False),
    ],
)
def test_a_measure_reaches_only_at_the_t_set_before(t, yes):
    assert isc.reached(one(0.01, t)) is yes
    record = record_made_up()
    asked = record["judged"]["margins"]["arbiter over simple"]["net"]
    asked["asked"] = one(0.01, t)
    assert isc.initiative_of(record) == ("arbiter" if yes else "simple")
    record["first"]["earned"] = False  # an arbiter that was dropped cannot win
    assert isc.initiative_of(record) == "simple"


@pytest.mark.parametrize(
    ("mean", "yes"),
    [(0.0001, True), (0.0, False), (-0.01, False), (math.nan, False), (None, False)],
)
def test_the_arbiter_must_be_ahead_in_the_first_exam(mean, yes):
    exam = exam_made_up()
    exam["margins"]["arbiter over simple"]["net"]["asked"] = one(mean, 0.1)
    assert isc.ahead(exam) is yes


def test_the_money_is_the_initiative_s_own_after_cost():
    record = record_made_up(t=1.0)
    trades = record["judged"]["trades"]
    trades["arbiter"]["best"]["net"]["asked"] = one(0.02, 2.4)
    assert isc.initiative_of(record) == "simple" and not isc.pays(record)
    record["judged"]["margins"]["arbiter over simple"]["net"]["asked"] = one(0.01, 2.1)
    assert isc.initiative_of(record) == "arbiter" and isc.pays(record)
    trades["arbiter"]["best"]["net"]["asked"] = one(-0.02, -2.4)
    assert not isc.pays(record)


def places(record: dict):
    """Each measure the placebo asks: its record and whether it may lean below zero too."""
    for exam in ("first", "judged"):
        for rule in ini.RULES:
            best = record[exam]["trades"][rule]["best"]
            for what, both in (("gross", True), ("net", False)):
                yield best[what]["asked"], both
                yield from ((b, both) for b in best[what]["bands"])
        found = record[exam]["margins"]["arbiter over simple"]
        for what, both in (("gross", True), ("net", False)):
            yield found[what]["asked"], both
            yield from ((b, both) for b in found[what]["bands"])


def test_the_placebo_asks_every_gain_every_margin_and_the_share_kept():
    passed = isc.verdict(record_made_up(t=2.9))
    assert passed["passed"] and passed["checked"] == 118 and passed["reached"] == []
    count = sum(1 for _ in places(record_made_up()))
    assert count == 112  # and the share kept in six bands
    for i in range(count):
        record = record_made_up(t=1.0)
        found, both = list(places(record))[i]
        found["t"] = 3.0
        above = isc.verdict(record)
        assert not above["passed"] and len(above["reached"]) == 1
        found["t"] = -40.0
        assert isc.verdict(record)["passed"] is not both
        found["t"] = None
        assert isc.verdict(record)["passed"]
    for band in range(6):
        for t in (3.1, -3.1):
            record = record_made_up(t=1.0)
            record["rules"]["kept_t"][band] = t
            found = isc.verdict(record)
            assert found["reached"] == [
                [
                    f"the share of its promise kept, {screen.label(screen.BANDS[band])}",
                    t,
                ]
            ]


def test_the_placebo_s_largest_leaves_out_what_a_trade_must_lose():
    record = record_made_up(t=1.0)
    record["judged"]["trades"]["word"]["best"]["net"]["bands"][2]["t"] = -40.0
    record["first"]["trades"]["simple"]["best"]["gross"]["bands"][3]["t"] = -2.5
    found = isc.verdict(record)
    assert found["passed"] and found["largest"][1] == -2.5
    assert found["largest"][0] == "simple's best before cost, 31-60 min, 2016-2017"


# --- what is kept between runs --------------------------------------------------------------


def a_screen_kept(folder: Path, code: dict, stamp: str = "2026-12-25 16:48") -> None:
    """A placebo that passed and a screen, both on `code`, with its tree and ruler kept."""
    mine = {k: code[k] for k in screen.CODE}
    (folder / "placebo.json").write_text(
        json.dumps({"verdict": {"passed": True}, "code": mine})
    )
    karne = {"forecasters": {"sized lean": {}}}
    name = f"screen-{stamp.replace(' ', '-').replace(':', '')}.json"
    (folder / name).write_text(
        json.dumps({"run_utc": stamp, "code": mine, "karne": karne})
    )
    (folder / "tree.pt").write_bytes(b"")
    np.savez(folder / "ruler.npz", stamp=np.array(stamp))


def test_the_runs_wait_for_their_turn(tmp_path):
    code = {name: "a" for name in (*screen.CODE, *isc.CODE)}
    for command in ("smoke", "placebo", "screen"):
        assert isc.refusal(tmp_path, command, code) == "run the placebo first"
    a_screen_kept(tmp_path, code)
    assert isc.refusal(tmp_path, "smoke", code) is None
    assert isc.refusal(tmp_path, "placebo", code) is None
    assert isc.refusal(tmp_path, "screen", code) == "run the initiative's placebo first"
    other = isc.refusal(tmp_path, "placebo", code | {"tree.py": "b"})
    assert "tree.py changed since" in other
    assert isc.refusal(tmp_path, "placebo", code | {"initiative.py": "b"}) is None

    placebo = tmp_path / "placebo-initiative.json"
    record = {"verdict": {"passed": False}, "code": code, "tree": "2026-12-25 16:48"}
    placebo.write_text(json.dumps(record))
    assert "failed" in isc.refusal(tmp_path, "screen", code)
    record["verdict"]["passed"] = True
    placebo.write_text(json.dumps(record))
    assert isc.refusal(tmp_path, "screen", code) is None
    for name in isc.CODE:  # any of them changed since: the placebo again
        found = isc.refusal(tmp_path, "screen", code | {name: "b"})
        assert f"{name} changed since" in found
    a_screen_kept(tmp_path, code, "2026-12-28 09:00")  # a newer screen, another tree
    assert "another screen's tree" in isc.refusal(tmp_path, "screen", code)


def test_the_half_years_trees_wait_on_their_code_and_prices_alone():
    code = {name: "a" for name in (*screen.CODE, *isc.CODE)}
    key = isc.trees_key("real", code)
    assert key != isc.trees_key("random", code)
    for name in (*screen.CODE, "crossfit.py"):
        assert isc.trees_key("real", code | {name: "b"}) != key
    for name in set(isc.CODE) - {"crossfit.py"}:
        assert isc.trees_key("real", code | {name: "b"}) == key


def test_every_look_at_the_judged_year_is_listed(tmp_path):
    for name in (
        "screen-2026-12-25-1648",
        "initiative-2026-12-27-1000",
        "experts-2026-12-26-0745",
        "initiative-2026-12-26-2300",
        "placebo-initiative",
    ):
        (tmp_path / f"{name}.json").write_text("{}")
    assert isc.looks(tmp_path) == [
        "screen-2026-12-25-1648",
        "experts-2026-12-26-0745",
        "initiative-2026-12-26-2300",
        "initiative-2026-12-27-1000",
    ]


# --- the smoke ------------------------------------------------------------------------------


def test_a_thin_slice_keeps_sessions_whole():
    lengths = (4, 3, 5, 2, 6, 3, 4)
    net = {"minute": np.concatenate([np.arange(k) for k in lengths])}
    net["row"] = np.arange(sum(lengths))
    curve = {"o": 10.0 * net["row"]}
    thin, prices, cost = isc.thinned((net, curve, 100.0 * net["row"]), step=3)
    first = np.cumsum((0, *lengths))
    wanted = np.concatenate([np.arange(first[i], first[i + 1]) for i in (0, 3, 6)])
    assert thin["row"].tolist() == wanted.tolist()
    assert prices["o"].tolist() == (10.0 * wanted).tolist()
    assert cost.tolist() == (100.0 * wanted).tolist()


def test_the_work_of_a_run(monkeypatch):
    monkeypatch.setattr(screen, "SAMPLE", 100)
    small = isc.work_of({"learning": 40, "judged": 200}, epochs=2)
    assert small == {
        "load": 240,
        "same": 100,
        "trees": 240,  # each half-year in the other three's trees, for two epochs
        "knobs": 40,
        "lessons": 40,
        "first": 80,
        "judged": 300,
    }
    seconds = dict.fromkeys(
        ("load", "trees", "knobs", "lessons", "first", "judged"), 1.0
    )
    full = isc.work_of({"learning": 400, "judged": 2000}, epochs=2)
    # 10 times the rows; a sample stops at 100
    assert screen.estimated(seconds, small, full) == pytest.approx(
        2400 / 240 + 2400 / 240 + 100 / 40 + 400 / 40 + 500 / 80 + 2100 / 300
    )


# --- the page -------------------------------------------------------------------------------


def cells(page: str, start: str) -> list[str]:
    """The cells of the first table row whose first cell is `start`."""
    for row in re.findall(r"<tr>(.*?)</tr>", page):
        found = [
            html.unescape(re.sub(r"<[^>]+>", "", c))
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row)
        ]
        if found and found[0] == start:
            return found
    raise AssertionError(f"no row {start}")


def table_of(page: str, head: str) -> dict[str, list[str]]:
    """The rows, by their first cells, of the first table whose first head is `head`."""
    for table in re.findall(r"<table>(.*?)</table>", page):
        rows = [
            [
                html.unescape(re.sub(r"<[^>]+>", "", c))
                for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row)
            ]
            for row in re.findall(r"<tr>(.*?)</tr>", table)
        ]
        if rows and rows[0][0] == head:
            return {row[0]: row[1:] for row in rows[1:]}
    raise AssertionError(f"no table headed {head}")


def words_of(page: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", page))


def test_the_page_answers_the_question_and_shows_the_numbers(tmp_path):
    record = record_made_up(t=2.5)
    path = isc.write(tmp_path, "initiative-2026-12-27-1000", record)
    page = path.read_text()
    assert path.name == "initiative.html"
    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    said = isc.said(record)
    assert len(said) == 3 and all(line in words_of(page) for line in said)
    assert "so it earned its look at 2018" in said[0]
    assert "the arbiter is the tree's initiative from here on" in said[1]
    assert "t +2.50" in said[1] and said[2].endswith("It pays.")
    assert "+0.030 R after its cost" in said[2] and "+1.20 bps" in said[2]
    trades = record["judged"]["trades"]
    row = table_of(page, "after its cost, R")["the arbiter"]
    best = trades["arbiter"]["best"]["net"]
    assert row == [screen.with_t(b, 3) for b in (best["asked"], *best["bands"])]
    row = table_of(page, "before its cost, bps")["the simple rule"]
    best = trades["simple"]["best"]["gross_bps"]
    assert row == [screen.with_t(b, 2) for b in (best["asked"], *best["bands"])]
    row = table_of(page, "after its cost, R")["the arbiter over the simple rule"]
    m = record["judged"]["margins"]["arbiter over simple"]["net"]
    assert row == [screen.with_t(b, 3) for b in (m["asked"], *m["bands"])]
    assert table_of(page, "trades a day")["the tree at its word"] == ["30"] * 7
    # the knobs, each with its own weight and t in each band
    rules = record["rules"]
    for i, knob in enumerate(ini.KNOBS):
        assert cells(page, isc.KNOB_NAMES[knob])[1:] == [
            f"{screen.signed(rules['arbiter'][b][i + 1], 3)} "
            f"({screen.signed(rules['t'][b][i + 1], 1)})"
            for b in range(6)
        ]
    assert cells(page, "the share of its promise the tree kept")[1] == "+0.400 (+2.5)"
    # where the rules enter: shares, means and days
    assert cells(page, "after a VIX of 20 or more")[1:] == ["20%"] * 4
    assert cells(page, "usual move, bps")[1:] == ["54.00"] * 4
    assert cells(page, "the days, of 251, that hold half of them")[1:] == [
        "100",
        "80",
        "60",
        "40",
    ]
    assert cells(page, "the arbiter, enters of 10,000 looks")[1:] == ["36.0"] * 7
    own = trades["arbiter"]["own"]["net"]
    row = cells(page, "the arbiter, after cost, R")[1:]
    assert row == [screen.with_t(b, 3) for b in (own["asked"], *own["bands"])]
    assert own["asked"] != trades["arbiter"]["best"]["net"]["asked"]
    # a dot a rule at 16-60 min and in each band from there on, in both exams' charts, and a
    # dot a tenth in both panels
    assert page.count("<circle") == 2 * 3 * 5 + 2 * 10
    assert "Every run that has judged 2018: 1" in page
    assert "nan" not in page.lower().replace("<!doctype", "")


@pytest.mark.parametrize("shown", ["not reached", "dropped"])
def test_the_page_of_a_no(tmp_path, shown):
    record = record_made_up(t=1.2)
    if shown == "dropped":
        record["first"] |= {"earned": False}
        record["judged"] = exam_made_up(1.2, rules=("word", "simple"))
    page = isc.write(tmp_path, "initiative-2026-12-27-1000", record).read_text()
    said = isc.said(record)
    if shown == "dropped":
        assert "so it is dropped before 2018 is read" in said[0]
        assert said[1] == "The simple rule is the tree's initiative."
        assert page.count("<circle") == (2 + 3) * 5 + 10
        assert list(table_of(page, "after its cost, R")) == [
            "the tree at its word",
            "the simple rule",
            "the simple rule over the tree at its word",
        ]
    else:
        assert (
            "That does not reach the t of 2 set before the run: the simple rule"
            in said[1]
        )
        assert page.count("<circle") == 2 * 3 * 5 + 2 * 10
    # the money is the simple rule's: twice the made-up record's 0.01
    assert "+0.020 R after its cost, t +1.20" in said[2]
    assert "it does not pay" in said[2]
    assert all(line in words_of(page) for line in said)


def test_the_page_shows_the_placebo(tmp_path):
    record = record_made_up(t=1.0)
    placebo = copy.deepcopy(record) | {"verdict": isc.verdict(record)}
    page = isc.write(tmp_path, "placebo-initiative", placebo).read_text()
    assert (
        "The placebo passed: of 118 measures on the random walks none reached" in page
    )
    assert "The screen of" not in page and "Every run that has judged" not in page
    bad = record_made_up(t=4.0)
    page = isc.write(
        tmp_path, "placebo-initiative", bad | {"verdict": isc.verdict(bad)}
    )
    assert "The placebo failed, so the harness is wrong" in page.read_text()


def test_a_page_with_measures_missing(tmp_path):
    """A rule may trade nothing in a band: its cells say so, and its dot is left out."""
    record = record_made_up()
    for found in record["judged"]["trades"]["arbiter"]["best"].values():
        found["bands"][5] = {"mean": math.nan, "t": math.nan, "a_day": 0.0}
    record["judged"]["promises"][0] = dict.fromkeys(
        ("given", "kept", "error"), math.nan
    )
    for name in ("arbiter", "t"):
        record["rules"][name][5] = [math.nan] * WIDTH
    page = isc.write(tmp_path, "initiative-2026-12-27-1000", record).read_text()
    assert page.count("<circle") == 2 * 3 * 5 - 1 + 2 * 10 - 1
    assert "nan" not in re.sub(r"<[^>]+>", " ", page).lower()
    # read back from its file, where a missing number is a null or NaN
    assert isc.page(tmp_path) == page


def test_the_chart_s_lines_are_two_errors_either_way():
    assert isc.reach({"mean": 0.03, "t": 1.5}) == pytest.approx((-0.01, 0.07))
    assert isc.reach({"mean": -0.03, "t": -3.0}) == pytest.approx((-0.05, -0.01))
    # a line that ends at zero is a t of two
    assert isc.reach({"mean": 0.05, "t": 2.0})[0] == pytest.approx(0.0)
    for t in (None, math.nan, 0.0):
        assert isc.reach({"mean": 0.0, "t": t}) is None
    assert isc.reach({"mean": None, "t": None}) is None


def test_round_numbers_on_an_axis():
    assert isc.ticks(-0.031, 0.052) == pytest.approx([-0.02, 0.0, 0.02, 0.04])
    assert isc.ticks(0.0, 1.0) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    rng = np.random.default_rng(1)
    for low, size in zip(
        rng.normal(0, 1, 300), 10 ** rng.uniform(-3, 3, 300), strict=True
    ):
        found = isc.ticks(low, low + size)
        assert 2 <= len(found) <= 7 and min(found) >= low and max(found) <= low + size


# --- the commands ---------------------------------------------------------------------------


def test_the_commands_run_the_smoke_the_placebo_and_then_the_screen(
    monkeypatch, tmp_path, capsys
):
    tiny(monkeypatch)
    import torch

    folder, stamp = tmp_path / "kutbit" / "screen", "2026-12-25 16:48"
    folder.mkdir(parents=True)
    held = {("real", 2): learning_tables(), ("real", 1): judged_tables()}
    walk = np.random.default_rng(5)
    for (_, years), (net, curve, cost) in list(held.items()):
        channels = net["channels"].copy()  # other moves, so no tree has seen them
        channels[:, 0] = walk.normal(size=len(channels))
        held[("random", years)] = (net | {"channels": channels}, curve, cost)
    asked = []

    def tables(data, source, years, days=None):
        asked.append((source, years))
        return held[(source, len(years))]

    monkeypatch.setattr(screen, "tables", tables)
    monkeypatch.setattr(isc.day_costs, "load", lambda data: PRICES)
    monkeypatch.setattr(isc, "SMOKE_STEP", 2)
    monkeypatch.setattr(isc.thinned, "__defaults__", (2,))
    members = drawn_trees((5, 6))
    _, feed = screen.feeds(held[("real", 2)], held[("real", 1)])
    picked = screen.sample(feed.count, screen.SAMPLE)
    a_screen_kept(folder, screen.fingerprint(), stamp)
    torch.save({"stamp": stamp, "members": members, "scales": {}}, folder / "tree.pt")
    last = folder / "screen-2026-12-25-1648.json"
    losses = screen.sample_losses(feed, picked, screen.tree_logits(members))
    kept_screen = json.loads(last.read_text()) | {
        "tree": CHOSEN,
        "judged_loss": {"tree": losses},
    }
    last.write_text(json.dumps(screen.net_harness.plain(kept_screen)))
    run = [str(tmp_path)]

    with pytest.raises(SystemExit, match="usage"):
        isc.main(["watch"])
    with pytest.raises(SystemExit, match="run the initiative's placebo first"):
        isc.main(["screen", *run])
    before = {p.name for p in folder.iterdir()}
    isc.main(["smoke", *run])
    out = capsys.readouterr().out
    assert "a full run about" in out and "+0." not in out  # a time, and no score
    assert {p.name for p in folder.iterdir()} == before  # it keeps nothing

    asked.clear()
    isc.main(["placebo", *run])
    assert asked == [("random", (2016, 2017)), ("random", (2018,))]
    out = capsys.readouterr().out
    assert out.count("2 trees learned on the") == 4 and "placebo: " in out
    placebo = json.loads((folder / "placebo-initiative.json").read_text())
    assert placebo["tree"] == stamp and placebo["code"] == isc.fingerprint()
    assert set(placebo["judged"]["trades"]) == set(ini.RULES)
    assert (folder / "folds-random.pt").exists()
    # again: the half-years' trees are kept, and the answer is the same
    isc.main(["placebo", *run])
    out = capsys.readouterr().out
    assert out.count("its trees are kept from an earlier run") == 4
    again = json.loads((folder / "placebo-initiative.json").read_text())
    assert close(again["first"], placebo["first"]) and close(
        again["judged"], placebo["judged"]
    )
    placebo["verdict"]["passed"] = True  # a few days of noise may reach three by luck
    (folder / "placebo-initiative.json").write_text(json.dumps(placebo))

    other = copy.deepcopy(kept_screen)
    other["judged_loss"]["tree"]["sized"] *= 1.01  # another tree's loss
    last.write_text(json.dumps(screen.net_harness.plain(other)))
    with pytest.raises(SystemExit, match="the tree kept is not the screen's"):
        isc.main(["screen", *run])
    last.write_text(json.dumps(screen.net_harness.plain(kept_screen)))
    assert not (folder / "folds-real.pt").exists()  # it stopped before learning
    asked.clear()
    capsys.readouterr()
    isc.main(["screen", *run])
    assert asked == [("real", (2016, 2017)), ("real", (2018,))]
    (path,) = folder.glob("initiative-*.json")
    record = json.loads(path.read_text())
    out = capsys.readouterr().out
    assert "the tree kept gives the screen's own losses again" in out
    assert "screen: done" in out and all(line in out for line in isc.said(record))
    assert record["tree"] == stamp and (folder / "folds-real.pt").exists()
    assert "The screen of" in (folder / "initiative.html").read_text()
    # the screen's own records are untouched and still valid
    assert screen.refusal(folder, "without-qqq", screen.fingerprint()) is None
