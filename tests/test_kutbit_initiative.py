"""The initiative, enter or wait (research/kutbit/initiative.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_initiative.py
"""

import importlib.util
import math
import sys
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


ini = loaded("kutbit_initiative", HERE / "initiative.py")
screen, SCALARS, CHANNELS = ini.screen, ini.SCALARS, ini.CHANNELS
helpers = loaded(
    "kutbit_screen_tests_for_initiative",
    Path(__file__).parent / "test_kutbit_screen.py",
)
helpers.screen = screen
WIDTH = 1 + len(ini.KNOBS)
# a few horizons, two in the first band and one in each of the next three
FEW = (1, 4, 10, 20, 45)
FEW_BANDS = (0, 0, 1, 2, 3)


# --- step 1: the settings -------------------------------------------------------------------


def test_the_settings():
    assert ini.RULES == ("word", "simple", "arbiter")
    assert ini.ROW_KNOBS == ("storm", "wild", "clock", "news", "fund", "dear")
    assert ini.PAIR_KNOBS == ("strength", "agree", "chorus")
    assert (*ini.ROW_KNOBS, *ini.PAIR_KNOBS) == ini.KNOBS
    assert (ini.CLIP, ini.SWING, ini.LEAST_RISK, ini.LEAST_DAYS) == (3.0, 0.5, 0.2, 60)
    h = ini.HORIZONS
    assert h[:60] == tuple(range(1, 61)) and list(h) == sorted(set(h))
    assert h[60:72] == tuple(range(65, 121, 5)) and h[72] == 135 and h[-1] == 375
    assert max(h) <= screen.MOST


def test_each_horizon_is_in_its_band():
    assert np.bincount(ini.band_of()).tolist() == [5, 10, 15, 30, 12, 17]
    for h, band in zip(ini.HORIZONS, ini.band_of(), strict=True):
        lo, hi = screen.BANDS[band]
        assert lo <= h <= hi
    assert ini.band_of(FEW).tolist() == list(FEW_BANDS)


# --- step 2: a row's situation --------------------------------------------------------------


def table_of(lengths, seed: int = 2) -> dict:
    """Sessions of the `lengths`, their scalars drawn and their headlines counted a minute."""
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    channels = rng.normal(size=(n, len(CHANNELS))).astype(np.float32)
    headlines = rng.poisson(0.4, n)
    channels[:, CHANNELS.index("news")] = np.log1p(headlines)
    scalars = rng.normal(size=(n, len(SCALARS))).astype(np.float32)
    before = np.repeat(rng.poisson(2.0, len(lengths)), lengths)
    scalars[:, SCALARS.index("news_before")] = np.log1p(before)
    minute = np.concatenate([np.arange(k) for k in lengths]).astype(np.int16)
    return {
        "channels": channels,
        "scalars": scalars,
        "minute": minute,
        "headlines": headlines,
        "before": before,
    }


def test_a_row_s_situation_from_its_own_past():
    lengths = (30, 7, 12)
    table = table_of(lengths)
    cost = np.linspace(1.0, 9.0, sum(lengths))
    found = ini.situation(table, cost)
    assert found.shape == (sum(lengths), 6) and found.dtype == np.float64
    for row in range(sum(lengths)):
        first = row - table["minute"][row]
        news = table["before"][row] + sum(table["headlines"][first : row + 1])
        wanted = [
            table["scalars"][row, SCALARS.index("vix")],
            table["scalars"][row, SCALARS.index("day_vol")],
            math.log(1 + table["minute"][row]),
            math.log(1 + news),
            table["scalars"][row, SCALARS.index("etf")],
            math.log(cost[row]),
        ]
        assert found[row] == pytest.approx(wanted, rel=1e-6, abs=1e-6)
    # a headline changes nothing before it, and nothing in the next session
    later = {k: v.copy() for k, v in table.items()}
    later["channels"][20, CHANNELS.index("news")] += 1.0
    moved = np.flatnonzero((ini.situation(later, cost) != found).any(axis=1))
    assert moved.tolist() == list(range(20, 30))


# --- step 6: what the rules learn, without PyTorch ------------------------------------------


def lessons_of(days: int, share, noise: float, seed: int, pairs: int = 60):
    """Each day's lessons in one band: `pairs` promises with their knobs, drawn, and a z that is
    the promise × share(knobs) and some noise. One knob in three is the whole day's."""
    rng = np.random.default_rng(seed)
    xx, xy = np.zeros((days, 1, WIDTH, WIDTH)), np.zeros((days, 1, WIDTH))
    for d in range(days):
        knobs = rng.normal(size=(pairs, WIDTH - 1))
        knobs[:, ::3] = rng.normal(size=(WIDTH + 1) // 3)
        dials = np.column_stack([np.ones(pairs), knobs.clip(-3, 3)])
        m = rng.normal(0, 0.3, pairs)
        z = m * share(dials) + rng.normal(0, noise, pairs)
        x = dials * m[:, None]
        xx[d, 0], xy[d, 0] = x.T @ x, x.T @ z
    return xx, xy


def test_a_t_of_the_days_by_hand():
    assert ini.days_t(np.array([3.0, 0.0, 4.0])) == pytest.approx(7 / 5)
    assert ini.days_t(np.array([3.0, -4.0])) == pytest.approx(-1 / 5)
    assert ini.days_t(np.full(9, 0.2)) == pytest.approx(
        3.0
    )  # nine days alike reach three
    assert math.isnan(ini.days_t(np.zeros(4)))


def test_many_days_give_the_usual_t_and_a_few_cannot_give_a_large_one():
    """Beside skill's t, whose days are taken from the mean found: with many days alike the two
    are the same, and with half the trades on some four days luck alone takes only skill's past
    three."""
    rng = np.random.default_rng(2)
    alike = 0.13 + rng.normal(size=250)
    usual = screen.skill.clustered_mean(alike, np.arange(250))["t"]
    assert ini.days_t(alike) == pytest.approx(usual, rel=0.02) and usual > 1.5

    trades = np.arange(1, 251) ** -1.25  # the first four days hold half
    trades /= trades.sum()
    assert trades[:4].sum() == pytest.approx(0.5, abs=0.07)
    nothing = trades * rng.standard_t(5, (20_000, 250))
    mine = nothing.sum(axis=1) / np.sqrt((nothing**2).sum(axis=1))
    assert mine[0] == pytest.approx(ini.days_t(nothing[0]))
    means = nothing.sum(axis=1, keepdims=True)
    usual = means[:, 0] / np.sqrt(((nothing - trades * means) ** 2).sum(axis=1))
    assert (np.abs(usual) >= 3).mean() > 0.015
    assert (np.abs(mine) >= 3).mean() < 0.0027 and (mine >= 2).mean() < 0.0228


def test_the_share_kept_is_the_slope_and_its_t_has_the_days_as_clusters():
    rng = np.random.default_rng(4)
    m, z = rng.normal(size=(30, 25)), rng.normal(size=(30, 25))
    z += 0.2 * m
    slope, t = ini.kept_share((m**2).sum(axis=1), (m * z).sum(axis=1))
    assert slope == pytest.approx(np.linalg.lstsq(m.reshape(-1, 1), z.ravel())[0][0])
    pulls = [
        float(m[d] @ z[d]) for d in range(30)
    ]  # with no share kept each is nothing
    assert t == pytest.approx(sum(pulls) / math.sqrt(sum(p**2 for p in pulls)))
    none = ini.kept_share(np.zeros(3), np.zeros(3))
    assert none[0] == 0 and math.isnan(none[1])


def test_the_rules_start_from_the_share_kept():
    xx, xy = lessons_of(200, lambda dials: 0.4, noise=0.5, seed=5)
    found = ini.learned(xx, xy)
    assert found["word"].tolist() == [[1.0] + [0.0] * (WIDTH - 1)]
    kept = float(xy[:, 0, 0].sum() / xx[:, 0, 0, 0].sum())
    assert found["simple"].tolist() == [[kept] + [0.0] * (WIDTH - 1)]
    assert found["kept"][0] == pytest.approx(kept) and found["kept_t"][0] > 5
    # nothing told the arbiter to trust one situation more than another
    assert np.abs(found["arbiter"][0] - found["simple"][0]).max() < 0.1
    assert np.abs(found["t"][0]).max() < 4


def test_the_arbiter_learns_the_situation_the_tree_is_right_in():
    storm, clock = 1 + ini.KNOBS.index("storm"), 1 + ini.KNOBS.index("clock")

    def share(dials):
        return 0.4 + 0.3 * dials[:, storm] - 0.2 * dials[:, clock]

    found = ini.learned(*lessons_of(500, share, noise=0.5, seed=6))
    arbiter = found["arbiter"][0]
    assert arbiter[0] == pytest.approx(0.4, abs=0.05)
    assert arbiter[storm] == pytest.approx(0.3, abs=0.06)
    assert arbiter[clock] == pytest.approx(-0.2, abs=0.06)
    others = [i for i in range(1, WIDTH) if i not in (storm, clock)]
    assert np.abs(arbiter[others]).max() < 0.06
    assert found["t"][0, storm] > 5 and found["t"][0, clock] < -5
    assert np.abs(found["t"][0, others]).max() < 3.5


@pytest.mark.parametrize("noise", [0.3, 8.0])
def test_what_is_kept_lies_between_the_simple_rule_and_what_the_days_ask(noise):
    """The arbiter's weights are where the pull of the days' own answer, by how sure it is, and
    the pull of the simple rule's, by SWING of its trust, are in balance. How sure the days are
    is in how each pulls away from the simple rule."""
    xx, xy = lessons_of(120, lambda dials: 0.5 + 0.2 * dials[:, 1], noise, seed=7)
    found = ini.learned(xx, xy)
    whole, answers = xx[:, 0].sum(axis=0), xy[:, 0].sum(axis=0)
    asked = np.linalg.lstsq(whole, answers)[0]
    scatter, start = np.zeros((WIDTH, WIDTH)), found["simple"][0]
    for d in range(120):
        pull = xy[d, 0] - xx[d, 0] @ start
        scatter += np.outer(pull, pull)
    spread = np.linalg.inv(whole) @ scatter @ np.linalg.inv(whole)
    level = found["simple"][0, 0]
    kept = found["arbiter"][0]
    balance = (
        np.linalg.inv(spread) @ (kept - asked) + (kept - start) / (0.5 * level) ** 2
    )
    assert np.abs(balance).max() < 1e-6 * np.abs(np.linalg.inv(spread)).max()
    wanted = (asked - start) / np.sqrt(np.diag(spread))
    assert found["t"][0] == pytest.approx(wanted, rel=1e-6)
    # the less sure the days are, the nearer the simple rule
    far = np.abs(kept - start).sum() / np.abs(asked - start).sum()
    assert far > 0.95 if noise == 0.3 else far < 0.8


def test_with_no_share_kept_or_too_few_days_the_arbiter_is_the_simple_rule():
    against = ini.learned(*lessons_of(200, lambda dials: -0.4, 0.5, seed=8))
    assert against["kept"][0] < 0
    assert not against["simple"].any() and not against["arbiter"].any()
    assert np.isnan(against["t"]).all()

    def share(dials):
        return 0.4 + 0.3 * dials[:, 1]

    xx, xy = lessons_of(60, share, 0.5, seed=9)
    enough = ini.learned(xx, xy)
    assert not np.array_equal(enough["arbiter"], enough["simple"])
    xx[7], xy[7] = 0.0, 0.0  # a day no look of the band is awake in
    fewer = ini.learned(xx, xy)
    assert fewer["simple"][0, 0] > 0
    assert np.array_equal(fewer["arbiter"], fewer["simple"])


def test_a_knob_that_never_moves_is_left_out():
    xx, xy = lessons_of(150, lambda dials: 0.5 + 0.2 * dials[:, 1], 0.5, seed=10)
    still = 5
    xx[:, :, still], xx[:, :, :, still], xy[:, :, still] = 0.0, 0.0, 0.0
    found = ini.learned(xx, xy)
    others = [i for i in range(WIDTH) if i != still]
    assert found["arbiter"][0, still] == 0 and math.isnan(found["t"][0, still])
    assert np.isfinite(found["arbiter"]).all()
    assert np.isfinite(found["t"][0, others]).all()
    assert found["arbiter"][0, 1] == pytest.approx(0.2, abs=0.08)


def test_each_band_learns_alone():
    one = lessons_of(100, lambda dials: 0.6 + 0.3 * dials[:, 2], 0.5, seed=11)
    two = lessons_of(100, lambda dials: 0.2, 0.5, seed=12)
    both = ini.learned(*(np.concatenate(pair, axis=1) for pair in zip(one, two)))
    for band, alone in enumerate((ini.learned(*one), ini.learned(*two))):
        for name, found in alone.items():
            assert np.array_equal(both[name][band], found[0], equal_nan=True)


# --- with PyTorch ---------------------------------------------------------------------------


@pytest.fixture
def tree(monkeypatch):
    torch = pytest.importorskip("torch")
    helpers.tiny_tree(monkeypatch)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    return importlib.import_module("tree")


def drawn_trees(tree, seeds=(1, 2, 3), size: float = 0.2) -> list[dict]:
    """Trees whose weights are drawn, the last layers too, so that they say something."""
    import torch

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


def inputs_drawn(rows: int, seed: int = 3):
    import torch

    x = np.random.default_rng(seed).normal(size=(rows, 971)).astype(np.float32)
    return torch.from_numpy(x)


def logistic(v):
    return 1 / (1 + np.exp(-np.asarray(v, dtype=np.float64)))


def test_the_tree_s_opinion_by_hand(tree):
    import torch

    members, x = drawn_trees(tree), inputs_drawn(40)
    found = {k: v.numpy() for k, v in ini.opinion(members, x, FEW).items()}
    assert set(found) == {"promise", "risk", *ini.PAIR_KNOBS}
    with torch.no_grad():
        outs = [tree.forward(m, x, FEW) for m in members]
    each = {
        k: np.stack([o[k].numpy().astype(np.float64) for o in outs]) for k in outs[0]
    }
    mean = {k: v.mean(axis=0) for k, v in each.items()}
    lean = 2 * logistic(mean["sized"]) - 1
    promise = lean * mean["size"]
    assert found["promise"].dtype == np.float64
    assert found["promise"] == pytest.approx(promise, rel=1e-5, abs=1e-6)
    risk = np.where(promise > 0, -mean["worst"], mean["best"])
    assert found["risk"] == pytest.approx(np.maximum(risk, 0.2), rel=1e-5)
    assert (found["risk"] == 0.2).any() and (found["risk"] > 0.2).any()
    assert (promise > 0).any() and (promise < 0).any()
    assert found["strength"] == pytest.approx(
        np.log(np.maximum(np.abs(promise), 1e-3)), abs=1e-3
    )
    spread = (2 * logistic(each["sized"]) - 1).std(axis=0)
    assert found["agree"] == pytest.approx(
        np.abs(lean) / (np.abs(lean) + spread), abs=1e-4
    )
    voices = [mean["z"], mean["up"], mean["rise"] - mean["fall"]]
    chorus = sum(np.sign(v) * np.sign(promise) for v in voices) / 3
    assert found["chorus"] == pytest.approx(chorus)
    assert set(np.round(3 * chorus).ravel()) == {-3.0, -1.0, 1.0, 3.0}


def test_the_promise_is_the_sized_lean_times_the_size(tree):
    """It is the ensemble the screen judges: its `sized lean` view, times its size."""
    members, x = drawn_trees(tree), inputs_drawn(25)
    whole = screen.tree_forecaster(members)
    at = [h - 1 for h in FEW]
    lean = screen.views_of(whole)["sized lean"](x)["z"].double()
    wanted = (lean * whole(x)["size"].double())[:, at]
    assert ini.opinion(members, x, FEW)["promise"].numpy() == pytest.approx(
        wanted.numpy(), abs=1e-5
    )


def test_trees_that_say_the_same_agree(tree):
    (one,) = drawn_trees(tree, seeds=(1,))
    found = ini.opinion([one, one], inputs_drawn(10), FEW)
    assert found["agree"].numpy() == pytest.approx(1.0)


def feed_of(monkeypatch):
    learn, judge = helpers.learning_tables(), helpers.judged_tables()
    return helpers.feeds_on_cpu(monkeypatch, learn, judge)[0], learn[1]


def test_what_came_is_what_the_tree_is_taught(monkeypatch, tree):
    """The same targets as the feed's, at every awake look; and the usual move from the curve."""
    import torch

    feed, curve = feed_of(monkeypatch)
    rows = np.arange(5, feed.count, 7)
    index = torch.as_tensor(rows)
    found = ini.outcomes(feed, index, FEW)
    wanted = feed.targets(index, FEW)
    awake = found["awake"].numpy()
    assert awake.tolist() == (wanted["awake"].numpy() > 0).tolist()
    assert awake.any() and not awake.all()
    for name in ("apart", "z"):
        assert (
            found[name].numpy()[awake].tolist() == wanted[name].numpy()[awake].tolist()
        )
    for i, row in enumerate(rows):
        for j, h in enumerate(FEW):
            if awake[i, j]:
                usual = math.sqrt(curve["b"][row + h - 1] - curve["a"][row])
                assert found["usual"][i, j].item() == pytest.approx(usual, rel=1e-12)


def test_the_knobs_are_turned_by_their_band_s_usual(tree):
    import torch

    rng = np.random.default_rng(6)
    rows = rng.normal(size=(8, 6))
    said = {k: rng.normal(size=(8, 5)) for k in ("promise", *ini.PAIR_KNOBS)}
    on = {k: torch.from_numpy(v) for k, v in said.items()}
    raw = ini.raw_knobs(torch.from_numpy(rows), on)
    assert raw.shape == (8, 5, 9)
    usual = {
        "mean": rng.normal(size=(6, 9)),
        "swing": rng.uniform(0.2, 2.0, size=(6, 9)),
    }
    found = ini.turned(raw, usual, FEW).numpy()
    assert found.shape == (8, 5, 10) and (found[:, :, 0] == 1).all()
    clipped = 0
    for i in range(8):
        for j, band in enumerate(FEW_BANDS):
            values = [*rows[i], *(said[k][i, j] for k in ini.PAIR_KNOBS)]
            for k, v in enumerate(values):
                wanted = (v - usual["mean"][band, k]) / usual["swing"][band, k]
                clipped += abs(wanted) > 3
                assert found[i, j, k + 1] == pytest.approx(min(3, max(-3, wanted)))
    assert clipped


def test_the_reckoning_by_hand(tree):
    import torch

    def on(*values):
        return torch.tensor([values], dtype=torch.float64)

    # a promise of 0.5 usual moves up and one of 0.4 down, over usual moves of 20 and 50 bps
    said = {"promise": on(0.5, -0.4), "risk": on(0.5, 0.25)}
    usual, cost = on(0.0020, 0.0050), torch.tensor([4.0], dtype=torch.float64)
    found = ini.value(on(0.6, 0.6), said, usual, cost)
    # (0.6 × 0.5 − 4/20) / 0.5 and (0.6 × 0.4 − 4/50) / 0.25
    assert found[0].tolist() == pytest.approx([0.2, 0.64])
    # a trust below zero never turns a trade round: it is worth less than nothing
    assert (ini.value(on(-0.6, -0.6), said, usual, cost) < 0).all()

    came = {"apart": on(0.0030, 0.0010), "usual": usual}
    brought = {k: v[0].tolist() for k, v in ini.gains(said, came, cost).items()}
    # long, it made 30 bps; short, it lost 10. One unit of risk is 10 and 12.5 bps
    assert brought["gross_bps"] == pytest.approx([30.0, -10.0])
    assert brought["paid_bps"] == [4.0, 4.0]
    assert brought["gross"] == pytest.approx([3.0, -0.8])
    assert brought["paid"] == pytest.approx([0.4, 0.32])


def test_trust_is_the_band_s_weights_times_the_knobs(tree):
    import torch

    rng = np.random.default_rng(7)
    weights, dials = rng.normal(size=(6, WIDTH)), rng.normal(size=(4, 5, WIDTH))
    found = ini.trust(weights, torch.from_numpy(dials), FEW).numpy()
    for i in range(4):
        for j, band in enumerate(FEW_BANDS):
            assert found[i, j] == pytest.approx(weights[band] @ dials[i, j])
    word = ini.learned(np.zeros((3, 6, WIDTH, WIDTH)), np.zeros((3, 6, WIDTH)))["word"]
    dials[:, :, 0] = 1.0
    assert (ini.trust(word, torch.from_numpy(dials), FEW) == 1).all()


def test_the_lessons_are_the_awake_looks_products(tree):
    import torch

    rng = np.random.default_rng(8)
    promise, z = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
    awake, dials = rng.random((7, 5)) < 0.7, rng.normal(size=(7, 5, WIDTH))
    xx, xy = ini.lessons(
        {"promise": torch.from_numpy(promise)},
        {"z": torch.from_numpy(z), "awake": torch.from_numpy(awake)},
        torch.from_numpy(dials),
        FEW,
    )
    assert xx.shape == (7, 6, WIDTH, WIDTH) and xy.shape == (7, 6, WIDTH)
    for i in range(7):
        for band in range(6):
            products, answers = np.zeros((WIDTH, WIDTH)), np.zeros(WIDTH)
            for j, its in enumerate(FEW_BANDS):
                if its == band and awake[i, j]:
                    seen = promise[i, j] * dials[i, j]
                    products += np.outer(seen, seen)
                    answers += seen * z[i, j]
            assert xx[i, band].numpy() == pytest.approx(products)
            assert xy[i, band].numpy() == pytest.approx(answers)
