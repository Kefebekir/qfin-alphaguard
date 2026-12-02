"""The KUTBIT tree's feed (research/kutbit/tree_data.py): each row's inputs, and at every
horizon the targets of the six specialists and the market expert.

The tests that gather batches with PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_tree_data.py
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


td = loaded("kutbit_tree_data", HERE / "tree_data.py")
curve_tests = loaded(
    "kutbit_curve_tests_for_tree", Path(__file__).parent / "test_kutbit_curve_data.py"
)
harness_tests = loaded(
    "kutbit_harness_tests_for_tree",
    Path(__file__).parent / "test_kutbit_net_harness.py",
)
import curve_data
import net_data
import skill
from labels import targets

session = curve_tests.session


def quiet(*_):
    pass


def sessions_of(seed: int, lengths=(40, 7, 25)):
    """Made-up sessions, each a stock's and QQQ's, and their curve joined in order."""
    rng = np.random.default_rng(seed)
    pairs = [(session(rng, n, beta=1.3), session(rng, n, beta=0.0)) for n in lengths]
    parts = [curve_data.session_fields(own, market) for own, market in pairs]
    curve = {k: np.concatenate([p[k] for p in parts]) for k in curve_data.FIELDS}
    return pairs, curve


def by_hand(own, market, t: int, h: int, unit: float, paid: float) -> dict:
    """A row's targets at one horizon, reckoned from the sessions themselves; `paid` is its
    round trip in bps."""
    n = len(own.open)
    stop = min(t + h, n - 1)
    entry, q_entry = own.open[t + 1], market.open[t + 1]
    theirs = targets(own, market, (h,))[h]
    scale = theirs["scale"][t]
    closes = np.arange(t + 1, stop + 1)
    hedged = (own.close[closes] / entry - 1) - own.beta * (
        market.close[closes] / q_entry - 1
    )
    q_move = market.close[stop] / q_entry - 1
    usual = unit * math.sqrt(stop - t)
    clip = skill.CLIP_TARGET
    move = float(np.clip(q_move / usual, -clip, clip))
    z = float(np.clip(theirs["z"][t], -clip, clip))
    return {
        "awake": float(t + h <= n - 1),
        "up": float(theirs["apart"][t] > 0),
        "rise": float(theirs["apart"][t] * 1e4 > paid),
        "fall": float(theirs["apart"][t] * 1e4 < -paid),
        "z": z,
        "size": abs(z),
        "worst": float(np.clip(hedged.min() / scale, -clip, clip)),
        "best": float(np.clip(hedged.max() / scale, -clip, clip)),
        "market_up": float(q_move > 0),
        "market_move": move,
        "market_size": abs(move),
        "market_worst": float(
            np.clip((market.low[closes].min() / q_entry - 1) / usual, -clip, clip)
        ),
        "apart": float(theirs["apart"][t]),
    }


HORIZONS = (1, 2, 5, 17, 24, 39, 45)  # past the close of every session too


def test_every_target_is_reckoned_from_the_sessions_themselves():
    pairs, curve = sessions_of(1)
    unit = td.market_unit(curve, np.arange(len(curve["o"])))
    rows = np.arange(len(curve["o"]))
    # round trips a bit below and above the moves' usual sizes, so every label is met
    cost = np.random.default_rng(5).uniform(0.0, 40.0, len(rows))
    found = td.tree_targets(curve, rows, HORIZONS, unit, cost)
    assert set(found) == set(td.NAMES) | {"apart"}
    start = 0
    for own, market in pairs:
        for t in range(len(own.open) - 1):
            paid = float(np.float32(cost[start + t]))
            for col, h in enumerate(HORIZONS):
                want = by_hand(own, market, t, h, unit, paid)
                for name in td.NAMES + td.CARRIED:
                    assert found[name][start + t, col] == want[name], (name, t, h)
        start += len(own.open) - 1


def test_the_market_unit_is_the_spread_of_qqq_s_one_minute_moves():
    pairs, curve = sessions_of(2)
    moves = np.concatenate(
        [market.close[1:] / market.open[1:] - 1 for _, market in pairs]
    )
    rows = np.arange(len(curve["o"]))
    assert td.market_unit(curve, rows) == moves.std()
    assert td.market_unit(curve, rows[:39]) == moves[:39].std()


def test_targets_are_bounded_and_asleep_past_the_close():
    _, curve = sessions_of(3)
    rows = np.arange(len(curve["o"]))
    cost = np.full(len(rows), 8.0)
    found = td.tree_targets(curve, rows, HORIZONS, 1e-3, cost)
    for name in ("z", "worst", "best", "market_move", "market_worst"):
        assert np.abs(found[name]).max() <= skill.CLIP_TARGET
    assert np.array_equal(found["size"], np.abs(found["z"]))
    assert np.array_equal(found["market_size"], np.abs(found["market_move"]))
    for col, h in enumerate(HORIZONS):
        assert np.array_equal(
            found["awake"][:, col] > 0, curve_data.awake(curve, rows, h)
        )
    assert (found["worst"] <= found["z"] + 1e-12).all()
    assert (found["z"] <= found["best"] + 1e-12).all()
    # a move that pays its cost rises or falls, never both; one that does not is flat
    rise, fall, up = found["rise"] > 0, found["fall"] > 0, found["up"] > 0
    assert not (rise & fall).any()
    assert (up[rise]).all() and (~up[fall]).all()
    pays = np.abs(found["apart"]) * 1e4 > 8.0
    assert np.array_equal(rise | fall, pays)
    assert rise.any() and fall.any() and (~pays).any()
    with pytest.raises(ValueError, match="at least one minute"):
        td.tree_targets(curve, rows, (0, 3), 1e-3, cost)


def test_load_gives_the_rows_their_curve_and_their_costs(tmp_path, monkeypatch):
    data = harness_tests.store_with_skill_runs(tmp_path)
    curve_data.build(data, log=quiet)
    net, curve, cost = td.load(data, "real", (2020, 2021))
    assert len(curve["o"]) == len(net["day"]) == len(cost)
    assert np.isfinite(cost).all() and (cost > 0).all()
    rows = np.arange(len(net["day"]))
    z = td.tree_targets(curve, rows, (15,), 1e-3, np.ones(len(curve["o"])))["z"][:, 0]
    assert np.array_equal(z, net["z"][:, 2])  # the network's own target at 15 minutes
    honest = td.curve_data.load
    monkeypatch.setattr(
        td.curve_data, "load", lambda *a: {k: v[:-1] for k, v in honest(*a).items()}
    )
    with pytest.raises(ValueError, match="rows of the curve"):
        td.load(data, "real", (2020, 2021))


# --- with PyTorch ---------------------------------------------------------------------------


def devices():
    torch = pytest.importorskip("torch")
    found = [torch.device("cpu")]
    if torch.cuda.is_available():
        found.append(torch.device("cuda"))
    return found


def made_up_rows(curve: dict) -> dict:
    """Network rows for `curve`: channels, scalars and minutes the batch can gather."""
    rng = np.random.default_rng(9)
    n = len(curve["o"])
    starts = np.flatnonzero(np.r_[True, curve["left"][:-1] == 0])
    session_of = np.cumsum(np.isin(np.arange(n), starts)) - 1
    minute = (
        curve["left"][starts][session_of] - curve["left"]
    )  # 0 at each session's open
    return {
        "channels": rng.normal(size=(n, len(net_data.CHANNELS))).astype(np.float32),
        "scalars": rng.normal(size=(n, len(net_data.SCALARS))).astype(np.float32),
        "z": rng.normal(size=(n, 5)),
        "minute": minute.astype(np.int16),
        "day": np.zeros(n, dtype=np.int32),
    }


def test_a_batch_s_targets_are_tree_targets_bit_for_bit():
    torch = pytest.importorskip("torch")
    _, curve = sessions_of(4)
    net = made_up_rows(curve)
    unit = td.market_unit(curve, np.arange(len(curve["o"])))
    cost = np.linspace(1.0, 3.0, len(curve["o"]))
    rows = np.array([0, 3, 38, 39, 40, 45, 46, 50, len(curve["o"]) - 1])
    want = td.tree_targets(curve, rows, HORIZONS, unit, cost)
    assert (
        want["rise"].any() and want["fall"].any()
    )  # both met, so the check means something
    for device in devices():
        mean, scale = np.zeros(971), np.ones(971)
        feed = td.TreeRows(net, curve, mean, scale, cost, unit, device)
        index = torch.as_tensor(rows, device=device)
        got = feed.targets(index, HORIZONS)
        for name in td.NAMES + td.CARRIED:
            assert np.array_equal(got[name].cpu().numpy(), want[name]), (name, device)
        x, found, paid = feed.batch(index, HORIZONS)
        assert x.shape == (len(rows), 971) and x.dtype == torch.float32
        assert np.array_equal(x.cpu().numpy(), net_data.inputs_of(net, rows))
        assert found["awake"].dtype == torch.bool
        assert np.array_equal(found["awake"].cpu().numpy(), want["awake"] > 0)
        assert np.array_equal(found["z"].cpu().numpy(), want["z"].astype(np.float32))
        assert np.array_equal(paid.cpu().numpy(), cost[rows].astype(np.float32))
        with pytest.raises(ValueError, match="at least one minute"):
            feed.targets(index, (0, 2))


def test_the_root_is_correctly_rounded_on_every_device():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(1e-8, 1e-2, 200_000), np.arange(1.0, 400.0)])
    for device in devices():
        got = td.root(torch.from_numpy(x).to(device)).cpu().numpy()
        assert np.array_equal(got, np.sqrt(x)), device
