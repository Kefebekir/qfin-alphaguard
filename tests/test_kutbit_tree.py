"""The KUTBIT tree's network (research/kutbit/tree.py), step by step.

They need PyTorch, so they run in data/llmenv; in the project's environment and in CI they are
skipped. Each step of research/kutbit/TREE_GUIDE.md has its tests:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_tree.py -k step4
"""

import importlib.util
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tree = loaded("kutbit_tree", HERE / "tree.py")
td = loaded("kutbit_tree_data_for_tree", HERE / "tree_data.py")
import net_data

FORECASTS = {
    "up",
    "rise",
    "fall",
    "sized",
    "soft",
    "z",
    "size",
    "worst",
    "best",
    "low",
    "high",
    "market_up",
    "market_move",
    "market_size",
    "market_worst",
}
MARKET = {name for name in FORECASTS if name.startswith("market_")}
SMALL = {  # widths small enough to work a tree by hand
    "EYE": 6,
    "STATE": 5,
    "IDENTITY": 4,
    "LINE": 3,
    "SPECIAL": 4,
    "MARKET_EYE": 5,
    "MARKET_STATE": 4,
    "MARKET_IDENTITY": 3,
    "MARKET_LINE": 2,
    "MARKET_SPECIAL": 3,
    "JUDGE": 3,
}


def small(monkeypatch) -> None:
    for name, value in SMALL.items():
        monkeypatch.setattr(tree, name, value)


def drawn(seed: int) -> dict:
    return tree.init(torch.Generator().manual_seed(seed), "cpu")


def shaken(params: dict, seed: int, size: float = 0.3) -> dict:
    """The parameters in double precision, every one moved away from where it starts."""
    g = torch.Generator().manual_seed(seed)
    return {
        k: (
            v.detach().double()
            + size * torch.randn(v.shape, generator=g, dtype=torch.float64)
        ).requires_grad_()
        for k, v in params.items()
    }


def made_up_targets(rows: int, horizons: int, seed: int) -> dict:
    """Targets as the feed gives them, in double precision, about 70% of the pairs awake."""
    g = torch.Generator().manual_seed(seed)
    found = {
        name: torch.randn(rows, horizons, generator=g, dtype=torch.float64)
        for name in td.NAMES
        if name != "awake"
    }
    for name in ("up", "market_up"):
        found[name] = (found[name] > 0).double()
    for name in ("size", "market_size"):
        found[name] = found[name].abs()
    found["rise"] = (found["z"] > 0.5).double()  # a move beyond a round trip of 0.5
    found["fall"] = (found["z"] < -0.5).double()
    found["awake"] = torch.rand(rows, horizons, generator=g) < 0.7
    return found


# --- step 1: the constants ------------------------------------------------------------------


def test_step1_the_constants_are_the_tree_s():
    assert tree.MOST == td.MOST == 389
    assert tree.BATCH == 4_096 and tree.HORIZONS_A_BATCH == 64
    assert tree.RATE == 0.001 and tree.BETAS == (0.9, 0.999) and tree.EPSILON == 1e-8
    assert tree.AVERAGE == 0.999
    assert tree.QUANTILES == (0.1, 0.9)
    assert (tree.EYE, tree.STATE, tree.IDENTITY, tree.LINE, tree.SPECIAL) == (
        256,
        64,
        32,
        32,
        32,
    )
    assert (
        tree.MARKET_EYE,
        tree.MARKET_STATE,
        tree.MARKET_IDENTITY,
        tree.MARKET_LINE,
        tree.MARKET_SPECIAL,
    ) == (64, 32, 16, 16, 16)
    assert tree.INPUTS == net_data.WINDOW_INPUTS + len(net_data.SCALARS) == 971


def test_step1_pytorch_is_a_tool_for_tensors_and_derivatives_only():
    source = (HERE / "tree.py").read_text()
    ready_made = (
        r"torch\.(nn|optim)\.|import torch\.(nn|optim)|from torch import (nn|optim)"
    )
    assert not re.search(ready_made, source)


def test_step1_the_market_expert_sees_qqq_s_moves_the_time_the_minutes_left_and_the_vix():
    channels, scalars = len(net_data.CHANNELS), len(net_data.SCALARS)
    n = 300
    stored = {  # each value tells its row and its channel or scalar
        "channels": (np.arange(channels)[None, :] + 10.0 * np.arange(n)[:, None]),
        "scalars": (1e5 + np.arange(scalars)[None, :] + 100.0 * np.arange(n)[:, None]),
        "minute": np.full(n, 200),
    }
    rows = np.array([150, 299])
    x = net_data.inputs_of(stored, rows)
    found = x[:, list(tree.MARKET_COLUMNS)]
    market = net_data.CHANNELS.index("market")
    for i, r in enumerate(rows):
        window = market + 10.0 * (r - 119 + np.arange(120))  # oldest minute first
        wanted = [
            stored["scalars"][r, net_data.SCALARS.index(s)]
            for s in ("time", "left", "vix")
        ]
        assert found[i].tolist() == window.tolist() + wanted
    others = np.setdiff1d(np.arange(120 * channels), tree.MARKET_COLUMNS)
    assert (x[:, others] % 10 != market).all()  # no other column of the window is QQQ's


# --- step 2: the parameters -----------------------------------------------------------------


def expected_shapes(who, inputs, eye, state, identity, line, special, specialists):
    shapes = {
        f"{who}.eye": (inputs, eye),
        f"{who}.eye_bias": (eye,),
        f"{who}.look": (eye, state),
        f"{who}.look_bias": (state,),
        f"{who}.line": (inputs, line),
        f"{who}.identity1": (3, identity),
        f"{who}.identity1_bias": (identity,),
        f"{who}.identity2": (identity, identity),
        f"{who}.identity2_bias": (identity,),
        f"{who}.gain": (identity, state),
        f"{who}.shift": (identity, state),
    }
    for name, n in specialists.items():
        shapes |= {
            f"{who}.{name}.hidden": (state, special),
            f"{who}.{name}.hidden_bias": (special,),
            f"{who}.{name}.out": (special, n),
            f"{who}.{name}.out_bias": (n,),
            f"{who}.{name}.read": (identity, n * line),
        }
    return shapes


def expected_pair(state, identity, line, special, judge):
    """The rise and fall specialists', the moderator's and the judge's shapes."""
    shapes = {}
    for name in ("rise", "fall"):
        shapes |= {
            f"kutbit.{name}.hidden": (state, special),
            f"kutbit.{name}.hidden_bias": (special,),
            f"kutbit.{name}.out": (special, 1),
            f"kutbit.{name}.out_bias": (1,),
            f"kutbit.{name}.read": (identity, line),
        }
    return shapes | {
        "kutbit.moderator": (state, 2),
        "kutbit.moderator_bias": (2,),
        "kutbit.judge.hidden": (3, judge),
        "kutbit.judge.hidden_bias": (judge,),
        "kutbit.judge.read": (identity, judge),
        "kutbit.judge.out": (judge, 2),
        "kutbit.judge.out_bias": (2,),
    }


def test_step2_the_parameters_and_their_shapes():
    params = drawn(1)
    stock = {"up": 1, "z": 1, "size": 1, "worst": 1, "best": 1, "range": 2}
    market = {"up": 1, "move": 1, "size": 1, "worst": 1}
    assert {k: tuple(v.shape) for k, v in params.items()} == (
        expected_shapes("kutbit", 971, 256, 64, 32, 32, 32, stock)
        | expected_shapes("market", 123, 64, 32, 16, 16, 16, market)
        | expected_pair(64, 32, 32, 32, 8)
        # step 1b's two heads, each a specialist of one output
        | expected_shapes("kutbit", 971, 256, 64, 32, 32, 32, {"sized": 1, "soft": 1})
    )
    # the tree of 1 December; since step 1 of the direction study, 6,710 more; since step
    # 1b, two heads of 64·32 + 32 + 32 + 1 + 32·32 = 3,137 each
    assert sum(v.numel() for v in params.values()) == 338_059 + 6_710 + 2 * 3_137
    assert (
        sum(v.numel() for k, v in params.items() if k.startswith("market.")) == 16_548
    )
    assert all(p.requires_grad and p.is_leaf for p in params.values())


def test_step2_how_each_parameter_starts():
    trees = [drawn(seed) for seed in range(1, 31)]
    starts_at_zero = re.compile(r"_bias$|\.gain$|\.shift$|\.out$|\.read$|moderator$")
    for name, p in trees[0].items():
        if (
            name == "kutbit.moderator_bias"
        ):  # each hears the other at about 12% at first
            assert all((tree_[name] == tree.SHARE_START).all() for tree_ in trees)
            assert torch.sigmoid(torch.tensor(tree.SHARE_START)) == pytest.approx(
                0.12, abs=0.005
            )
            continue
        if starts_at_zero.search(name):
            assert all((tree_[name] == 0).all() for tree_ in trees), name
            continue
        fan_in = p.shape[0]
        after_relu = not name.endswith((".line", ".identity2"))
        spread = math.sqrt((2 if after_relu else 1) / fan_in)
        # thirty trees' worth, so even the 48 numbers of a small layer tell √2 apart
        values = torch.cat([tree_[name].reshape(-1) for tree_ in trees])
        assert values.std().item() == pytest.approx(spread, rel=0.08), name
        assert abs(values.mean().item()) < 4 * spread / math.sqrt(len(values)), name


def test_step2_a_seed_draws_the_same_tree_and_another_seed_another():
    first, again, other = drawn(1), drawn(1), drawn(2)
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert not torch.equal(first["kutbit.eye"], other["kutbit.eye"])
    assert not torch.equal(first["market.look"], other["market.look"])


# --- step 3: each horizon's identity ---------------------------------------------------------


def test_step3_where_a_horizon_stands_by_hand():
    found = tree.place(torch.tensor([1, 20, 389]), torch.float64)
    for row, h in zip(found.tolist(), (1, 20, 389)):
        wanted = [
            2 * math.log(h) / math.log(389) - 1,
            2 * math.sqrt(h / 389) - 1,
            2 * h / 389 - 1,
        ]
        assert row == pytest.approx(wanted, abs=1e-15)
    assert found[0, 0].item() == -1 and found[2].tolist() == pytest.approx([1, 1, 1])


def test_step3_the_identity_by_hand(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(3), 3)
    horizons = [1, 2, 60, 389]
    for who in ("kutbit", "market"):
        p = {k: v.detach().numpy() for k, v in params.items() if k.startswith(who)}
        for row, h in zip(tree.identity(params, who, torch.tensor(horizons)), horizons):
            where = (
                2 * np.array([math.log(h) / math.log(389), math.sqrt(h / 389), h / 389])
                - 1
            )
            hidden = np.maximum(
                where @ p[f"{who}.identity1"] + p[f"{who}.identity1_bias"], 0
            )
            wanted = hidden @ p[f"{who}.identity2"] + p[f"{who}.identity2_bias"]
            assert row.detach().numpy() == pytest.approx(wanted, rel=1e-12, abs=1e-14)


def test_step3_near_horizons_have_near_identities():
    params = drawn(4)
    for who in ("kutbit", "market"):
        u = tree.identity(params, who, torch.tensor([1, 2, 5, 274, 275])).detach()
        apart_274 = (u[4] - u[3]).norm()
        assert apart_274 < 0.01 * (u[4] - u[2]).norm()  # KUTBIT-275 is not KUTBIT-5
        assert apart_274 < 0.1 * (u[1] - u[0]).norm()  # the first minutes are far apart


# --- step 4: the forecast -------------------------------------------------------------------


def by_hand(params: dict, x: torch.Tensor, horizons, cost=None) -> dict:
    """The tree's forecasts worked in numpy, a horizon and a specialist at a time; with each
    row's round trip `cost`, the judge's too."""
    p = {k: v.detach().double().numpy() for k, v in params.items()}
    x = x.double().numpy()
    raw = {}
    for who, columns, specialists in (
        ("kutbit", range(971), tree.SPECIALISTS),
        ("market", tree.MARKET_COLUMNS, tree.MARKET_SPECIALISTS),
    ):
        seen = x[:, list(columns)]
        eye = np.maximum(seen @ p[f"{who}.eye"] + p[f"{who}.eye_bias"], 0)
        look = eye @ p[f"{who}.look"] + p[f"{who}.look_bias"]
        straight = seen @ p[f"{who}.line"]
        for col, h in enumerate(horizons):
            where = (
                2 * np.array([math.log(h) / math.log(389), math.sqrt(h / 389), h / 389])
                - 1
            )
            u = (
                np.maximum(
                    where @ p[f"{who}.identity1"] + p[f"{who}.identity1_bias"], 0
                )
                @ p[f"{who}.identity2"]
                + p[f"{who}.identity2_bias"]
            )
            state = np.maximum(
                look * (1 + u @ p[f"{who}.gain"]) + u @ p[f"{who}.shift"], 0
            )
            for name, outputs in specialists.items():
                s = f"{who}.{name}"
                hidden = np.maximum(state @ p[f"{s}.hidden"] + p[f"{s}.hidden_bias"], 0)
                reads = (u @ p[f"{s}.read"]).reshape(len(outputs), -1)
                for i, output in enumerate(outputs):
                    column = raw.setdefault(output, np.empty((len(x), len(horizons))))
                    column[:, col] = (
                        hidden @ p[f"{s}.out"][:, i]
                        + p[f"{s}.out_bias"][i]
                        + straight @ reads[i]
                    )
            if who != "kutbit":
                continue
            own = {
                n: np.maximum(
                    state @ p[f"kutbit.{n}.hidden"] + p[f"kutbit.{n}.hidden_bias"], 0
                )
                for n in ("rise", "fall")
            }
            share = 1 / (
                1
                + np.exp(-(state @ p["kutbit.moderator"] + p["kutbit.moderator_bias"]))
            )
            heard = {
                "rise": (1 - share[:, :1]) * own["rise"] + share[:, :1] * own["fall"],
                "fall": (1 - share[:, 1:]) * own["fall"] + share[:, 1:] * own["rise"],
            }
            for n in ("rise", "fall"):
                column = raw.setdefault(n, np.empty((len(x), len(horizons))))
                column[:, col] = (
                    heard[n] @ p[f"kutbit.{n}.out"][:, 0]
                    + p[f"kutbit.{n}.out_bias"][0]
                    + straight @ (u @ p[f"kutbit.{n}.read"])
                )
            for n in (
                "sized",
                "soft",
            ):  # step 1b's heads, as a specialist of one output
                own = np.maximum(
                    state @ p[f"kutbit.{n}.hidden"] + p[f"kutbit.{n}.hidden_bias"], 0
                )
                column = raw.setdefault(n, np.empty((len(x), len(horizons))))
                column[:, col] = (
                    own @ p[f"kutbit.{n}.out"][:, 0]
                    + p[f"kutbit.{n}.out_bias"][0]
                    + straight @ (u @ p[f"kutbit.{n}.read"])
                )
            if cost is None:
                continue
            seen_by_judge = np.stack(
                [raw["rise"][:, col], raw["fall"][:, col], np.log1p(cost)], axis=1
            )
            hidden = np.maximum(
                seen_by_judge @ p["kutbit.judge.hidden"]
                + p["kutbit.judge.hidden_bias"]
                + u @ p["kutbit.judge.read"],
                0,
            )
            found = hidden @ p["kutbit.judge.out"] + p["kutbit.judge.out_bias"]
            for i, n in enumerate(("beyond_up", "beyond_down")):
                raw.setdefault(n, np.empty((len(x), len(horizons))))[:, col] = found[
                    :, i
                ]

    def softplus(v):
        return np.log1p(np.exp(v))

    center, half = raw.pop("center"), softplus(raw.pop("width"))
    raw["size"], raw["market_size"] = (
        softplus(raw["size"]),
        softplus(raw["market_size"]),
    )
    raw["low"], raw["high"] = center - half, center + half
    return raw


def test_step4_a_new_tree_forecasts_nothing():
    x = torch.randn(50, 971)
    out = tree.forward(drawn(5), x, [1, 2, 30, 275, 389])
    assert (
        set(out)
        == FORECASTS
        == (set(td.NAMES) - {"awake"})
        | {
            "low",
            "high",
            *tree.BY_SIZE,
        }
    )
    half = torch.log(torch.tensor(2.0))  # softplus(0)
    wanted = dict.fromkeys(FORECASTS, 0.0) | {
        "size": half,
        "market_size": half,
        "low": -half,
        "high": half,
    }
    for name, value in wanted.items():
        assert out[name].shape == (50, 5)
        assert (out[name] == value).all(), name


def test_step4_the_forecast_by_hand(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(6), 6)
    x = torch.randn(
        7, 971, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )
    horizons = [1, 3, 59, 274, 389]
    found = tree.forward(params, x, horizons)
    wanted = by_hand(params, x, horizons)
    assert set(found) == set(wanted) == FORECASTS
    for name in FORECASTS:
        assert found[name].detach().numpy() == pytest.approx(
            wanted[name], rel=1e-10, abs=1e-12
        ), name
    # the horizons may come as a tensor, a range or a list
    again = tree.forward(params, x, torch.tensor(horizons))
    assert all(torch.equal(found[k], again[k]) for k in FORECASTS)
    # given each row's round trip, the judge too
    cost = torch.linspace(0.5, 9.0, 7, dtype=torch.float64)
    judged = tree.forward(params, x, horizons, cost)
    wanted = by_hand(params, x, horizons, cost.numpy())
    assert set(judged) == FORECASTS | {"beyond_up", "beyond_down"}
    for name in ("beyond_up", "beyond_down", "rise", "fall"):
        assert judged[name].detach().numpy() == pytest.approx(
            wanted[name], rel=1e-10, abs=1e-12
        ), name


def test_step4_at_first_every_horizon_looks_the_same_way(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(7), 7)
    with torch.no_grad():
        for name, p in params.items():
            if name.endswith((".gain", ".shift", ".read")):
                p.zero_()
    x = torch.randn(9, 971, dtype=torch.float64)
    out = tree.forward(params, x, [1, 30, 389])
    for name, v in out.items():
        assert torch.allclose(v[:, 1:], v[:, :1].expand(-1, 2), rtol=1e-12, atol=0), (
            name
        )
    with torch.no_grad():  # once the identity sets a gain, the horizons part ways
        params["kutbit.gain"].add_(0.5)
    z = tree.forward(params, x, [1, 30, 389])["z"]
    assert not torch.allclose(z[:, 0], z[:, 2])


def test_step4_the_market_expert_sees_only_qqq_s_columns(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(8), 8)
    g = torch.Generator().manual_seed(8)
    x = torch.randn(20, 971, generator=g, dtype=torch.float64)
    horizons = [1, 15, 200]
    before = tree.forward(params, x, horizons)
    others = sorted(set(range(971)) - set(tree.MARKET_COLUMNS))
    moved = x.clone()
    moved[:, others] += torch.randn(20, len(others), generator=g, dtype=torch.float64)
    after = tree.forward(params, moved, horizons)
    for name in FORECASTS:
        if name in MARKET:
            assert torch.equal(before[name], after[name]), name
        else:
            assert not torch.allclose(before[name], after[name]), name
    for column in (
        tree.MARKET_COLUMNS[0],
        tree.MARKET_COLUMNS[-1],
    ):  # 2 hours ago; the VIX
        nudged = x.clone()
        nudged[:, column] += 1.0
        found = tree.forward(params, nudged, horizons)
        assert all(not torch.allclose(before[m], found[m]) for m in MARKET), column


def test_step4_each_specialist_answers_for_its_own_forecasts(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(9), 9)
    x = torch.randn(11, 971, dtype=torch.float64)
    horizons = [2, 45, 300]
    before = tree.forward(params, x, horizons)
    owners = {
        "kutbit.up": {"up"},
        "kutbit.z": {"z"},
        "kutbit.size": {"size"},
        "kutbit.worst": {"worst"},
        "kutbit.best": {"best"},
        "kutbit.range": {"low", "high"},
        "kutbit.sized": {"sized"},
        "kutbit.soft": {"soft"},
        "market.up": {"market_up"},
        "market.move": {"market_move"},
        "market.size": {"market_size"},
        "market.worst": {"market_worst"},
    }
    # rise and fall hear each other through the moderator, so each of the three moves both
    owners |= {
        "kutbit.rise": {"rise", "fall"},
        "kutbit.fall": {"rise", "fall"},
        "kutbit.moderator": {"rise", "fall"},
    }
    for prefix, mine in owners.items():
        changed = {
            k: v + 0.5
            if k.startswith((prefix + ".", prefix + "_")) or k == prefix
            else v
            for k, v in params.items()
        }
        after = tree.forward(changed, x, horizons)
        for name in FORECASTS:
            if name in mine:
                assert not torch.allclose(before[name], after[name]), (prefix, name)
            else:
                assert torch.equal(before[name], after[name]), (prefix, name)


def test_step4_the_range_never_crosses_and_no_size_is_below_zero(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(10), 10, size=3.0)
    x = 5 * torch.randn(200, 971, dtype=torch.float64)
    out = tree.forward(params, x, range(1, 390, 7))
    assert (out["low"] <= out["high"]).all()
    assert (out["size"] >= 0).all() and (out["market_size"] >= 0).all()
    assert out["z"].std() > 1  # the shaken tree forecasts wildly, and still


def test_step4_the_moderator_sets_how_much_rise_and_fall_hear_each_other(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(15), 15)
    x = torch.randn(12, 971, dtype=torch.float64)
    horizons = [3, 90]

    def rise_with(bias: float, moved: str) -> torch.Tensor:
        changed = dict(params)
        changed["kutbit.moderator"] = torch.zeros_like(params["kutbit.moderator"])
        changed["kutbit.moderator_bias"] = torch.full_like(
            params["kutbit.moderator_bias"], bias
        )
        before = tree.forward(changed, x, horizons)["rise"]
        changed[moved] = params[moved] + 0.7
        return before, tree.forward(changed, x, horizons)["rise"]

    # deaf: rise hears nothing of fall's hidden layer
    before, after = rise_with(-60.0, "kutbit.fall.hidden")
    assert torch.equal(before, after)
    # all ears: rise hears only fall's hidden layer, nothing of its own
    before, after = rise_with(60.0, "kutbit.rise.hidden")
    assert torch.equal(before, after)
    before, after = rise_with(60.0, "kutbit.fall.hidden")
    assert not torch.allclose(before, after)


def test_step4_the_judge_reads_the_round_trip_and_the_pair_does_not(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(16), 16)
    x = torch.randn(8, 971, dtype=torch.float64)
    cheap = tree.forward(
        params, x, [5, 120], torch.full((8,), 1.0, dtype=torch.float64)
    )
    dear = tree.forward(params, x, [5, 120], torch.full((8,), 9.0, dtype=torch.float64))
    for name in ("rise", "fall", "sized", "soft"):  # none of them sees the round trip
        assert torch.equal(cheap[name], dear[name]), name
    assert not torch.allclose(cheap["beyond_up"], dear["beyond_up"])
    assert "beyond_up" not in tree.forward(
        params, x, [5, 120]
    )  # no round trip, no judge


def test_step4_a_horizon_is_at_least_one_minute():
    with pytest.raises(ValueError, match="at least one minute"):
        tree.forward(drawn(11), torch.randn(3, 971), [0, 5])


# --- step 5: the loss -----------------------------------------------------------------------


def test_step5_softplus_never_overflows_and_its_slope_at_zero_is_one_half():
    x = torch.linspace(-30, 30, 601, dtype=torch.float64, requires_grad=True)
    y = tree.softplus(x)
    xs = x.detach().numpy()
    assert y.detach().numpy() == pytest.approx(np.log1p(np.exp(xs)), rel=1e-12)
    y.sum().backward()
    assert x.grad.numpy() == pytest.approx(1 / (1 + np.exp(-xs)), rel=1e-12)
    zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    tree.softplus(zero).sum().backward()
    assert zero.grad.tolist() == [0.5, 0.5, 0.5]
    assert tree.softplus(torch.tensor([-1000.0, 1000.0])).tolist() == [0.0, 1000.0]


def test_step5_the_cross_entropy_of_a_chance_given_as_a_logit():
    logit = torch.tensor(
        [-3.0, -0.5, 0.0, 0.0, 2.0, 7.0], dtype=torch.float64, requires_grad=True
    )
    y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    found = tree.cross_entropy(logit, y)
    chance = 1 / (1 + np.exp(-logit.detach().numpy()))
    ys = y.numpy()
    wanted = -(ys * np.log(chance) + (1 - ys) * np.log(1 - chance))
    assert found.detach().numpy() == pytest.approx(wanted, rel=1e-12)
    found.sum().backward()  # its slope is the chance less y, at a logit of zero too
    assert logit.grad.numpy() == pytest.approx(chance - ys, rel=1e-12, abs=1e-15)
    far = tree.cross_entropy(
        torch.tensor([1e3, -1e3, 1e3]), torch.tensor([1.0, 1.0, 0.0])
    )
    assert far.tolist() == [0.0, 1000.0, 1000.0]


def test_step5_the_pinball_loss_is_smallest_at_the_quantile():
    assert tree.pinball(torch.tensor([2.0, -2.0]), 0.1).tolist() == pytest.approx(
        [0.2, 1.8]
    )
    assert tree.pinball(torch.tensor([2.0, -2.0]), 0.9).tolist() == pytest.approx(
        [1.8, 0.2]
    )
    rng = np.random.default_rng(5)
    y = torch.tensor(rng.lognormal(0, 0.7, 20_000) - 1.3)  # leaning to one side
    grid = torch.linspace(-2, 3, 2001, dtype=torch.float64)
    for q in (0.1, 0.9):
        costs = torch.stack([tree.pinball(y - g, q).mean() for g in grid])
        assert grid[costs.argmin()].item() == pytest.approx(
            np.quantile(y.numpy(), q), abs=0.005
        )


def test_step5_the_loss_by_hand():
    rng = np.random.default_rng(6)
    judged = FORECASTS | {"beyond_up", "beyond_down"}
    out = {name: torch.tensor(rng.normal(size=(3, 4))) for name in judged}
    targets = made_up_targets(3, 4, seed=6)
    total, parts = tree.loss(out, targets)
    assert set(parts) == (FORECASTS | {"beyond"})
    awake = targets["awake"].numpy()
    o = {k: v.numpy()[awake] for k, v in out.items()}
    t = {k: v.numpy()[awake] for k, v in targets.items() if k != "awake"}

    def entropy(logit, y):
        chance = 1 / (1 + np.exp(-logit))
        return -(y * np.log(chance) + (1 - y) * np.log(1 - chance))

    def pinball(miss, q):
        return np.where(miss > 0, q * miss, (q - 1) * miss)

    flat = 1 - t["rise"] - t["fall"]
    spread = np.log(1 + np.exp(o["beyond_up"]) + np.exp(o["beyond_down"]))
    chance = {  # the judge's chance of what came: up, flat or down
        "up": o["beyond_up"] - spread,
        "flat": -spread,
        "down": o["beyond_down"] - spread,
    }
    soft_label = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in t["z"]])
    wanted = {
        "up": entropy(o["up"], t["up"]).mean(),
        "rise": entropy(o["rise"], t["rise"]).mean(),
        "fall": entropy(o["fall"], t["fall"]).mean(),
        "sized": (np.abs(t["z"]) * entropy(o["sized"], t["up"])).mean(),
        "soft": entropy(o["soft"], soft_label).mean(),
        "beyond": -(
            t["rise"] * chance["up"]
            + flat * chance["flat"]
            + t["fall"] * chance["down"]
        ).mean(),
        "market_up": entropy(o["market_up"], t["market_up"]).mean(),
        "low": pinball(t["z"] - o["low"], 0.1).mean(),
        "high": pinball(t["z"] - o["high"], 0.9).mean(),
    }
    for name in ("z", "size", "worst", "best"):
        wanted[name] = ((o[name] - t[name]) ** 2).mean()
    for name in ("market_move", "market_size", "market_worst"):
        wanted[name] = ((o[name] - t[name]) ** 2).mean()
    for name in FORECASTS | {"beyond"}:
        assert parts[name].item() == pytest.approx(wanted[name], rel=1e-12), name
    assert total.item() == pytest.approx(sum(wanted.values()), rel=1e-12)
    assert ((t["rise"] + t["fall"]) <= 1).all() and flat.any() and t["fall"].any()
    # the ruler forecasts no rise, no fall, no judge and neither head of step 1b: its loss
    # leaves them out
    missing = ("rise", "fall", "beyond_up", "sized", "soft")
    ruler = {k: v for k, v in out.items() if k not in missing}
    assert set(tree.loss(ruler, targets)[1]) == FORECASTS - set(missing)


def test_step5_the_soft_label_is_the_chance_that_the_drift_was_up():
    z = torch.tensor([-8.0, -1.0, 0.0, 0.1, 1.0, 2.0, 8.0], dtype=torch.float64)
    found = tree.normal_chance(z)
    wanted = [0.5 * math.erfc(-v / math.sqrt(2)) for v in z.tolist()]
    assert found.tolist() == pytest.approx(wanted, rel=1e-14)
    assert found[2] == 0.5 and found[3] == pytest.approx(0.5398, abs=1e-4)
    assert found[4] == pytest.approx(0.8413, abs=1e-4)
    assert found[0] == pytest.approx(6.221e-16, rel=1e-3)  # exact far below zero too
    # a drift with nothing known of it before (drawn evenly from −10 to 10), and a move that
    # is the drift plus a usual move's noise: of the moves near z, the share whose drift was up
    rng = np.random.default_rng(11)
    drift = rng.uniform(-10, 10, 2_000_000)
    move = drift + rng.normal(size=drift.size)
    for at in (-1.5, -0.5, 0.1, 1.0, 2.0):
        near = np.abs(move - at) < 0.05
        share = (drift[near] > 0).mean()
        assert share == pytest.approx(0.5 * math.erfc(-at / math.sqrt(2)), abs=0.02), at


def test_step5_what_the_heads_of_step_1b_learn_to_say():
    """At the chance each loss is smallest at, its slope is zero: one logit for many pairs."""
    rng = np.random.default_rng(12)
    z = torch.tensor(rng.normal(0.3, 1.2, 5_000)).clamp(-5, 5)[:, None]
    targets = {
        "awake": torch.ones_like(z, dtype=torch.bool),
        "up": (z > 0).double(),
        "z": z,
    }
    rest = {  # what the other parts need, so that tree.loss runs
        name: torch.zeros_like(z) for name in FORECASTS - set(tree.BY_SIZE)
    }
    targets |= {name: torch.zeros_like(z) for name in td.NAMES if name not in targets}
    sized = (z.clamp(min=0).sum() / z.abs().sum()).item()  # E[z⁺] / E|z|
    soft = tree.normal_chance(z).mean().item()  # E[Φ(z)]
    for name, chance in (("sized", sized), ("soft", soft)):
        for nudge, sign in ((0.0, 0), (0.05, 1), (-0.05, -1)):
            logit = torch.tensor(
                math.log(chance / (1 - chance)) + nudge,
                dtype=torch.float64,
                requires_grad=True,
            )
            out = rest | {n: torch.zeros_like(z) for n in tree.BY_SIZE}
            out[name] = logit.expand_as(z)
            _, parts = tree.loss(out, targets)
            parts[name].backward()
            if sign == 0:
                assert abs(logit.grad.item()) < 1e-12, name
            else:  # beyond it, the slope pulls back
                assert math.copysign(1, logit.grad.item()) == sign, (name, nudge)
    # the sized head's lean, twice its chance less one, is the mean move over the mean size
    assert 2 * sized - 1 == pytest.approx((z.mean() / z.abs().mean()).item(), rel=1e-12)
    # and the soft head's chance lies nearer one half than the rate of up: each move's label is
    # itself unsure of the drift
    assert 0.5 < soft < (z > 0).double().mean().item()


def test_step5_asleep_pairs_learn_nothing():
    rng = np.random.default_rng(7)

    def outputs():
        return {
            k: torch.tensor(rng.normal(size=(5, 3)), requires_grad=True)
            for k in FORECASTS | {"beyond_up", "beyond_down"}
        }

    out = outputs()
    targets = made_up_targets(5, 3, seed=7)
    asleep = ~targets["awake"]
    assert asleep.any() and targets["awake"].any()
    clean_total, _ = tree.loss(out, targets)
    clean_total.backward()
    clean = {k: v.grad.clone() for k, v in out.items()}
    garbage = {
        k: v if k == "awake" else torch.where(asleep, float("nan"), v)
        for k, v in targets.items()
    }
    garbage["rise"] = torch.where(asleep, 7.0, targets["rise"])
    garbage["worst"] = torch.where(asleep, 1e300, targets["worst"])
    # z feeds the most parts, step 1b's weight and soft label among them
    for wild in (float("inf"), float("nan"), -float("inf")):
        garbage["z"] = torch.where(asleep, wild, targets["z"])
        for v in out.values():
            v.grad = None
        total, _ = tree.loss(out, garbage)
        total.backward()
        assert total.item() == clean_total.item(), wild
        for name, v in out.items():
            assert torch.isfinite(v.grad).all(), (name, wild)
            assert torch.equal(v.grad, clean[name]), (name, wild)
            assert (v.grad[asleep] == 0).all(), (name, wild)


def test_step5_a_batch_with_nobody_awake_has_no_loss():
    out = {
        k: torch.ones(2, 2, requires_grad=True)
        for k in FORECASTS | {"beyond_up", "beyond_down"}
    }
    targets = made_up_targets(2, 2, seed=8)
    targets["awake"] = torch.zeros(2, 2, dtype=torch.bool)
    total, parts = tree.loss(out, targets)
    assert total.item() == 0 and all(v.item() == 0 for v in parts.values())


def test_step5_the_derivatives_match_small_differences(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(12), 12)
    names = list(params)
    x = torch.randn(
        6, 971, generator=torch.Generator().manual_seed(12), dtype=torch.float64
    )
    targets = made_up_targets(6, 3, seed=12)

    cost = torch.linspace(0.5, 4.0, 6, dtype=torch.float64)

    def of(*values):  # with the judge, so its derivatives are checked too
        total, _ = tree.loss(
            tree.forward(dict(zip(names, values)), x, [1, 7, 389], cost), targets
        )
        return total

    every = tuple(params[k] for k in names)
    assert torch.autograd.gradcheck(of, every, fast_mode=True)
    # every number of the parameters but the two big input layers', one at a time
    few = [k for k in names if not k.endswith((".eye", ".line"))]

    def of_few(*values):
        return of(*[dict(zip(few, values)).get(k, params[k]) for k in names])

    assert torch.autograd.gradcheck(of_few, tuple(params[k] for k in few))


# --- step 6: Adam, by hand ------------------------------------------------------------------


def two_parameters() -> dict:
    return {
        "a.eye": torch.tensor([[1.0, -2.0]], requires_grad=True),  # a weight: decayed
        "a.eye_bias": torch.tensor(
            [0.5, 0.5], requires_grad=True
        ),  # a bias: not decayed
    }


def test_step6_two_steps_of_adam_by_hand():
    params, decay = two_parameters(), 0.1
    memory = tree.adam(params)
    grads = [
        {"a.eye": torch.tensor([[0.2, -4.0]]), "a.eye_bias": torch.tensor([1e-3, 0.0])},
        {"a.eye": torch.tensor([[-0.1, 2.0]]), "a.eye_bias": torch.tensor([3.0, -1.0])},
    ]
    p = {k: v.detach().numpy().copy() for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    b1, b2, rate = 0.9, 0.999, 0.001
    for t, g in enumerate(grads, start=1):
        for name, tensor in params.items():
            tensor.grad = g[name].clone()
        tree.step(params, memory, decay)
        for name in params:
            gn = g[name].numpy()
            m[name] = b1 * m[name] + (1 - b1) * gn
            v[name] = b2 * v[name] + (1 - b2) * gn * gn
            m_hat, v_hat = m[name] / (1 - b1**t), v[name] / (1 - b2**t)
            if name == "a.eye":  # a weight shrinks first; a bias does not
                p[name] = p[name] * (1 - rate * decay)
            p[name] = p[name] - rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        assert memory["step"] == t
        for name, tensor in params.items():
            assert tensor.detach().numpy() == pytest.approx(p[name], rel=1e-5, abs=1e-7)
            assert tensor.grad is None  # cleared for the next backward pass


def test_step6_a_first_step_moves_each_number_by_the_rate_whatever_its_gradient():
    params = two_parameters()
    memory = tree.adam(params)
    params["a.eye"].grad = torch.tensor([[1e-4, -500.0]])
    params["a.eye_bias"].grad = torch.tensor([7.0, -0.02])
    before = {k: v.detach().clone() for k, v in params.items()}
    tree.step(params, memory, decay=0.0)
    for name in params:
        moved = (params[name].detach() - before[name]).abs().reshape(-1)
        assert moved.numpy() == pytest.approx([tree.RATE, tree.RATE], rel=1e-3)


def test_step6_without_a_gradient_only_the_weights_shrink():
    params = two_parameters()
    memory = tree.adam(params)
    for p in params.values():
        p.grad = torch.zeros_like(p)
    tree.step(params, memory, decay=0.1)
    assert params["a.eye"].detach().reshape(-1).tolist() == pytest.approx(
        [1.0 * (1 - 1e-4), -2.0 * (1 - 1e-4)]
    )
    assert params["a.eye_bias"].detach().tolist() == [0.5, 0.5]


def test_step6_every_weight_decays_and_no_bias_does():
    for name, p in drawn(13).items():
        assert tree.decayed(name) == (p.dim() == 2) == (not name.endswith("_bias")), (
            name
        )


def test_step6_the_average_of_the_weights_by_hand(monkeypatch):
    monkeypatch.setattr(tree, "AVERAGE", 0.5)
    params = two_parameters()
    average = tree.averaging(params)
    for value in (1.0, 3.0, -2.0):  # the weights after three steps of Adam
        with torch.no_grad():
            for p in params.values():
                p.fill_(value)
        tree.averaged_step(params, average)
    # the weights of t steps ago count 0.5^t as much as the last, and all add up to one
    wanted = (0.25 * 1.0 + 0.5 * 3.0 + 1.0 * -2.0) / (0.25 + 0.5 + 1.0)
    assert average["step"] == 3
    for found in tree.mean_of(average).values():
        assert found.reshape(-1).tolist() == pytest.approx([wanted, wanted])
        assert not found.requires_grad


def test_step6_after_one_step_the_average_is_the_weights():
    params = two_parameters()
    average = tree.averaging(params)
    tree.averaged_step(params, average)
    for name, found in tree.mean_of(average).items():
        assert torch.allclose(found, params[name].detach())


# --- step 7: learning -----------------------------------------------------------------------

NOISE = 0.6  # the usual spread of the planted targets' noise
LAST = tree.MARKET_COLUMNS[119]  # QQQ's move in the window's last minute


def slope(h: torch.Tensor) -> torch.Tensor:
    """The planted edge of each horizon: +0.8 at one minute, 0 at about 20, −0.8 at 389."""
    return 0.8 * torch.cos(math.pi * torch.log(h.double()) / math.log(tree.MOST))


def spread(x3: torch.Tensor) -> torch.Tensor:
    """How wild a row's moves are: NOISE where its fourth input is zero, more above."""
    return NOISE * torch.exp(0.4 * x3)


class Planted:
    """A feed like tree_data.TreeRows, with targets planted in the inputs, as in a market whose
    edge changes with the horizon and whose moves are wilder on some rows than on others. At
    horizon h a stock's z is slope(h) times its first input, plus noise whose spread grows with
    its fourth input; its worst and best moments are bends no straight line sees, −|x1| and
    |x2|, plus noise; QQQ's move is 0.8 times its last minute's in the window, plus noise. Each
    row has its own minutes left before the close. It keeps what it was asked."""

    def __init__(self, seed: int, count: int):
        g = torch.Generator().manual_seed(seed)
        self.count, self.device = count, torch.device("cpu")
        self.x = torch.randn(count, tree.INPUTS, generator=g)
        self.left = torch.randint(0, tree.MOST, (count,), generator=g)
        self.noise = torch.randn(count, tree.MOST, generator=g)
        self.other = torch.randn(count, tree.MOST, generator=g)
        self.market_noise = torch.randn(count, tree.MOST, generator=g)
        self.asked = []

    def batch(self, index, horizons):
        self.asked.append((index.clone(), list(horizons)))
        h = torch.as_tensor(list(horizons))
        x = self.x[index]
        z = slope(h)[None, :].float() * x[:, :1]
        z = (z + spread(x[:, 3:4]) * self.noise[index][:, h - 1]).clamp(-5, 5)
        other = 0.3 * self.other[index][:, h - 1]
        m = 0.8 * x[:, [LAST]] + NOISE * self.market_noise[index][:, h - 1]
        targets = {
            "awake": (h[None, :] - 1) <= self.left[index][:, None],
            "up": (z > 0).float(),
            "z": z,
            "size": z.abs(),
            "worst": -x[:, 1:2].abs() + other,
            "best": x[:, 2:3].abs() - other,
            "market_up": (m > 0).float(),
            "market_move": m,
            "market_size": m.abs(),
            "market_worst": torch.minimum(m, torch.zeros(())) - 0.3,
            "rise": (
                z > 0.5
            ).float(),  # a move beyond a round trip of half a usual move
            "fall": (z < -0.5).float(),
        }
        return x, targets, torch.ones(len(index))


LEARNING = SMALL | {  # a small tree that learns the planted rows in seconds
    "EYE": 32,
    "STATE": 16,
    "IDENTITY": 8,
    "LINE": 8,
    "SPECIAL": 16,
    "MARKET_EYE": 32,
    "MARKET_STATE": 16,
    "MARKET_IDENTITY": 8,
    "MARKET_LINE": 8,
    "MARKET_SPECIAL": 16,
    "BATCH": 256,
    "HORIZONS_A_BATCH": 16,
    "RATE": 0.01,
}


@pytest.fixture(scope="module")
def planted():
    """A small tree learned on planted rows, its forecasts of fresh planted rows at the judged
    horizons, and those rows."""
    saved = {name: getattr(tree, name) for name in LEARNING}
    for name, value in LEARNING.items():
        setattr(tree, name, value)
    try:
        params = tree.learn(Planted(1, 16_384), 0.0, 1, 10, lambda e, p: None)
    finally:
        for name, value in saved.items():
            setattr(tree, name, value)
    fresh = Planted(
        2, 4_096
    )  # its round trips are one bps, as Planted.batch gives them
    return tree.forecast(params, fresh.x, JUDGED, torch.ones(len(fresh.x))), fresh


JUDGED = (1, 5, 100, 300)  # the edge's slope is +0.80, +0.53, −0.60 and −0.79


def normal(x: torch.Tensor) -> tuple:
    """The standard normal's chance below x, and its density at x."""
    below = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return below, torch.exp(-(x**2) / 2) / math.sqrt(2 * math.pi)


def expected(fresh: Planted, h: int) -> dict:
    """What a perfect tree would know at horizon h, and the z that came."""
    mean = slope(torch.tensor(h)) * fresh.x[:, 0].double()
    wild = spread(fresh.x[:, 3].double())
    up, density = normal(mean / wild)  # the chance that z is above zero
    return {
        "z": mean,
        "spread": wild,
        "up": up,
        "size": mean * (2 * up - 1) + 2 * wild * density,  # E|z|
        "came": mean + wild * fresh.noise[:, h - 1].double(),
    }


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.corrcoef(a.double().numpy(), b.double().numpy())[0, 1])


def test_step7_each_kutbit_learns_its_own_horizon_s_edge(planted):
    out, fresh = planted
    for col, h in enumerate(JUDGED):
        truth = expected(fresh, h)["z"]
        found = out["z"][:, col].double()
        assert correlation(found, truth) > 0.95, h
        fitted = (found * truth).sum() / (truth * truth).sum()  # the slope it learned
        assert fitted.item() == pytest.approx(1.0, abs=0.3), h


def test_step7_rise_fall_and_the_judge_learn_which_way_pays(planted):
    out, fresh = planted
    for col, h in enumerate(JUDGED):
        edge = expected(fresh, h)[
            "z"
        ]  # the planted edge, slope(h) times the first input
        lean = (out["rise"][:, col] - out["fall"][:, col]).double()
        judged = (out["beyond_up"][:, col] - out["beyond_down"][:, col]).double()
        assert correlation(lean, edge) > 0.9, h
        assert correlation(judged, edge) > 0.9, h
        flat = 1 - out["beyond_up"][:, col] - out["beyond_down"][:, col]
        assert ((flat > 0) & (flat < 1)).all(), h


def test_step7_the_heads_of_step_1b_learn_the_direction_by_the_move_s_size(planted):
    out, fresh = planted
    for col, h in enumerate(JUDGED):
        truth = expected(fresh, h)
        mean, wild = truth["z"], truth["spread"]
        _, density = normal(mean / wild)
        # z is normal, mean m and spread s: E[z⁺] = m·Φ(m/s) + s·φ(m/s), and E[Φ(z)] is
        # Φ(m / √(1 + s²))
        sized = (mean * truth["up"] + wild * density) / truth["size"]
        soft, _ = normal(mean / torch.sqrt(1 + wild**2))
        found = {name: out[name][:, col].double() for name in tree.BY_SIZE}
        assert (found["sized"] - sized).abs().mean().item() < 0.1, h
        assert (found["soft"] - soft).abs().mean().item() < 0.06, h
        for name in tree.BY_SIZE:  # each lean follows the planted edge
            assert correlation(2 * found[name] - 1, mean) > 0.9, (name, h)
        # where m/s is between 0.25 and 1 in size, how much surer than up's true chance each
        # head is: sized about +0.085 surer, soft about 0.094 less sure, up itself neither.
        # Over four seeds the trees found +0.040 to +0.083, −0.097 to −0.076 and −0.012 to
        # +0.022
        assert surer_than_up(found["sized"], truth) > 0.03, h
        assert surer_than_up(found["soft"], truth) < -0.06, h
        assert abs(surer_than_up(out["up"][:, col].double(), truth)) < 0.03, h


def surer_than_up(chance: torch.Tensor, truth: dict) -> float:
    """How much surer than up's true chance `chance` is on average, on the side the edge leans,
    where the edge over the spread is between 0.25 and 1 in size."""
    r = truth["z"] / truth["spread"]
    mid = (r.abs() >= 0.25) & (r.abs() <= 1)
    return ((chance[mid] - truth["up"][mid]) * torch.sign(r[mid])).mean().item()


def test_step7_its_chances_are_calibrated(planted):
    out, fresh = planted
    chances, came_up = [], []
    for col, h in enumerate(JUDGED):
        truth = expected(fresh, h)
        found = out["up"][:, col].double()
        assert (found - truth["up"]).abs().mean().item() < 0.1, h
        chances.append(found)
        came_up.append((truth["came"] > 0).double())
    chances, came_up = torch.cat(chances), torch.cat(came_up)
    edges = torch.quantile(chances, torch.linspace(0, 1, 11, dtype=torch.float64))
    for lo, hi in itertools.pairwise(edges):  # in each tenth, up as often as it said
        inside = (chances >= lo) & (chances <= hi)
        assert abs(chances[inside].mean() - came_up[inside].mean()).item() < 0.05


def test_step7_its_range_holds_80_percent_and_widens_with_the_spread(planted):
    out, fresh = planted
    for col, h in enumerate(JUDGED):
        truth = expected(fresh, h)
        below = (truth["came"] < out["low"][:, col]).double().mean().item()
        above = (truth["came"] > out["high"][:, col]).double().mean().item()
        assert below == pytest.approx(0.1, abs=0.04), h
        assert above == pytest.approx(0.1, abs=0.04), h
        width = out["high"][:, col] - out["low"][:, col]
        assert correlation(width, truth["spread"]) > 0.9, h


def test_step7_its_size_follows_the_spread_and_its_moments_the_bends(planted):
    out, fresh = planted
    for col, h in enumerate(JUDGED):
        truth = expected(fresh, h)
        assert correlation(out["size"][:, col], truth["spread"]) > 0.5, h
        assert correlation(out["worst"][:, col], -fresh.x[:, 1].abs()) > 0.8, h
        assert correlation(out["best"][:, col], fresh.x[:, 2].abs()) > 0.8, h


def test_step7_the_market_expert_learns_qqq_s_move(planted):
    out, fresh = planted
    move = 0.8 * fresh.x[:, LAST].double()
    for col in range(len(JUDGED)):
        assert correlation(out["market_move"][:, col], move) > 0.98
        chance, _ = normal(move / NOISE)
        gap = (out["market_up"][:, col].double() - chance).abs().mean().item()
        assert gap < 0.06


def test_step7_each_epoch_sees_every_row_once_and_each_batch_new_horizons(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 100)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 16)
    feed = Planted(5, 1_050)
    seen = []
    tree.learn(feed, 0.01, 7, 3, lambda epoch, params: seen.append(epoch))
    assert seen == [1, 2, 3]
    assert [len(index) for index, _ in feed.asked] == ([100] * 10 + [50]) * 3
    epochs = [
        torch.cat([i for i, _ in feed.asked[e * 11 : (e + 1) * 11]]) for e in range(3)
    ]
    for order in epochs:
        assert torch.equal(order.sort().values, torch.arange(1_050))
    assert not torch.equal(epochs[0], epochs[1])
    drawn_ones = [h for _, h in feed.asked]
    for h in drawn_ones:
        assert len(h) == len(set(h)) == 16 and h == sorted(h)
        assert 1 <= h[0] and h[-1] <= tree.MOST
    assert len({tuple(h) for h in drawn_ones}) == len(drawn_ones)


def test_step7_horizons_are_drawn_evenly_in_log_h(monkeypatch):
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 1)
    g = torch.Generator().manual_seed(9)
    found = np.array([tree.drawn_horizons(g, "cpu")[0] for _ in range(20_000)])
    chance = 1 / np.arange(1, 390)
    chance /= chance.sum()
    for lo, hi in ((1, 1), (1, 5), (6, 15), (16, 30), (31, 60), (61, 120), (121, 389)):
        share = ((found >= lo) & (found <= hi)).mean()
        assert share == pytest.approx(chance[lo - 1 : hi].sum(), abs=0.015), (lo, hi)
    monkeypatch.setattr(
        tree, "HORIZONS_A_BATCH", 64
    )  # the first minutes, nearly always
    batches = [tree.drawn_horizons(g, "cpu") for _ in range(500)]
    assert np.mean([set(range(1, 6)) <= set(b) for b in batches]) > 0.9


def test_step7_a_seed_gives_the_same_tree_and_another_seed_another(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 128)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)

    def learned(seed):
        return tree.learn(Planted(6, 512), 0.01, seed, 2, lambda e, p: None)

    first, again, other = learned(1), learned(1), learned(2)
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert not torch.equal(first["kutbit.eye"], other["kutbit.eye"])
    # it starts from the tree its seed draws: with no epochs, that tree itself
    unlearned = tree.learn(Planted(6, 512), 0.01, 3, 0, lambda e, p: None)
    assert all(torch.equal(unlearned[k], drawn(3)[k]) for k in unlearned)


def test_step7_weight_decay_pulls_the_weights_in(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 256)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    monkeypatch.setattr(tree, "RATE", 0.01)

    def learned(decay):
        return tree.learn(Planted(10, 2_048), decay, 1, 5, lambda e, p: None)

    free, pulled = learned(0.0), learned(50.0)
    assert pulled["kutbit.line"].norm() < 0.5 * free["kutbit.line"].norm()
    assert pulled["kutbit.z.read"].norm() < 0.5 * free["kutbit.z.read"].norm()


def test_step7_it_learns_from_the_feed_s_own_batches(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 16)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    feed_tests = loaded(
        "kutbit_tree_data_tests_for_tree",
        Path(__file__).parent / "test_kutbit_tree_data.py",
    )
    _, curve = feed_tests.sessions_of(4)
    rows = np.arange(len(curve["o"]))
    feed = feed_tests.td.TreeRows(
        feed_tests.made_up_rows(curve),
        curve,
        np.zeros(971),
        np.ones(971),
        np.linspace(1.0, 3.0, len(rows)),
        feed_tests.td.market_unit(curve, rows),
        torch.device("cpu"),
    )
    epochs = []
    params = tree.learn(feed, 0.01, 1, 2, lambda epoch, p: epochs.append(epoch))
    x, targets, _ = feed.batch(torch.arange(feed.count), [1, 5, 30])
    out = tree.forecast(params, x, [1, 5, 30])
    assert epochs == [1, 2]
    assert all(torch.isfinite(v).all() for v in out.values())
    total, _ = tree.loss(
        out | {c: torch.logit(out[c]) for c in ("up", "rise", "fall", *tree.BY_SIZE)},
        targets,
    )
    assert math.isfinite(total.item())


def test_step7_learning_yields_the_start_then_learn_s_weights_epoch_by_epoch(
    monkeypatch,
):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 128)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    states = []
    tree.learn(
        Planted(6, 512),
        0.01,
        4,
        3,
        lambda e, p: states.append({k: v.clone() for k, v in p.items()}),
    )
    steps = tree.learning(Planted(6, 512), 0.01, 4)
    start, nothing = next(steps)
    assert nothing is None  # nothing is averaged before the first step
    assert all(torch.equal(start[k], drawn(4)[k]) for k in start)
    for state in states:
        params, average = next(steps)
        assert all(torch.equal(params[k], state[k]) for k in state)
        assert set(average) == set(params)
        assert not torch.equal(average["kutbit.eye"], params["kutbit.eye"])


def test_step7_the_average_is_every_step_s_weights_weighed(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 100)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    monkeypatch.setattr(tree, "AVERAGE", 0.9)
    after, real = [], tree.step

    def step(params, memory, decay):  # the weights after each step of Adam
        real(params, memory, decay)
        after.append({k: v.detach().clone() for k, v in params.items()})

    monkeypatch.setattr(tree, "step", step)
    steps = tree.learning(Planted(7, 350), 0.01, 2)
    next(steps)
    for epoch in (1, 2):
        params, average = next(steps)
        t = len(after)
        assert t == 4 * epoch  # batches of 100, 100, 100 and 50 rows
        weights = 0.9 ** np.arange(t - 1, -1, -1)  # the last step's weight is 0.9^0
        weights /= weights.sum()
        for name in params:
            wanted = sum(
                w * a[name].double() for w, a in zip(weights, after, strict=True)
            )
            np.testing.assert_allclose(
                average[name].double().numpy(), wanted.numpy(), rtol=1e-4, atol=1e-6
            )


def test_step7_learning_learns_an_epoch_only_when_asked(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 100)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    feed = Planted(8, 250)
    steps = tree.learning(feed, 0.01, 1)
    assert feed.asked == []
    next(steps)  # the start: no batch yet
    assert feed.asked == []
    next(steps)
    assert len(feed.asked) == 3
    next(steps)
    assert len(feed.asked) == 6


# --- step 8: the forecast, once learned -----------------------------------------------------


def test_step8_the_forecast_keeps_no_gradient_and_gives_chances(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(14), 14)
    x = torch.randn(9, 971, dtype=torch.float64)
    found = tree.forecast(params, x, [1, 60])
    raw = tree.forward(params, x, [1, 60])
    assert set(found) == FORECASTS
    for name in FORECASTS:
        assert found[name].shape == (9, 2) and not found[name].requires_grad
        if name in ("up", "market_up", "rise", "fall", "sized", "soft"):
            assert torch.equal(found[name], torch.sigmoid(raw[name].detach()))
            assert ((found[name] > 0) & (found[name] < 1)).all()
        else:
            assert torch.equal(found[name], raw[name].detach())
    # given the round trips, the judge's chances of up and down, beside flat's, add up to one
    cost = torch.linspace(1.0, 5.0, 9, dtype=torch.float64)
    found = tree.forecast(params, x, [1, 60], cost)
    raw = tree.forward(params, x, [1, 60], cost)
    up, down = raw["beyond_up"].detach(), raw["beyond_down"].detach()
    spread = 1 + torch.exp(up) + torch.exp(down)
    assert torch.allclose(found["beyond_up"], torch.exp(up) / spread, rtol=1e-12)
    assert torch.allclose(found["beyond_down"], torch.exp(down) / spread, rtol=1e-12)
    flat = 1 - found["beyond_up"] - found["beyond_down"]
    assert ((flat > 0) & (found["beyond_up"] > 0) & (found["beyond_down"] > 0)).all()
