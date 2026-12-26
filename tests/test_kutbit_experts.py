"""The direction's view experts and their router (research/kutbit/experts.py), step by step.

They need PyTorch, so they run in data/llmenv; in the project's environment and in CI they are
skipped. Each step of research/kutbit/EXPERTS_GUIDE.md has its tests:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_experts.py -k step4
"""

import importlib.util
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


experts = loaded("kutbit_experts", HERE / "experts.py")
tree = experts.tree
import net_data

CHANNELS, SCALARS = net_data.CHANNELS, net_data.SCALARS
SMALL = {  # widths small enough to work the experts by hand
    "EYE": 5,
    "STATE": 4,
    "IDENTITY": 3,
    "SPECIAL": 3,
    "LINE": 2,
    "ROUTER": 4,
}


def small(monkeypatch) -> None:
    for name, value in SMALL.items():
        monkeypatch.setattr(experts, name, value)


def drawn(seed: int) -> dict:
    return experts.init(torch.Generator().manual_seed(seed), "cpu")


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
    """The targets the experts learn, in double precision, about 70% of the pairs awake."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(rows, horizons, generator=g, dtype=torch.float64)
    awake = torch.rand(rows, horizons, generator=g) < 0.7
    return {"z": z, "up": (z > 0).double(), "awake": awake}


def scalar(name: str) -> int:
    """Where a scalar stands among the 971 inputs."""
    return experts.WINDOW_INPUTS + SCALARS.index(name)


# --- step 1: the constants ------------------------------------------------------------------


def test_step1_the_constants_are_the_experts():
    assert experts.EXPERTS == ("last5", "last30", "shape", "qqq", "line")
    assert experts.BENT == experts.EXPERTS[:4]
    assert experts.MIXTURES == ("mean", "routed")
    assert experts.FLOOR == 0.1
    widths = (experts.EYE, experts.STATE, experts.IDENTITY)
    assert widths == (64, 32, 32)
    assert (experts.SPECIAL, experts.LINE, experts.ROUTER) == (16, 32, 16)
    assert experts.WINDOW_INPUTS + len(SCALARS) == tree.INPUTS == 971
    assert (experts.SHAPE_MINUTES, experts.QQQ_MINUTES) == (10, 5)
    assert [CHANNELS[c] for c in experts.MOVES] == ["move", "market", "apart"]
    # the four scalars with a side; a move up and a move down are the same situation
    assert {SCALARS[s] for s in experts.SIDED} == {
        "gap",
        "since_open",
        "place",
        "habit",
    }


def test_step1_pytorch_is_a_tool_for_tensors_and_derivatives_only():
    source = (HERE / "experts.py").read_text()
    ready_made = (
        r"torch\.(nn|optim)\.|import torch\.(nn|optim)|from torch import (nn|optim)"
    )
    assert not re.search(ready_made, source)


# --- step 2: what each expert sees ----------------------------------------------------------


@pytest.mark.parametrize("minutes", [5, 10])
def test_step2_a_block_by_hand(minutes):
    window = torch.randn(
        3, 120, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    found = experts.blocks(window, minutes)
    assert found.shape == (3, 120 // minutes, 8)
    w = window.numpy()
    for block in range(120 // minutes):
        inside = range(block * minutes, (block + 1) * minutes)  # oldest first
        for c, name in enumerate(CHANNELS):
            total = sum(w[:, m, c] for m in inside)
            moves = name in ("move", "market", "apart")
            wanted = total / (math.sqrt(minutes) if moves else minutes)
            np.testing.assert_allclose(
                found[:, block, c].numpy(), wanted, rtol=1e-12, atol=1e-14
            )


def test_step2_each_expert_sees_its_own_part_and_the_scalars():
    seen = experts.seen(torch.eye(971))  # row i asks who sees input i
    assert {who: part.shape[1] for who, part in seen.items()} == {
        "last5": 5 * 8 + 11,
        "last30": 30 * 8 + 11,
        "shape": 12 * 8 + 11,
        "qqq": 24 * 3 + 11,
    }
    minute = np.repeat(np.arange(120), 8)  # each window input's, 119 the last
    channel = np.tile(np.arange(8), 120)
    moves = np.isin(channel, [CHANNELS.index(c) for c in ("move", "market", "apart")])
    inside = {
        "last5": minute >= 115,
        "last30": minute >= 90,
        "shape": np.ones(960, dtype=bool),
        "qqq": moves,
    }
    for who, window in inside.items():
        found = (seen[who] != 0).any(dim=1).numpy()
        assert np.array_equal(found, np.concatenate([window, np.ones(11, bool)])), who
        # the scalars come last, as they are
        assert torch.equal(seen[who][960:, -11:], torch.eye(11)), who


def test_step2_the_last_five_minutes_are_the_row_s_own():
    n = 300
    stored = {  # each value tells its row and its channel
        "channels": np.arange(8)[None, :] + 10.0 * np.arange(n)[:, None],
        "scalars": 1e5 + np.arange(11)[None, :] + 100.0 * np.arange(n)[:, None],
        "minute": np.full(n, 200),
    }
    rows = np.array([150, 299])
    seen = experts.seen(torch.from_numpy(net_data.inputs_of(stored, rows)))
    for i, r in enumerate(rows):
        for who, minutes in (("last5", 5), ("last30", 30)):
            wanted = [
                c + 10.0 * m for m in range(r - minutes + 1, r + 1) for c in range(8)
            ]
            assert seen[who][i, :-11].tolist() == wanted, who
            assert seen[who][i, -11:].tolist() == stored["scalars"][r].tolist(), who


def test_step2_the_router_s_situation_has_no_side():
    x = torch.randn(6, 971, generator=torch.Generator().manual_seed(2))
    kept = x.clone()
    found = experts.situation(x)
    for i, name in enumerate(SCALARS):
        mine = x[:, 960 + i]
        sided = name in ("gap", "since_open", "place", "habit")
        assert torch.equal(found[:, i], mine.abs() if sided else mine), name
    assert torch.equal(x, kept)  # the inputs themselves stay as they are


# --- step 3: the parameters -----------------------------------------------------------------


def test_step3_the_parameters_and_their_shapes():
    params = drawn(1)
    wanted = {}
    for who, inputs in (("last5", 51), ("last30", 251), ("shape", 107), ("qqq", 83)):
        wanted |= {
            f"{who}.eye": (inputs, 64),
            f"{who}.eye_bias": (64,),
            f"{who}.look": (64, 32),
            f"{who}.look_bias": (32,),
            f"{who}.gain": (32, 32),
            f"{who}.shift": (32, 32),
            f"{who}.hidden": (32, 16),
            f"{who}.hidden_bias": (16,),
            f"{who}.out": (16, 1),
            f"{who}.out_bias": (1,),
        }
    for who in experts.EXPERTS:
        wanted |= {
            f"{who}.identity1": (3, 32),
            f"{who}.identity1_bias": (32,),
            f"{who}.identity2": (32, 32),
            f"{who}.identity2_bias": (32,),
        }
    wanted |= {
        "line.path": (971, 32),
        "line.read": (32, 32),
        "line.level": (32, 1),
        "line.level_bias": (1,),
        "router.look": (14, 16),
        "router.look_bias": (16,),
        "router.out": (16, 5),
        "router.out_bias": (5,),
    }
    assert {k: tuple(v.shape) for k, v in params.items()} == wanted
    assert sum(v.numel() for v in params.values()) == 88_810
    assert all(p.requires_grad and p.is_leaf for p in params.values())


def test_step3_how_each_parameter_starts():
    many = [drawn(seed) for seed in range(1, 31)]
    at_zero = re.compile(r"_bias$|\.gain$|\.shift$|\.out$|\.read$|\.level$")
    for name, p in many[0].items():
        if at_zero.search(name):
            assert all((params[name] == 0).all() for params in many), name
            continue
        after_relu = not name.endswith((".path", ".identity2"))
        wanted = math.sqrt((2 if after_relu else 1) / p.shape[0])
        every = torch.cat([params[name].detach().reshape(-1) for params in many])
        assert every.std().item() == pytest.approx(wanted, rel=0.06), name
        assert abs(every.mean().item()) < 4 * wanted / math.sqrt(len(every)), name


def test_step3_a_seed_draws_the_same_experts_and_another_seed_others():
    first, again, other = drawn(3), drawn(3), drawn(4)
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert not torch.equal(first["last5.eye"], other["last5.eye"])


# --- step 4: the forecast -------------------------------------------------------------------


def test_step4_new_experts_forecast_nothing_and_share_alike():
    out = experts.forward(drawn(1), torch.randn(7, 971), [1, 30, 389])
    assert set(out) == {*experts.EXPERTS, "mean", "routed", "share"}
    for name in (*experts.EXPERTS, *experts.MIXTURES):
        assert out[name].shape == (7, 3) and (out[name] == 0).all(), name
    assert out["share"].shape == (7, 3, 5)
    assert torch.allclose(out["share"], torch.tensor(0.2))


def by_hand(params: dict, x: np.ndarray, horizons) -> dict:
    """The forecasts worked pair by pair, in numpy, from what the guide says."""
    p = {k: v.detach().numpy() for k, v in params.items()}

    def relu(v):
        return np.maximum(v, 0.0)

    out = {name: np.zeros((len(x), len(horizons))) for name in experts.EXPERTS}
    share = np.zeros((len(x), len(horizons), 5))
    for r, row in enumerate(x):
        window = [
            [row[m * 8 + c] for c in range(8)] for m in range(120)
        ]  # minute, channel
        scalars = list(row[960:])

        def block(first, minutes, c, window=window):
            total = sum(window[m][c] for m in range(first, first + minutes))
            return total / (math.sqrt(minutes) if c in (0, 5, 6) else minutes)

        sees = {
            "last5": [window[m][c] for m in range(115, 120) for c in range(8)],
            "last30": [window[m][c] for m in range(90, 120) for c in range(8)],
            "shape": [block(m, 10, c) for m in range(0, 120, 10) for c in range(8)],
            "qqq": [block(m, 5, c) for m in range(0, 120, 5) for c in (0, 5, 6)],
        }
        around = [
            abs(v) if name in ("gap", "since_open", "place", "habit") else v
            for name, v in zip(SCALARS, scalars, strict=True)
        ]
        for j, h in enumerate(horizons):
            stands = [math.log(h) / math.log(389), math.sqrt(h / 389), h / 389]
            place = np.array([2 * v - 1 for v in stands])

            def identity(who, place=place):
                first = relu(place @ p[f"{who}.identity1"] + p[f"{who}.identity1_bias"])
                return first @ p[f"{who}.identity2"] + p[f"{who}.identity2_bias"]

            for who, part in sees.items():
                u = identity(who)
                eye = relu(
                    np.array([*part, *scalars]) @ p[f"{who}.eye"] + p[f"{who}.eye_bias"]
                )
                look = eye @ p[f"{who}.look"] + p[f"{who}.look_bias"]
                state = relu(look * (1 + u @ p[f"{who}.gain"]) + u @ p[f"{who}.shift"])
                hidden = relu(state @ p[f"{who}.hidden"] + p[f"{who}.hidden_bias"])
                out[who][r, j] = (hidden @ p[f"{who}.out"] + p[f"{who}.out_bias"])[0]
            u = identity("line")
            out["line"][r, j] = (
                (row @ p["line.path"]) @ (u @ p["line.read"])
                + (u @ p["line.level"])[0]
                + p["line.level_bias"][0]
            )
            hidden = relu(
                np.array([*around, *place]) @ p["router.look"] + p["router.look_bias"]
            )
            scores = np.exp(hidden @ p["router.out"] + p["router.out_bias"])
            share[r, j] = 0.1 + 0.5 * scores / scores.sum()
    each = np.stack([out[name] for name in experts.EXPERTS], axis=2)
    return out | {
        "mean": each.sum(axis=2) / 5,
        "routed": (each * share).sum(axis=2),
        "share": share,
    }


def test_step4_the_forecast_by_hand(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(5), 5)
    x = torch.randn(
        6, 971, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )
    horizons = [1, 7, 60, 389]
    found = experts.forward(params, x, horizons)
    wanted = by_hand(params, x.numpy(), horizons)
    assert set(found) == set(wanted)
    for name, values in wanted.items():
        np.testing.assert_allclose(
            found[name].detach().numpy(), values, rtol=1e-9, atol=1e-12, err_msg=name
        )
        assert np.std(values) > 1e-3, name  # a real test: the values differ


def changed_by(params: dict, x: torch.Tensor, column) -> set:
    """Which outputs change when the inputs of `column` do."""
    before = experts.forward(params, x, [1, 60])
    other = x.clone()
    other[:, column] += 1.0
    after = experts.forward(params, other, [1, 60])
    return {name for name in before if not torch.equal(before[name], after[name])}


def test_step4_each_expert_hears_only_what_it_sees(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(7), 7)
    x = torch.randn(
        20, 971, generator=torch.Generator().manual_seed(8), dtype=torch.float64
    )
    mixed = {"mean", "routed"}

    def at(minute, channel):
        return minute * 8 + CHANNELS.index(channel)

    everyone = {"last5", "last30", "shape", "qqq", "line"} | mixed
    assert changed_by(params, x, at(119, "move")) == everyone
    assert changed_by(params, x, at(119, "volume")) == everyone - {"qqq"}
    assert changed_by(params, x, at(114, "market")) == everyone - {"last5"}
    assert changed_by(params, x, at(114, "vwap")) == everyone - {"last5", "qqq"}
    assert (
        changed_by(params, x, at(89, "apart"))
        == {
            "shape",
            "qqq",
            "line",
        }
        | mixed
    )
    assert changed_by(params, x, at(0, "news")) == {"shape", "line"} | mixed
    # the situation reaches everyone, the router too
    assert changed_by(params, x, scalar("vix")) == everyone | {"share"}


def test_step4_the_router_sees_the_situation_and_never_which_way(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(9), 9)
    x = torch.randn(
        15, 971, generator=torch.Generator().manual_seed(10), dtype=torch.float64
    )
    share = experts.forward(params, x, [1, 20, 200])["share"]
    window = x.clone()
    window[:, :960] = torch.randn(15, 960, dtype=torch.float64)
    assert torch.equal(experts.forward(params, window, [1, 20, 200])["share"], share)
    mirrored = x.clone()
    for name in ("gap", "since_open", "place", "habit"):
        mirrored[:, scalar(name)] *= -1
    out = experts.forward(params, mirrored, [1, 20, 200])
    assert torch.equal(out["share"], share)
    assert (share[:, 0] - share[:, 2]).abs().max() > 1e-3  # and it hears the horizon
    assert share.std(dim=0).max() > 1e-3  # and the row


def test_step4_every_expert_keeps_its_floor(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(11), 11)
    with torch.no_grad():
        params["router.out"] *= 1e4  # a router sure of itself
        params["router.out_bias"] *= 1e4
    x = torch.randn(50, 971, dtype=torch.float64)
    share = experts.forward(params, x, [1, 60, 389])["share"]
    assert torch.allclose(share.sum(dim=2), torch.tensor(1.0, dtype=torch.float64))
    assert share.min().item() == pytest.approx(0.1) and share.max().item() <= 0.6 + 1e-9
    assert share.max().item() == pytest.approx(0.6)


def test_step4_a_horizon_is_at_least_one_minute():
    with pytest.raises(ValueError, match="at least one minute"):
        experts.forward(drawn(1), torch.randn(2, 971), [0, 5])


# --- step 5: the loss -----------------------------------------------------------------------


def test_step5_the_loss_by_hand():
    g = torch.Generator().manual_seed(12)
    logit = torch.randn(9, 4, generator=g, dtype=torch.float64)
    targets = made_up_targets(9, 4, 13)
    total, pairs = 0.0, 0
    for r in range(9):
        for j in range(4):
            if not targets["awake"][r, j]:
                continue
            pairs += 1
            z, chance = targets["z"][r, j].item(), 1 / (1 + math.exp(-logit[r, j]))
            total += abs(z) * -math.log(chance if z > 0 else 1 - chance)
    assert 0 < pairs < 36
    assert experts.sized(logit, targets).item() == pytest.approx(
        total / pairs, rel=1e-12
    )
    out = {name: logit * (i + 1) for i, name in enumerate(experts.EXPERTS)}
    out |= {"routed": -logit, "mean": torch.full_like(logit, math.nan)}
    whole, parts = experts.loss(out, targets)
    assert list(parts) == [*experts.EXPERTS, "routed"]  # the mean teaches nobody
    for name, part in parts.items():
        assert torch.equal(part, experts.sized(out[name], targets)), name
    assert whole.item() == pytest.approx(sum(p.item() for p in parts.values()))


def test_step5_it_is_the_tree_s_own_sized_loss():
    g = torch.Generator().manual_seed(14)
    targets = made_up_targets(30, 6, 15)
    whole = {
        name: torch.randn(30, 6, generator=g, dtype=torch.float64)
        for name in ("size", "worst", "best", "market_up", "market_move")
    } | {"market_size": torch.rand(30, 6), "market_worst": -torch.rand(30, 6)}
    out = {
        name: torch.randn(30, 6, generator=g, dtype=torch.float64)
        for name in ("up", "z", "low", "high", "sized", *whole)
    }
    _, parts = tree.loss(out, targets | whole)
    mine = experts.sized(out["sized"], targets)
    assert mine.item() == pytest.approx(parts["sized"].item(), rel=1e-14)


def test_step5_the_chance_it_teaches_is_the_share_of_the_moves_that_were_up():
    z = torch.tensor([[3.0], [1.0], [-0.5], [-0.5]], dtype=torch.float64)
    targets = {"z": z, "up": (z > 0).double(), "awake": torch.ones(4, 1, dtype=bool)}
    logits = torch.linspace(-4, 4, 8_001, dtype=torch.float64)
    lost = [experts.sized(v.expand(4, 1), targets).item() for v in logits]
    best = torch.sigmoid(logits[int(np.argmin(lost))]).item()
    # up came with 4 of the 5 that moved, though in 2 rows of 4
    assert best == pytest.approx(4 / 5, abs=1e-3)


def test_step5_each_loss_teaches_its_own_part_alone(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(16), 16)
    x = torch.randn(40, 971, dtype=torch.float64)
    targets = made_up_targets(40, 3, 17)
    _, parts = experts.loss(experts.forward(params, x, [1, 20, 200]), targets)
    for part, value in parts.items():
        grads = torch.autograd.grad(
            value, list(params.values()), retain_graph=True, allow_unused=True
        )
        taught = {
            name.split(".")[0]
            for name, g in zip(params, grads, strict=True)
            if g is not None and (g != 0).any()
        }
        assert taught == {"router" if part == "routed" else part}, part


def test_step5_asleep_pairs_learn_nothing(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(18), 18)
    x = torch.randn(30, 971, dtype=torch.float64)
    targets = made_up_targets(30, 4, 19)
    wild = dict(targets)
    for name in ("z", "up"):  # what an asleep pair holds reaches nothing
        wild[name] = torch.where(targets["awake"], targets[name], math.nan)
    found = []
    for t in (targets, wild):
        whole, _ = experts.loss(experts.forward(params, x, [1, 9, 60, 300]), t)
        grads = torch.autograd.grad(whole, list(params.values()))
        found.append((whole, grads))
    assert torch.equal(found[0][0], found[1][0])
    assert all(torch.equal(a, b) for a, b in zip(found[0][1], found[1][1], strict=True))
    nobody = targets | {"awake": torch.zeros(30, 4, dtype=torch.bool)}
    whole, _ = experts.loss(experts.forward(params, x, [1, 9, 60, 300]), nobody)
    assert whole.item() == 0


def test_step5_the_derivatives_match_small_differences(monkeypatch):
    small(monkeypatch)
    params = shaken(drawn(20), 20)
    x = torch.randn(
        25, 971, generator=torch.Generator().manual_seed(21), dtype=torch.float64
    )
    targets = made_up_targets(25, 3, 22)
    rng = np.random.default_rng(23)

    def part_of(name):  # the loss that teaches this parameter
        who = name.split(".")[0]
        out = experts.forward(params, x, [2, 40, 300])
        return experts.loss(out, targets)[1]["routed" if who == "router" else who]

    for name, p in params.items():
        (grad,) = torch.autograd.grad(part_of(name), [p])
        for _ in range(2):
            at = tuple(int(rng.integers(n)) for n in p.shape)
            with torch.no_grad():
                kept = p[at].item()
                p[at] = kept + 1e-5
                above = part_of(name).item()
                p[at] = kept - 1e-5
                below = part_of(name).item()
                p[at] = kept
            assert grad[at].item() == pytest.approx(
                (above - below) / 2e-5, rel=1e-4, abs=1e-8
            ), (name, at)


# --- step 6: learning -----------------------------------------------------------------------

LEARNING = {  # small experts that learn the planted rows in seconds
    "EYE": 24,
    "STATE": 12,
    "IDENTITY": 8,
    "SPECIAL": 8,
    "LINE": 8,
    "ROUTER": 8,
}
NOISE = 0.6
MOVE = CHANNELS.index("move")


def slope(h: torch.Tensor) -> torch.Tensor:
    """The planted edge of each horizon: +0.8 at one minute, 0 at about 20, −0.8 at 389."""
    return 0.8 * torch.cos(math.pi * torch.log(h.double()) / math.log(tree.MOST))


class Planted:
    """A feed like tree_data.TreeRows with an edge that only some experts see, and which of
    them depends on the situation: where the VIX is above its usual, z follows the last five
    minutes' move; where it is below, the move of the window's first ten minutes, which `last5`
    and `last30` cannot see. The edge changes with the horizon as slope(h) says, and noise is
    added. It keeps what it was asked."""

    def __init__(self, seed: int, count: int):
        g = torch.Generator().manual_seed(seed)
        self.count, self.device = count, torch.device("cpu")
        self.x = torch.randn(count, 971, generator=g)
        self.left = torch.randint(0, tree.MOST, (count,), generator=g)
        self.noise = torch.randn(count, tree.MOST, generator=g)
        moves = self.x[:, :960].reshape(count, 120, 8)[:, :, MOVE]
        self.wild = self.x[:, scalar("vix")] > 0
        self.late = moves[:, -5:].sum(dim=1) / math.sqrt(5)
        self.early = moves[:, :10].sum(dim=1) / math.sqrt(10)
        self.edge = torch.where(self.wild, self.late, self.early)
        self.asked = []

    def batch(self, index, horizons):
        self.asked.append((index.clone(), list(horizons)))
        h = torch.as_tensor(list(horizons))
        z = slope(h)[None, :].float() * self.edge[index][:, None]
        z = (z + NOISE * self.noise[index][:, h - 1]).clamp(-5, 5)
        targets = {
            "awake": (h[None, :] - 1) <= self.left[index][:, None],
            "up": (z > 0).float(),
            "z": z,
        }
        return self.x[index], targets, torch.ones(len(index))


@pytest.fixture(scope="module")
def planted():
    """Small experts learned on planted rows, their forecasts of fresh planted rows at the
    judged horizons, and those rows."""
    patch = pytest.MonkeyPatch()
    for name, value in LEARNING.items():
        patch.setattr(experts, name, value)
    for name, value in {"BATCH": 256, "HORIZONS_A_BATCH": 16, "RATE": 0.005}.items():
        patch.setattr(tree, name, value)
    try:
        steps = experts.learning(Planted(1, 24_576), 0.0, 1)
        next(steps)
        for _ in range(6):
            _, average = next(steps)
    finally:
        patch.undo()
    fresh = Planted(2, 6_000)
    return experts.forecast([average], fresh.x, JUDGED), fresh


JUDGED = (1, 5, 100, 300)  # the edge's slope is +0.80, +0.53, −0.60 and −0.79


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.corrcoef(a.double().numpy(), b.double().numpy())[0, 1])


def test_step6_each_expert_learns_what_it_can_see(planted):
    out, fresh = planted
    wild = fresh.wild
    for col, h in enumerate(JUDGED):
        truth = slope(torch.tensor(h)).float() * fresh.edge
        for who in ("last5", "last30", "qqq"):  # 0.90 to 0.96 over three seeds
            assert correlation(out[who][wild, col], truth[wild]) > 0.85, (who, h)
        for who in ("shape", "qqq"):  # 0.90 to 0.95
            assert correlation(out[who][~wild, col], truth[~wild]) > 0.85, (who, h)
        for who in ("last5", "last30"):  # they cannot see it, and say little
            assert abs(correlation(out[who][~wild, col], truth[~wild])) < 0.1, (who, h)
            loud = out[who][~wild, col].abs().mean() / out[who][wild, col].abs().mean()
            assert loud < 0.45, (who, h)  # 0.06 to 0.35


def test_step6_the_router_learns_whom_to_hear_in_each_situation(planted):
    out, fresh = planted
    wild, share = fresh.wild, out["share"]
    last5, last30 = (experts.EXPERTS.index(who) for who in ("last5", "last30"))
    for col, h in enumerate(JUDGED):
        truth = slope(torch.tensor(h)).float() * fresh.edge
        # the last minutes' expert is heard where the last minutes matter: 0.28 to 0.52
        # over three seeds, against 0.11 to 0.14
        heard, unheard = share[wild, col, last5].mean(), share[~wild, col, last5].mean()
        assert heard > unheard + 0.1, h
        # the two that see nothing in the other situation fall nearly to their floors, 0.2
        assert share[~wild, col][:, [last5, last30]].sum(dim=1).mean() < 0.27, h
        routed = correlation(out["routed"][:, col], truth)
        assert routed > correlation(out["mean"][:, col], truth), h
    # and it loses less than the plain mean on rows it never saw, by 0.017 to 0.027
    _, targets, _ = fresh.batch(torch.arange(fresh.count), JUDGED)
    routed = experts.sized(out["routed"], targets).item()
    mean = experts.sized(out["mean"], targets).item()
    nothing = experts.sized(torch.zeros_like(out["mean"]), targets).item()
    assert routed < mean - 0.01 and mean < nothing - 0.1


def the_tree_s_loop(monkeypatch) -> None:
    """tree.learning's own loop, given the experts' network in place of the tree's."""
    monkeypatch.setattr(tree, "init", experts.init)
    monkeypatch.setattr(
        tree, "forward", lambda params, x, hs, cost: experts.forward(params, x, hs)
    )
    monkeypatch.setattr(tree, "loss", experts.loss)


def test_step6_it_learns_exactly_as_the_tree_s_loop_does(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 100)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    monkeypatch.setattr(tree, "AVERAGE", 0.9)
    the_tree_s_loop(monkeypatch)
    mine_feed, their_feed = Planted(3, 350), Planted(3, 350)
    mine = experts.learning(mine_feed, 0.5, 4)
    theirs = tree.learning(their_feed, 0.5, 4)
    start, nothing = next(mine)
    wanted, _ = next(theirs)
    assert nothing is None  # nothing is averaged before the first step
    assert list(start) == list(wanted) == list(drawn(4))
    assert all(torch.equal(start[k], drawn(4)[k]) for k in start)
    for epoch in (1, 2):
        found, wanted = next(mine), next(theirs)
        assert [i.tolist() for i, _ in mine_feed.asked] == [
            i.tolist() for i, _ in their_feed.asked
        ]
        assert [h for _, h in mine_feed.asked] == [h for _, h in their_feed.asked]
        assert len(mine_feed.asked) == 4 * epoch  # 100, 100, 100 and 50 rows
        for a, b in zip(found, wanted, strict=True):  # as they stand; their average
            assert set(a) == set(b) == set(experts.init(torch.Generator(), "cpu"))
            assert all(torch.equal(a[k], b[k]) for k in a)
        assert not torch.equal(found[0]["last5.eye"], found[1]["last5.eye"])
        assert not any(p.requires_grad for state in found for p in state.values())
    # what it yielded first are the weights it goes on learning
    assert all(torch.equal(start[k], found[0][k]) for k in start)


def test_step6_the_weights_packed_in_two_rows_and_named_again(monkeypatch):
    small(monkeypatch)
    params = drawn(5)
    shapes = {name: p.shape for name, p in params.items()}
    rows = experts.packed(params)
    assert set(rows) == {"all", "all_bias"}
    assert tree.decayed("all") and not tree.decayed("all_bias")
    biases = sum(p.numel() for k, p in params.items() if k.endswith("_bias"))
    assert len(rows["all_bias"]) == biases
    assert len(rows["all"]) == sum(p.numel() for p in params.values()) - biases
    found = experts.named(rows, shapes)
    assert list(found) == list(params)
    assert all(torch.equal(found[k], params[k]) for k in params)
    # a gradient by name lands on the parameter's own place in its row
    sum((i + 1) * p.sum() for i, p in enumerate(found.values())).backward()
    back = experts.named({row: long.grad for row, long in rows.items()}, shapes)
    for i, (name, g) in enumerate(back.items()):
        assert g.shape == params[name].shape and (g == i + 1).all(), name
    with torch.no_grad():
        rows["all"].zero_()  # views: what moves the rows moves the parameters
    assert (found["last5.eye"].detach() == 0).all()
    assert (found["router.look"].detach() == 0).all()


def test_step6_learning_learns_an_epoch_only_when_asked(monkeypatch):
    small(monkeypatch)
    monkeypatch.setattr(tree, "BATCH", 100)
    monkeypatch.setattr(tree, "HORIZONS_A_BATCH", 8)
    feed = Planted(8, 250)
    steps = experts.learning(feed, 0.01, 1)
    assert feed.asked == []
    next(steps)  # the start: no batch yet
    assert feed.asked == []
    next(steps)
    assert len(feed.asked) == 3
    next(steps)
    assert len(feed.asked) == 6


# --- step 7: the forecast, once learned -----------------------------------------------------


def test_step7_an_ensemble_forecasts_its_members_mean(monkeypatch):
    small(monkeypatch)
    members = [shaken(drawn(s), s) for s in (30, 31, 32)]
    x = torch.randn(8, 971, dtype=torch.float64)
    each = [experts.forward(m, x, [1, 60]) for m in members]
    found = experts.forecast(members, x, [1, 60])
    assert set(found) == set(each[0])
    for name, values in found.items():
        assert not values.requires_grad
        wanted = sum(out[name] for out in each) / 3
        assert torch.allclose(values, wanted, rtol=1e-12, atol=1e-15), name
    alone = experts.forecast(members[:1], x, [1, 60])  # one's are its own, bit for bit
    assert all(torch.equal(alone[k], each[0][k]) for k in alone)


def test_step7_a_lean_is_the_chance_of_up_less_the_chance_of_down():
    chance = torch.tensor([0.02, 0.5, 0.54, 0.98], dtype=torch.float64)
    found = experts.lean(torch.logit(chance))
    assert torch.allclose(found, chance - (1 - chance), atol=1e-15)
