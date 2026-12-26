"""The direction's view experts and their router: step 2 of the direction study, 26 December 2026.

In the tree every specialist reads one shared eye, and what teaches that eye is mostly risk: on
the fifth screen's trees the direction's share of the steady pull on it was about 3%. Here the
direction gets eyes of its own. Five small experts each see a part of the same 971 inputs, and
each forecasts what the tree's `sized` head forecasts, the direction taught by the move's size.
EXPERTS_GUIDE.md explains them step by step.

- `last5` sees the last 5 minutes and `last30` the last 30, every channel; `shape` sees the
  window's 120 minutes in blocks of 10; `qqq` sees the move, QQQ's move and the move apart from
  QQQ's, in blocks of 5. These four also see the 11 scalars. Each is a small KUTBIT of the
  tree's build: an eye, a second layer that each horizon reads in its own way (FiLM, from an
  identity of its own) and one specialist.
- `line` is a straight line on all 971 inputs, read by each horizon with its own weights, as the
  ridge sees.
- The router gives each expert a share at each row and horizon. It sees the situation only: the
  scalars and the horizon, never a minute of the window, and of the scalars that have a side
  (the gap, the move since the open, the place in the day's range, the habit) only how far they
  are from usual, not which way. Every expert keeps at least FLOOR of the forecast.
- Each expert learns on its own, by the cross-entropy weighed by the move's size, |z|. The
  router learns by the same loss of the shared-out forecast, with the experts held still, so
  that the experts are the same ones whether the router is kept or their plain mean is.
- Every output starts at zero and every share equal, so new experts forecast nothing and their
  mixture is their plain mean.

It stands beside the tree and changes nothing in it: `tree.py`'s parts, Adam, the average of the
weights and the drawing of horizons, are used as they are. PyTorch is a tool for tensors and
derivatives only (decision 0024, section 7): no `torch.nn`, no `torch.optim`.
"""

import math

import torch
import tree

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS, WINDOW

# --- step 1: the constants ------------------------------------------------------------------

BENT = ("last5", "last30", "shape", "qqq")  # the experts with an eye of their own
EXPERTS = (*BENT, "line")  # and the straight one; the order of the router's shares
MIXTURES = ("mean", "routed")  # the experts' plain mean, and through the router
# the least share of each expert: the five leave the router half to give out
FLOOR = 0.1

# the widths
EYE = 64  # a bent expert's first layer, which reads what it sees
STATE = 32  # its second layer, which each horizon reads in its own way
IDENTITY = 32  # a horizon's identity, one network of it for each expert
SPECIAL = 16  # its specialist's hidden layer
LINE = 32  # the straight line's path
ROUTER = 16  # the router's hidden layer

WINDOW_INPUTS = WINDOW * len(CHANNELS)  # 960: the window comes first, then the scalars
SHAPE_MINUTES, QQQ_MINUTES = 10, 5  # the blocks of `shape` and of `qqq`
# the channels that add up from minute to minute, and all that `qqq` sees of the window
MOVES = tuple(CHANNELS.index(c) for c in ("move", "market", "apart"))
# the scalars that have a side: the router sees only how far from usual they are
SIDED = tuple(SCALARS.index(s) for s in ("gap", "since_open", "place", "habit"))


# --- step 2: what each expert sees ----------------------------------------------------------


def blocks(window: torch.Tensor, minutes: int) -> torch.Tensor:
    """The window [rows, 120, channels] in blocks of `minutes`, oldest first: [rows, blocks,
    channels]. A move's block is its total over the root of its minutes, so that ten minutes'
    move is in usual moves as one minute's is; the other channels' is their mean. (The mean of
    a move over ten minutes would spread a third as widely as the volume's and the VWAP's, and
    an expert would hardly hear it.)"""
    cut = window.reshape(len(window), WINDOW // minutes, minutes, len(CHANNELS))
    weight = [math.sqrt(minutes) if c in MOVES else 1.0 for c in range(len(CHANNELS))]
    return cut.mean(dim=2) * torch.tensor(weight, dtype=cut.dtype, device=cut.device)


def seen(x: torch.Tensor) -> dict:
    """What each bent expert sees of the standardised inputs `x` [rows, 971]: its part of the
    window, then the scalars, [rows, its inputs]."""
    window = x[:, :WINDOW_INPUTS].reshape(len(x), WINDOW, len(CHANNELS))
    scalars = x[:, WINDOW_INPUTS:]
    parts = {
        "last5": window[:, -5:],
        "last30": window[:, -30:],
        "shape": blocks(window, SHAPE_MINUTES),
        "qqq": blocks(window, QQQ_MINUTES)[:, :, list(MOVES)],
    }
    return {
        who: torch.cat([part.flatten(1), scalars], dim=1) for who, part in parts.items()
    }


def situation(x: torch.Tensor) -> torch.Tensor:
    """What the router sees of `x`: the scalars, those that have a side by their distance from
    usual, [rows, 11]."""
    scalars = x[:, WINDOW_INPUTS:].clone()
    scalars[:, list(SIDED)] = scalars[:, list(SIDED)].abs()
    return scalars


# --- step 3: the parameters -----------------------------------------------------------------


def init(generator, device) -> dict:
    """The experts' and the router's parameters, by name, drawn as the tree's are: a layer a
    ReLU follows at He's scale, √(2 / its inputs); one with no ReLU after it at √(1 / its
    inputs). The biases start at zero, as do every identity's gain, shift and reads, every
    expert's output and the router's."""

    def drawn(n_in: int, n_out: int, spread: float) -> torch.Tensor:
        found = torch.randn(n_in, n_out, generator=generator, device=device)
        return found * math.sqrt(spread / n_in)

    def zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape, device=device)

    params = {}
    for who in EXPERTS:  # each has an identity of its own, so none leans on another
        params |= {
            f"{who}.identity1": drawn(3, IDENTITY, 2),
            f"{who}.identity1_bias": zeros(IDENTITY),
            f"{who}.identity2": drawn(IDENTITY, IDENTITY, 1),
            f"{who}.identity2_bias": zeros(IDENTITY),
        }
    for who, part in seen(torch.zeros(1, tree.INPUTS)).items():
        params |= {
            f"{who}.eye": drawn(part.shape[1], EYE, 2),
            f"{who}.eye_bias": zeros(EYE),
            f"{who}.look": drawn(EYE, STATE, 2),
            f"{who}.look_bias": zeros(STATE),
            f"{who}.gain": zeros(IDENTITY, STATE),
            f"{who}.shift": zeros(IDENTITY, STATE),
            f"{who}.hidden": drawn(STATE, SPECIAL, 2),
            f"{who}.hidden_bias": zeros(SPECIAL),
            f"{who}.out": zeros(SPECIAL, 1),
            f"{who}.out_bias": zeros(1),
        }
    params |= {
        "line.path": drawn(tree.INPUTS, LINE, 1),
        "line.read": zeros(IDENTITY, LINE),
        "line.level": zeros(IDENTITY, 1),
        "line.level_bias": zeros(1),
        "router.look": drawn(len(SCALARS) + 3, ROUTER, 2),
        "router.look_bias": zeros(ROUTER),
        "router.out": zeros(ROUTER, len(EXPERTS)),
        "router.out_bias": zeros(len(EXPERTS)),
    }
    return {name: p.requires_grad_() for name, p in params.items()}


# --- step 4: the forecast -------------------------------------------------------------------


def bent(params: dict, who: str, part: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """A bent expert's logit at each row of `part`, what it sees [rows, inputs], and each
    identity of `u` [horizons, IDENTITY]: [rows, horizons]. Its eye reads the row once; each
    horizon puts its own gain and shift on the second layer, before its ReLU; its specialist's
    hidden layer makes the logit of that."""
    eye = torch.relu(part @ params[f"{who}.eye"] + params[f"{who}.eye_bias"])
    look = eye @ params[f"{who}.look"] + params[f"{who}.look_bias"]  # [rows, state]
    gain = 1 + u @ params[f"{who}.gain"]  # [horizons, state]
    shift = u @ params[f"{who}.shift"]
    state = torch.relu(look[:, None, :] * gain[None, :, :] + shift[None, :, :])
    hidden = torch.relu(state @ params[f"{who}.hidden"] + params[f"{who}.hidden_bias"])
    return (hidden @ params[f"{who}.out"] + params[f"{who}.out_bias"])[:, :, 0]


def straight(params: dict, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """The straight line's logit, [rows, horizons]: the path of all the inputs, read by each
    horizon with its own weights, and each horizon's level."""
    level = u @ params["line.level"] + params["line.level_bias"]  # [horizons, 1]
    reads = u @ params["line.read"]  # [horizons, line]
    return (x @ params["line.path"]) @ reads.T + level.T


def shares(params: dict, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Each expert's share at each row and horizon, [rows, horizons, experts]: FLOOR for each,
    and the rest of the whole given out by a softmax of a small layer over the row's situation
    and where the horizon stands."""
    look = params["router.look"]
    rows = situation(x) @ look[: len(SCALARS)]  # [rows, router]
    places = tree.place(h, x.dtype) @ look[len(SCALARS) :]  # [horizons, router]
    hidden = torch.relu(
        rows[:, None, :] + places[None, :, :] + params["router.look_bias"]
    )
    given = torch.softmax(
        hidden @ params["router.out"] + params["router.out_bias"], dim=2
    )
    return FLOOR + (1 - FLOOR * len(EXPERTS)) * given


def forward(params: dict, x: torch.Tensor, horizons) -> dict:
    """At each row of `x` [rows, 971] and each of `horizons`: each expert's logit of up, their
    plain mean, `mean`, and their mean by the router's shares, `routed`, [rows, horizons]
    apiece; and the shares, `share` [rows, horizons, experts]. `routed` takes the experts'
    logits as they are, without a way back to them (detach), so its loss teaches the router
    alone."""
    horizons = torch.as_tensor(horizons).reshape(-1).tolist()
    if min(horizons) < 1:
        raise ValueError("a horizon is at least one minute")
    h = torch.tensor(horizons, device=x.device)
    out = {
        who: bent(params, who, part, tree.identity(params, who, h))
        for who, part in seen(x).items()
    }
    out["line"] = straight(params, x, tree.identity(params, "line", h))
    each = torch.stack([out[who] for who in EXPERTS], dim=2)
    share = shares(params, x, h)
    return out | {
        "mean": each.mean(dim=2),
        "routed": (share * each.detach()).sum(dim=2),
        "share": share,
    }


# --- step 5: the loss -----------------------------------------------------------------------


def sized(logit: torch.Tensor, targets: dict) -> torch.Tensor:
    """The tree's `sized` loss of a logit of up: its cross-entropy against up, each pair
    counted as much as its move, |z|, and averaged over the pairs whose KUTBIT is awake. The
    chance that makes it smallest is E[z⁺] / E|z|, whose lean, twice it less one, is
    E[z] / E|z|. An asleep pair's targets are set to zero first, so it weighs nothing."""
    awake = targets["awake"]
    size = torch.where(awake, targets["z"].abs(), 0.0)
    up = torch.where(awake, targets["up"], 0.0)
    pairs = awake.sum().clamp(min=1)
    return (size * tree.cross_entropy(logit, up)).sum() / pairs


def loss(out: dict, targets: dict) -> tuple:
    """What is learned, the sum of its parts, and the parts: each expert's own loss, which
    teaches it alone, and the routed forecast's, which teaches the router alone."""
    parts = {name: sized(out[name], targets) for name in (*EXPERTS, "routed")}
    return sum(parts.values()), parts


# --- step 6: learning -----------------------------------------------------------------------


def packed(params: dict) -> dict:
    """The parameters in two long rows, `all` the weights and `all_bias` the biases, each in
    the order of `params`. tree.step and tree.averaged_step take the time of so many tensors,
    not of so many numbers: on two rows in place of 68 tensors a step of learning takes 18 ms
    in place of 31, and every number comes out the same."""
    rows = {"all": [], "all_bias": []}
    for name, p in params.items():
        rows["all" if tree.decayed(name) else "all_bias"].append(p.detach().reshape(-1))
    return {row: torch.cat(parts).requires_grad_() for row, parts in rows.items()}


def named(rows: dict, shapes: dict) -> dict:
    """The parameters by name again, each a view into its long row: a step on the rows moves
    them, and their gradients flow back into the rows. `shapes` gives each one's shape, in the
    order they were packed."""
    out = {}
    for row, long in rows.items():
        mine = [n for n in shapes if tree.decayed(n) == tree.decayed(row)]
        parts = long.split([shapes[n].numel() for n in mine])
        out |= {n: part.view(shapes[n]) for n, part in zip(mine, parts, strict=True)}
    return {name: out[name] for name in shapes}


def learning(feed, decay: float, seed: int):
    """The experts and the router learning on `feed` (tree_data.TreeRows), one epoch at a time,
    exactly as tree.learning teaches the tree: everything random drawn from `seed`, batches of
    tree.BATCH rows in a new order each epoch, each at horizons drawn evenly in log h, and
    tree.step's Adam, on the weights packed in two rows. It yields the weights as they start,
    with no average yet; then, after each epoch, the weights as they stand and their average
    over every step so far. It learns the next epoch only when asked for it. The weights it
    yields are the ones it goes on learning: a caller keeps a copy."""
    generator = torch.Generator(device=feed.device).manual_seed(seed)
    params = init(generator, feed.device)
    shapes = {name: p.shape for name, p in params.items()}
    rows = packed(params)
    # the rows' own numbers by name, without gradients: they follow every step
    stand = named({row: long.detach() for row, long in rows.items()}, shapes)
    memory, average = tree.adam(rows), tree.averaging(rows)
    yield stand, None
    while True:
        order = torch.randperm(feed.count, generator=generator, device=feed.device)
        for start in range(0, feed.count, tree.BATCH):
            horizons = tree.drawn_horizons(generator, feed.device)
            x, targets, _ = feed.batch(order[start : start + tree.BATCH], horizons)
            total, _ = loss(forward(named(rows, shapes), x, horizons), targets)
            total.backward()
            tree.step(rows, memory, decay)
            tree.averaged_step(rows, average)
        yield stand, named(tree.mean_of(average), shapes)


# --- step 7: the forecast, once learned -----------------------------------------------------


def forecast(members: list[dict], x: torch.Tensor, horizons) -> dict:
    """The forecasts of an ensemble of members, each seed's weights, without keeping what a
    gradient would need: each of `forward`'s outputs, averaged over the members."""
    total = None
    with torch.no_grad():
        for params in members:
            out = forward(params, x, horizons)
            total = out if total is None else {k: total[k] + v for k, v in out.items()}
    return {k: v / len(members) for k, v in total.items()}


def lean(logit: torch.Tensor) -> torch.Tensor:
    """A logit's lean, from −1 to 1: the chance of up less the chance of down, 2σ(l) − 1."""
    return 2 * torch.sigmoid(logit) - 1
