"""The KUTBIT tree's network: step 2b of the tree (the architecture page of 30 November 2026).

At each row and each horizon h of 1 to 389 minutes ahead, a horizon KUTBIT forecasts what
tree_data.py's targets measure: whether the hedged move to minute h is up, that move in usual
moves (`z`), its size (|z|), its worst and best moments on the way, and its range, the 10% and
90% quantiles of `z`. Beside them a market expert forecasts QQQ's move, its direction, its size
and its worst moment, for information only: KUTBIT never bets on QQQ. TREE_GUIDE.md explains it
step by step.

- One eye for every horizon: a ReLU layer over the 971 inputs, then a second layer that each
  horizon reads in its own way, and beside them a straight path, as the ridge sees.
- Each horizon has an identity, a small network of log h, √h and h, so KUTBIT-274 and
  KUTBIT-275 are alike and KUTBIT-5 is not. The identity sets a gain and a shift on each unit of
  the second layer before its ReLU (FiLM), and how each specialist reads the straight path.
  These start at zero, so at first every horizon looks the same way.
- Six specialists, each with its own hidden layer: direction, return, size, the worst moment,
  the best moment and the range. The range is a centre and a half-width, so its 10% never lies
  above its 90%.
- The market expert is a smaller KUTBIT of the same build that sees only QQQ's columns: QQQ's
  move in each minute of the window, the time of day, the minutes left and the VIX. Its four
  specialists forecast QQQ's direction, move, size and worst moment.
- Beside the direction specialist, a rise and a fall specialist (step 1 of the direction study,
  2 December 2026) forecast whether the move will pay its own round trip upward or downward.
  They are not independent: a moderator sets, at each row and horizon, how much each hears the
  other's hidden layer (a cross-stitch). Above them a judge reads both and the row's round trip
  and gives the chances of up, flat and down, which add up to one.
- Two more heads (step 1b, 6 December 2026) learn the old direction's label, taught by the
  move's size: `sized` counts each pair's cross-entropy as much as its move, |z|; `soft` learns,
  in place of a hard up or down, the chance that the drift was up given the move, Φ(z).
- Every output starts at zero, so a new tree forecasts nothing: a chance of up of one half, a
  `z` of zero; chances of a rise and a fall of one half, the judge's thirds, and halves for the
  two heads of step 1b.
- Each target is learned only where its KUTBIT is awake, with a minute h before the close: the
  chances by the cross-entropy, the values by the square error and the range by the pinball
  loss, all written here, as Adam is.

PyTorch is a tool for tensors and derivatives only (decision 0024, section 7): no `torch.nn`, no
`torch.optim`. Step 2c's harness will call `learn` and `forecast`.
"""

import math

import torch

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS, WINDOW

# --- step 1: the constants ------------------------------------------------------------------

MOST = 389  # the longest horizon: from the open's first entry to the close
BATCH = 4_096  # rows in each step of learning
HORIZONS_A_BATCH = 64  # the horizons each batch learns, drawn afresh, none twice
RATE = 0.001  # how far each step of Adam goes
BETAS = (0.9, 0.999)  # how long Adam remembers a gradient, and its square
EPSILON = 1e-8  # keeps Adam from dividing by nothing
AVERAGE = 0.999  # how much of the weights' running average each step keeps: about its last 1,000
QUANTILES = (0.1, 0.9)  # the range's two ends

# the widths of a horizon KUTBIT's layers
EYE = 256  # the eye's first layer, which reads the inputs
STATE = 64  # its second layer, which each horizon reads in its own way
IDENTITY = 32  # a horizon's identity
LINE = 32  # the straight path
SPECIAL = 32  # each specialist's own hidden layer
JUDGE = (
    8  # the judge's hidden layer, over the rise and fall specialists and the round trip
)
# the moderator's bias at first: each of rise and fall hears the other at about 12%
SHARE_START = -2.0
# and of the market expert's, a smaller KUTBIT of the same build
MARKET_EYE = 64
MARKET_STATE = 32
MARKET_IDENTITY = 16
MARKET_LINE = 16
MARKET_SPECIAL = 16

INPUTS = WINDOW * len(CHANNELS) + len(SCALARS)  # 971: the window, then the scalars
MARKET_COLUMNS = tuple(  # QQQ's move in each minute of the window, then three scalars
    minute * len(CHANNELS) + CHANNELS.index("market") for minute in range(WINDOW)
) + tuple(WINDOW * len(CHANNELS) + SCALARS.index(s) for s in ("time", "left", "vix"))

# each specialist and what it forecasts
SPECIALISTS = {
    "up": ("up",),  # direction: the chance that the hedged move is up, as a logit
    "z": ("z",),  # return: the hedged move, in usual moves
    "size": ("size",),  # size: |z|, through a softplus, so never below zero
    "worst": ("worst",),  # the worst moment on the way
    "best": ("best",),  # the best moment on the way
    "range": ("center", "width"),  # z's 10% and 90%: the centre ∓ softplus(width)
}
MARKET_SPECIALISTS = {
    "up": ("market_up",),
    "move": ("market_move",),
    "size": ("market_size",),
    "worst": ("market_worst",),
}
# the rise and fall specialists: whether the move pays its own round trip upward, or downward
PAIR = ("rise", "fall")
# step 1b's heads, both of the old label, up: "sized" weighs each pair by its move, |z|; "soft"
# learns the soft label Φ(z)
BY_SIZE = ("sized", "soft")


def widths(who: str) -> tuple[int, int, int, int, int]:
    """The widths of `who`'s eye, state, identity, straight path and specialists."""
    if who == "kutbit":
        return EYE, STATE, IDENTITY, LINE, SPECIAL
    return MARKET_EYE, MARKET_STATE, MARKET_IDENTITY, MARKET_LINE, MARKET_SPECIAL


def kinds() -> tuple:
    """The two kinds of KUTBIT: each one's name, the columns it sees and its specialists."""
    return (
        ("kutbit", None, SPECIALISTS),
        ("market", MARKET_COLUMNS, MARKET_SPECIALISTS),
    )


# --- step 2: the parameters -----------------------------------------------------------------


def init(generator, device) -> dict:
    """The tree's parameters, by name: `kutbit.` for the horizon KUTBITs', `market.` for the
    market expert's. A layer a ReLU follows is drawn at He's scale, √(2 / its inputs), so a
    signal neither fades nor grows through it; a layer with no ReLU after it, at √(1 / its
    inputs), so each of its outputs spreads like one input. The biases start at zero, as do
    the identity's gain and shift and every specialist's outputs and reads."""

    def drawn(n_in: int, n_out: int, spread: float) -> torch.Tensor:
        found = torch.randn(n_in, n_out, generator=generator, device=device)
        return found * math.sqrt(spread / n_in)

    def zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape, device=device)

    params = {}
    for who, columns, specialists in kinds():
        inputs = INPUTS if columns is None else len(columns)
        eye, state, identity, line, special = widths(who)
        params |= {
            f"{who}.eye": drawn(inputs, eye, 2),
            f"{who}.eye_bias": zeros(eye),
            f"{who}.look": drawn(eye, state, 2),
            f"{who}.look_bias": zeros(state),
            f"{who}.line": drawn(inputs, line, 1),
            f"{who}.identity1": drawn(3, identity, 2),
            f"{who}.identity1_bias": zeros(identity),
            f"{who}.identity2": drawn(identity, identity, 1),
            f"{who}.identity2_bias": zeros(identity),
            f"{who}.gain": zeros(identity, state),
            f"{who}.shift": zeros(identity, state),
        }
        for name, outputs in specialists.items():
            n = len(outputs)
            params |= {
                f"{who}.{name}.hidden": drawn(state, special, 2),
                f"{who}.{name}.hidden_bias": zeros(special),
                f"{who}.{name}.out": zeros(special, n),
                f"{who}.{name}.out_bias": zeros(n),
                f"{who}.{name}.read": zeros(identity, n * line),
            }
    # drawn last, so that a seed draws the rest of the tree as it always did
    eye, state, identity, line, special = widths("kutbit")
    for name in PAIR:
        params |= {
            f"kutbit.{name}.hidden": drawn(state, special, 2),
            f"kutbit.{name}.hidden_bias": zeros(special),
            f"kutbit.{name}.out": zeros(special, 1),
            f"kutbit.{name}.out_bias": zeros(1),
            f"kutbit.{name}.read": zeros(identity, line),
        }
    params |= {
        "kutbit.moderator": zeros(state, 2),
        "kutbit.moderator_bias": torch.full((2,), SHARE_START, device=device),
        "kutbit.judge.hidden": drawn(3, JUDGE, 2),
        "kutbit.judge.hidden_bias": zeros(JUDGE),
        "kutbit.judge.read": zeros(identity, JUDGE),
        "kutbit.judge.out": zeros(JUDGE, 2),
        "kutbit.judge.out_bias": zeros(2),
    }
    # and step 1b's heads after the judge, for the same reason: each a specialist of one output
    for name in BY_SIZE:
        params |= {
            f"kutbit.{name}.hidden": drawn(state, special, 2),
            f"kutbit.{name}.hidden_bias": zeros(special),
            f"kutbit.{name}.out": zeros(special, 1),
            f"kutbit.{name}.out_bias": zeros(1),
            f"kutbit.{name}.read": zeros(identity, line),
        }
    return {name: p.requires_grad_() for name, p in params.items()}


# --- step 3: each horizon's identity ---------------------------------------------------------


def place(horizons: torch.Tensor, dtype) -> torch.Tensor:
    """Where each horizon stands, [horizons, 3]: log h, √h and h, each scaled to run from
    about −1 at one minute to 1 at MOST minutes."""
    h = horizons.to(dtype)[:, None]
    near = torch.cat(
        [torch.log(h) / math.log(MOST), torch.sqrt(h / MOST), h / MOST], dim=1
    )
    return 2 * near - 1


def identity(params: dict, who: str, horizons: torch.Tensor) -> torch.Tensor:
    """Each horizon's identity, [horizons, its width]: a small network of where it stands, so
    near horizons have near identities."""
    first = params[f"{who}.identity1"]
    hidden = torch.relu(
        place(horizons, first.dtype) @ first + params[f"{who}.identity1_bias"]
    )
    return hidden @ params[f"{who}.identity2"] + params[f"{who}.identity2_bias"]


# --- step 4: the forecast -------------------------------------------------------------------


def sight(params: dict, who: str, x: torch.Tensor, u: torch.Tensor):
    """What `who`'s KUTBITs see in the rows `x` [rows, inputs], one KUTBIT for each identity in
    `u` [horizons, width]: their state [rows, horizons, state] and the straight path [rows,
    line]. The eye reads each row once for every horizon; each horizon then puts its own gain
    and shift on the second layer, before its ReLU."""
    eye = torch.relu(x @ params[f"{who}.eye"] + params[f"{who}.eye_bias"])
    seen = eye @ params[f"{who}.look"] + params[f"{who}.look_bias"]  # [rows, state]
    gain = 1 + u @ params[f"{who}.gain"]  # [horizons, state]
    shift = u @ params[f"{who}.shift"]
    state = torch.relu(seen[:, None, :] * gain[None, :, :] + shift[None, :, :])
    return state, x @ params[f"{who}.line"]


def specialist(params: dict, name: str, state, straight, u, n: int) -> torch.Tensor:
    """A specialist's n outputs at each row and horizon, [rows, horizons, n]: what its own
    hidden layer makes of the state, plus the straight path, read as each horizon's identity
    says."""
    hidden = torch.relu(
        state @ params[f"{name}.hidden"] + params[f"{name}.hidden_bias"]
    )
    bent = hidden @ params[f"{name}.out"] + params[f"{name}.out_bias"]
    reads = (u @ params[f"{name}.read"]).reshape(len(u), n, -1)  # [horizons, n, line]
    return bent + torch.einsum("rl,hnl->rhn", straight, reads)


def rise_and_fall(params: dict, state, straight, u) -> dict:
    """The rise and fall specialists' logits at each row and horizon, [rows, horizons] each.
    Each has its own hidden layer over the state; the moderator, from the state, sets how much
    each hears the other's (a sigmoid apiece); each then reads its mixed layer and the straight
    path, as a specialist does."""
    hidden = {
        name: torch.relu(
            state @ params[f"kutbit.{name}.hidden"]
            + params[f"kutbit.{name}.hidden_bias"]
        )
        for name in PAIR
    }
    share = torch.sigmoid(
        state @ params["kutbit.moderator"] + params["kutbit.moderator_bias"]
    )  # [rows, horizons, 2]: how much rise hears fall, and fall rise
    heard = {
        "rise": (1 - share[..., :1]) * hidden["rise"] + share[..., :1] * hidden["fall"],
        "fall": (1 - share[..., 1:]) * hidden["fall"] + share[..., 1:] * hidden["rise"],
    }
    out = {}
    for name in PAIR:
        s = f"kutbit.{name}"
        bent = heard[name] @ params[f"{s}.out"] + params[f"{s}.out_bias"]
        reads = (u @ params[f"{s}.read"]).reshape(len(u), 1, -1)  # [horizons, 1, line]
        out[name] = (bent + torch.einsum("rl,hnl->rhn", straight, reads))[:, :, 0]
    return out


def judged(params: dict, rise, fall, cost, u) -> tuple:
    """The judge's log-odds of up and of down against flat, [rows, horizons] each: a small
    layer over the rise and fall specialists' logits and the row's round trip, as log(1 + bps),
    shifted by each horizon's identity."""
    paid = torch.log1p(cost.to(rise.dtype))[:, None].expand_as(rise)
    seen = torch.stack([rise, fall, paid], dim=-1)  # [rows, horizons, 3]
    hidden = torch.relu(
        seen @ params["kutbit.judge.hidden"]
        + params["kutbit.judge.hidden_bias"]
        + (u @ params["kutbit.judge.read"])[None]
    )
    found = hidden @ params["kutbit.judge.out"] + params["kutbit.judge.out_bias"]
    return found[..., 0], found[..., 1]


def forward(params: dict, x: torch.Tensor, horizons, cost=None) -> dict:
    """Every forecast at each row of `x` [rows, 971] and each of `horizons`, [rows, horizons]
    apiece: `up`, `market_up`, `rise`, `fall`, `sized` and `soft` as logits, `size` and
    `market_size` through a softplus, and the range as `low` and `high`, its 10% and 90%. Given
    each row's round trip `cost` [rows] in bps, also the judge's `beyond_up` and
    `beyond_down`, the log-odds of up and of down against flat."""
    horizons = torch.as_tensor(horizons).reshape(-1).tolist()
    if min(horizons) < 1:
        raise ValueError("a horizon is at least one minute")
    h = torch.tensor(horizons, device=x.device)
    raw = {}
    for who, columns, specialists in kinds():
        seen = x if columns is None else x[:, list(columns)]
        u = identity(params, who, h)
        state, straight = sight(params, who, seen, u)
        for name, outputs in specialists.items():
            found = specialist(
                params, f"{who}.{name}", state, straight, u, len(outputs)
            )
            for i, output in enumerate(outputs):
                raw[output] = found[:, :, i]
        if who == "kutbit":
            raw |= rise_and_fall(params, state, straight, u)
            for (
                name
            ) in BY_SIZE:  # each reads the state as the six do, with no round trip
                raw[name] = specialist(params, f"kutbit.{name}", state, straight, u, 1)[
                    :, :, 0
                ]
            if cost is not None:
                raw["beyond_up"], raw["beyond_down"] = judged(
                    params, raw["rise"], raw["fall"], cost, u
                )
    center, half = raw.pop("center"), softplus(raw.pop("width"))
    return raw | {
        "size": softplus(raw["size"]),
        "market_size": softplus(raw["market_size"]),
        "low": center - half,
        "high": center + half,
    }


# --- step 5: the loss -----------------------------------------------------------------------


def softplus(x: torch.Tensor) -> torch.Tensor:
    """log(1 + eˣ), never overflowing: the larger of x and zero, written (x + |x|) / 2, plus
    log(1 + e^−|x|). Written so its slope at exactly zero is one half, as it should be: PyTorch
    takes the slopes of ReLU and of |x| at zero as zero, so with max(x, 0) an output that starts
    at zero would get no gradient and never learn."""
    return (x + x.abs()) / 2 + torch.log1p(torch.exp(-x.abs()))


def cross_entropy(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The cross-entropy of a chance given as a logit l, against y from 0 to 1:
    −y·log σ(l) − (1 − y)·log(1 − σ(l)), which is softplus(l) − l·y. Its slope is σ(l) − y, so
    the chance that makes it smallest is y itself; for a soft label between 0 and 1 its least
    is y's own entropy, not zero."""
    return softplus(logit) - logit * y


def normal_chance(z: torch.Tensor) -> torch.Tensor:
    """Φ(z), the standard normal's chance below z, as ½·erfc(−z/√2), which stays exact far
    below zero. For a move z that is a drift plus a usual move's noise, with nothing known of
    the drift before it, Φ(z) is the chance that the drift was up: one half after no move, 54%
    after a move of 0.1, 84% after one of 1."""
    return 0.5 * torch.erfc(-z / math.sqrt(2))


def three_way(up, down, rise, fall) -> torch.Tensor:
    """The cross-entropy of the judge's three chances, given as the log-odds of up and of down
    against flat, for a move that rose (rise 1), fell (fall 1) or did neither:
    log(1 + e^up + e^down) less the log-odds of what came."""
    flat = torch.zeros_like(up)
    return (
        torch.logsumexp(torch.stack([up, flat, down]), dim=0) - up * rise - down * fall
    )


def pinball(miss: torch.Tensor, quantile: float) -> torch.Tensor:
    """The pinball loss of a quantile's forecast, for a miss of the target less the forecast:
    the quantile times the miss when the target lies above, one less the quantile times it when
    below. The forecast that makes its mean smallest is the target's quantile."""
    return torch.maximum(quantile * miss, (quantile - 1) * miss)


def loss(out: dict, targets: dict) -> tuple:
    """The tree's loss, the sum of its parts, and the parts: each target's loss, averaged over
    the pairs of a row and a horizon whose KUTBIT is awake. An asleep pair's targets are set to
    zero first and its losses left out, so nothing it holds can reach a gradient."""
    awake = targets["awake"]
    pairs = awake.sum().clamp(min=1)

    def target(name: str) -> torch.Tensor:
        return torch.where(awake, targets[name], 0.0)

    def mean(values: torch.Tensor) -> torch.Tensor:
        return torch.where(awake, values, 0.0).sum() / pairs

    def square(name: str) -> torch.Tensor:
        return mean((out[name] - target(name)) ** 2)

    low, high = QUANTILES
    parts = {
        "up": mean(cross_entropy(out["up"], target("up"))),
        "z": square("z"),
        "size": square("size"),
        "worst": square("worst"),
        "best": square("best"),
        "low": mean(pinball(target("z") - out["low"], low)),
        "high": mean(pinball(target("z") - out["high"], high)),
        "market_up": mean(cross_entropy(out["market_up"], target("market_up"))),
        "market_move": square("market_move"),
        "market_size": square("market_size"),
        "market_worst": square("market_worst"),
    }
    for name in PAIR:  # the ruler of the screen forecasts no rise and no fall
        if name in out:
            parts[name] = mean(cross_entropy(out[name], target(name)))
    # step 1b, of the old label: a pair counts as much as its move, so the chance that makes
    # this smallest is E[z⁺] / E|z|, and its lean, twice it less one, E[z] / E|z|
    if "sized" in out:
        parts["sized"] = mean(
            target("z").abs() * cross_entropy(out["sized"], target("up"))
        )
    # and against the chance that the drift was up, given the move: its least at E[Φ(z)]
    if "soft" in out:
        parts["soft"] = mean(cross_entropy(out["soft"], normal_chance(target("z"))))
    if "beyond_up" in out:
        parts["beyond"] = mean(
            three_way(
                out["beyond_up"], out["beyond_down"], target("rise"), target("fall")
            )
        )
    return sum(parts.values()), parts


# --- step 6: Adam, by hand ------------------------------------------------------------------


def adam(params: dict) -> dict:
    """Adam's memory: its step count, and for each parameter the running mean of its
    gradient (m) and of its gradient's square (v)."""
    return {
        "step": 0,
        "m": {name: torch.zeros_like(p) for name, p in params.items()},
        "v": {name: torch.zeros_like(p) for name, p in params.items()},
    }


def decayed(name: str) -> bool:
    """Whether weight decay pulls the parameter `name` in: every weight, never a bias."""
    return not name.endswith("_bias")


def step(params: dict, memory: dict, decay: float) -> None:
    """One step of Adam with decoupled weight decay, from the gradients the last backward pass
    left; it clears them. A weight first shrinks by RATE × decay, then moves by RATE times its
    gradient's mean over the root of its square's mean, both corrected for starting at zero."""
    memory["step"] += 1
    t = memory["step"]
    b1, b2 = BETAS
    with torch.no_grad():
        for name, p in params.items():
            g = p.grad
            m, v = memory["m"][name], memory["v"][name]
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            if decayed(name):
                p.mul_(1 - RATE * decay)
            p.sub_(RATE * m_hat / (v_hat.sqrt() + EPSILON))
            p.grad = None


def averaging(params: dict) -> dict:
    """The weights' running average, kept as Adam keeps a gradient's: its step count and, for
    each parameter, a running sum that starts at zero."""
    return {
        "step": 0,
        "sum": {name: torch.zeros_like(p) for name, p in params.items()},
    }


def averaged_step(params: dict, average: dict) -> None:
    """After a step of Adam, each parameter's running sum takes in its new value:
    sum = AVERAGE·sum + (1 − AVERAGE)·p."""
    average["step"] += 1
    with torch.no_grad():
        for name, p in params.items():
            average["sum"][name].mul_(AVERAGE).add_(p, alpha=1 - AVERAGE)


def mean_of(average: dict) -> dict:
    """The average of the weights so far: the running sum corrected for starting at zero, as
    Adam corrects m. The weights of t steps ago count AVERAGE^t as much as the last, and all
    the steps' weights add up to one."""
    t = average["step"]
    return {name: s / (1 - AVERAGE**t) for name, s in average["sum"].items()}


# --- step 7: learning -----------------------------------------------------------------------


def drawn_horizons(generator, device) -> list[int]:
    """HORIZONS_A_BATCH horizons from 1 to MOST, none twice, drawn from `generator`, in order.
    Each is drawn with a chance in proportion to 1 / h, evenly in log h as the identity sees
    them: the five KUTBITs of 1 to 5 minutes are in nearly every batch, while a long horizon,
    with many near neighbours to learn from, comes now and then. Drawn evenly in h, the five
    together would be in a batch less than once."""
    weights = 1 / torch.arange(1, MOST + 1, device=device, dtype=torch.float64)
    drawn = torch.multinomial(weights, HORIZONS_A_BATCH, generator=generator)
    return (drawn + 1).sort().values.tolist()


def learning(feed, decay: float, seed: int):
    """The tree learning on `feed` (tree_data.TreeRows), one epoch at a time, everything random
    drawn from `seed`: first the weights, then each epoch's order of the rows, in batches of
    BATCH, and each batch's horizons. It yields the weights as they start, with no average yet;
    then, after each epoch, the weights as they stand and their average over every step so far
    (mean_of). It learns the next epoch only when asked for it, so the caller decides when to
    stop. The weights it yields are the ones it goes on learning: a caller keeps a copy."""
    generator = torch.Generator(device=feed.device).manual_seed(seed)
    params = init(generator, feed.device)
    memory, average = adam(params), averaging(params)
    yield params, None
    while True:
        order = torch.randperm(feed.count, generator=generator, device=feed.device)
        for start in range(0, feed.count, BATCH):
            horizons = drawn_horizons(generator, feed.device)
            x, targets, cost = feed.batch(order[start : start + BATCH], horizons)
            total, _ = loss(forward(params, x, horizons, cost), targets)
            total.backward()
            step(params, memory, decay)
            averaged_step(params, average)
        yield params, mean_of(average)


def learn(feed, decay: float, seed: int, epochs: int, after_epoch) -> dict:
    """The tree learned on `feed` for `epochs` epochs, as `learning` learns it, its weights as
    they stand at the end. After each epoch, counted from 1, it calls after_epoch(epoch,
    params)."""
    steps = learning(feed, decay, seed)
    params, _ = next(steps)
    for epoch in range(1, epochs + 1):
        params, _ = next(steps)
        after_epoch(epoch, params)
    return params


# --- step 8: the forecast, once learned -----------------------------------------------------


def forecast(params: dict, x: torch.Tensor, horizons, cost=None) -> dict:
    """The forecasts of `x` at `horizons`, without keeping what a gradient would need, and the
    chances as chances, from 0 to 1: of up, of QQQ's up, of a rise, of a fall, and step 1b's
    two of up; and, given each row's round trip, the judge's chances of up and of down, beside
    flat's."""
    with torch.no_grad():
        out = forward(params, x, horizons, cost)
    found = out | {
        c: torch.sigmoid(out[c]) for c in ("up", "market_up", *PAIR, *BY_SIZE)
    }
    if "beyond_up" in out:
        flat = torch.zeros_like(out["beyond_up"])
        three = torch.softmax(
            torch.stack([out["beyond_up"], flat, out["beyond_down"]]), dim=0
        )
        found |= {"beyond_up": three[0], "beyond_down": three[2]}
    return found
