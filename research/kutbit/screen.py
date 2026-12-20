"""The KUTBIT tree's screen, step 2c: every horizon KUTBIT's karne on days it never saw.

The tree (`tree.py`) learns on 2016-2017, for as many epochs as did best on the learning years'
last quarter: it first learns on the rows before CHECK_FROM, its loss on the quarter is taken
after each epoch, the epoch whose KUTBIT losses (CHOSEN_BY) add up to the least is kept, and the
tree learns again on all of 2016-2017 for that many. Its chances are then scaled (temperature
scaling): a chance's logit l becomes b + s·(l − b), b the logit of the learning rows' rate of up
at its horizon, with one scale s for each chance and band, chosen from SCALES on the quarter by
the tree as it stood after the epochs kept, before it had seen the quarter.

On 2018 each horizon KUTBIT's specialists are judged, each against a ruler of its own: at each
horizon and for each target, a ridge fitted the skill test's way (`skill.fit`) on the same rows,
inputs and targets, at the pairs where the KUTBIT is awake. A ridge's penalty is chosen for each
band of horizons and each target by fitting it on
2016 and judging it on 2017, so 2018 is looked at once, at the end. The direction's ruler is the
ridge's chance, kept between 0 and 1, and beside it the learning rows' rate of up at each
horizon. The range's ruler is the ridge's return, plus the ridge's size (at least FLOOR) times
the points where 10% and 90% of the learning rows fell from it, in those sizes.

The karne, for each of the 389 horizon KUTBITs and each band of the six commanders:
- return (`z`): each day's correlation with z, about the means of all the pairs, and its margin
  over the ruler day by day, with a t; and the square error;
- direction (`up`): each day's correlation of its chance with up, and its margin over the
  ruler's, with a t; the Brier score, against the ruler's and the rate of up's; and, in each
  tenth of its chances, how often up came;
- size, worst and best: each day's correlation and the square error, against the ruler's;
- range: the share of z below `low` and above `high`, 10% each when right, and the pinball loss
  against the ruler's;
- the strongest 1% of the return's forecasts at each horizon, traded in their direction: the
  hedged return in bps after each signal's own round trip, with a t clustered by day.
A specialist beats its ruler at a horizon where its margin, day by day, reaches a t of PROOF: in
each day's correlation for the return and the direction, whose edge is small enough that a
forecast's own noise would decide a loss; in its loss for the others. The market expert is
judged the same way against ridges on its own columns, for information only: KUTBIT never bets
on QQQ.

The runs, each in data/llmenv with eight threads:
- `smoke`: the first days of the random walks' years and check quarter through every step,
  timed. It shows no score.
- `placebo`: the screen on the skill test's random walks, where nothing can be forecast. No
  direction measure (each day's correlation of the return, the direction, QQQ's move and its
  direction, the tree's margins over the ruler in them, and the strongest 1%) may reach |t|
  PLACEBO_T in any band, or the harness is wrong and nothing runs on real prices. Losses are
  shown, not gated: a forecast's own noise adds to its loss every day. And a walk keeps each
  minute's usual move and the beta, so how wild a row is can be known: size, worst, best and
  range are shown too.
- `screen`: the same on real prices, after a placebo that passed on today's code. Every run is
  kept, so each look at 2018 stays on the record. It keeps the tree and the ruler it learned.
- `without-qqq`: the tree learned again with QQQ's moves taken out of what it sees, judged on
  the same days beside the screen's tree and ruler; after a screen on today's code.

Each record keeps the SHA-256 of CODE. The records, the tree, the ruler and the page,
screen.html, are in DATA/kutbit/screen.

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/screen.py \\
        smoke|placebo|screen|without-qqq [DATA]
"""

import hashlib
import html
import json
import math
import sys
import time
import warnings
from datetime import UTC, date, datetime
from pathlib import Path

import costs
import curve_data
import net_data
import net_harness
import numpy as np
import skill
import tree_data

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS, WINDOW

# --- the settings ---------------------------------------------------------------------------

DATA = Path("data")
HERE = Path(__file__).parent
LEARN_YEARS = (2016, 2017)  # the tree and the ruler learn on these
# a ridge's penalty: fitted on the first year, chosen on the second
FIT_YEAR, CHOOSE_YEAR = LEARN_YEARS
# the learning years' last quarter, on which the tree's epochs are chosen
CHECK_FROM = date(2017, 10, 1)
JUDGE_YEAR = 2018
# the tree's: the seeds of its ensemble, the first of them alone judged beside it as one
# tree; EPOCHS, the most it may learn
SEEDS, EPOCHS, DECAY = (1, 2, 3, 4, 5), 10, 0.1
# the epochs the quarter's loss may go without a new least before the tree stops learning
PATIENCE = 2
# the tree's weights after an epoch: as they stand, or their average over the steps so far
WAYS = ("last", "average")
MOST = curve_data.MOST  # the longest horizon, 389 minutes
# the six commanders' bands
BANDS = ((1, 5), (6, 15), (16, 30), (31, 60), (61, 120), (121, MOST))
PENALTIES = skill.PENALTIES
INPUTS = WINDOW * len(CHANNELS) + len(SCALARS)  # 971
STOCK = ("z", "up", "size", "worst", "best")  # the ruler's ridges on all the inputs
# and on the market expert's columns
MARKET = ("market_move", "market_up", "market_size", "market_worst")
VALUES = ("z", "size", "worst", "best", "market_move", "market_size", "market_worst")
CHANCES = ("up", "market_up")
# the rise and fall specialists' chances (tree.PAIR); the screen judges them from the next step
PAIR = ("rise", "fall")
# step 1b's two heads of the old label, up (tree.BY_SIZE), each a chance of up
BY_SIZE = ("sized", "soft")
# the parts of tree.loss the horizon KUTBITs answer for: they choose the tree's epochs, while
# the market expert's are for information
CHOSEN_BY = (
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
# the judge's chances of up and of down beyond the round trip; flat's is what is left
JUDGE_CHANCES = ("beyond_up", "beyond_down")
# views of the tree's direction, each judged as a return forecast. Step 1 of the direction
# study: the judge's lean, P(up) − P(down); the rise and fall pair's, P(rise) − P(fall); the old
# direction's, 2·P(up) − 1. Step 1b: the leans of the two heads taught by the move's size,
# 2·P(sized) − 1 and 2·P(soft) − 1
STEP1 = ("lean", "pair lean", "old lean")
STEP1B = ("sized lean", "soft lean")
VIEWS = STEP1 + STEP1B
# each lean's margin over the old direction is part of the placebo's verdict
LEANS = ("lean", *STEP1B)
QQQ_COLUMNS = tuple(  # QQQ's move in each minute of the window
    minute * len(CHANNELS) + CHANNELS.index("market") for minute in range(WINDOW)
)
MARKET_COLUMNS = QQQ_COLUMNS + tuple(  # and what the market expert sees beside it
    WINDOW * len(CHANNELS) + SCALARS.index(name) for name in ("time", "left", "vix")
)
KINDS = {"stock": (None, STOCK), "market": (MARKET_COLUMNS, MARKET)}
STRONGEST = 0.01  # the share of a horizon's return forecasts traded
QUANTILES = (0.1, 0.9)  # the range's two ends
FLOOR = 0.05  # the least size the ruler's range is drawn with
EDGE = 1e-3  # a ruler's chance is kept this far from 0 and 1 for the cross-entropy
# each chance's scale about the learning rows' rate of up, chosen in each band on the check
# quarter from these: below 1 it pulls the tree's chances toward the rate, above 1 pushes them
# away. Never 0, which would leave every chance at the rate and nothing to correlate.
SCALES = tuple(round(0.01 * i, 2) for i in range(1, 201))
SCALES_AT_ONCE = 16  # the scales tried together on a chunk of rows
# judged rows for the strongest's cut, the tenths and the judged loss
SAMPLE = 131_072
RANGE_SAMPLE = 262_144  # learning rows for the points of the ruler's range
SAMPLE_SEED = 29
CHUNK = 4_096  # rows at a time
TENTHS = 10
PROOF = 2.0
PLACEBO_T = skill.PLACEBO_T
# the smoke's first sessions of each year and of the check quarter, enough for whole chunks
SMOKE_DAYS = 30
CODE = (
    "screen.py",
    "tree.py",
    "tree_data.py",
    "curve_data.py",
    "net_harness.py",
    "net_data.py",
    "skill.py",
    "costs.py",
)


def horizons() -> tuple[int, ...]:
    return tuple(range(1, MOST + 1))


def checked_bands() -> None:
    """The bands must hold every horizon once, in order."""
    found = [h for lo, hi in BANDS for h in range(lo, hi + 1)]
    if found != list(horizons()):
        raise ValueError(f"the bands {BANDS} do not hold 1 to {MOST} once each")


def inputs_of(kind: str) -> int:
    columns, _ = KINDS[kind]
    return INPUTS if columns is None else len(columns)


def sample(count: int, size: int) -> np.ndarray:
    """`size` of `count` row positions, the same at every run, in order."""
    rng = np.random.default_rng(SAMPLE_SEED)
    return np.sort(rng.choice(count, size=min(size, count), replace=False))


def positions(rows: np.ndarray, on, size: int | None = None):
    """`rows` CHUNK (or `size`) at a time: where each chunk starts, its rows, and them as a
    tensor."""
    import torch

    size = size or CHUNK
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        yield start, part, torch.as_tensor(part, device=on)


def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """top / bottom where bottom is above zero, NaN elsewhere."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan)


def quiet_nan(function, *args, **kwargs):
    """A numpy reduction that may meet a slice of NaNs only, which then gives NaN quietly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return function(*args, **kwargs)


# --- the ruler: a ridge for each horizon and target -----------------------------------------


class Running:
    """The moments of the rows added so far, on the device in float64, as skill.Moments keeps
    them: their count, the sums of their inputs and cross products, and for each horizon and
    target the target's sum and its products with the inputs. A row's targets are zero where it
    is asleep, so it adds nothing there."""

    def __init__(self, inputs: int, width: int, device):
        import torch

        def zeros(*shape):
            return torch.zeros(*shape, dtype=torch.float64, device=device)

        self.n, self.s, self.q = 0, zeros(inputs), zeros(inputs, inputs)
        self.r, self.t = zeros(inputs, width), zeros(width)

    def add(self, x, y) -> None:
        """Rows `x` [rows, inputs] and their targets `y` [rows, columns]: the first columns of
        the width, since a row has no target beyond the horizons it is awake at."""
        width = y.shape[1]
        self.n += len(x)
        self.s += x.sum(dim=0)
        self.q += x.T @ x
        self.r[:, :width] += x.T @ y
        self.t[:width] += y.sum(dim=0)

    def moments(self, columns: slice) -> skill.Moments:
        """The moments so far, copied: on the CPU a tensor's numpy array is the tensor itself,
        and would go on changing as rows are added."""
        return skill.Moments(
            self.n,
            self.s.cpu().numpy().copy(),
            self.q.cpu().numpy().copy(),
            self.r[:, columns].cpu().numpy().copy(),
            self.t[columns].cpu().numpy().copy(),
        )


def fit(m: skill.Moments, penalty: float) -> skill.Ridge:
    """skill.fit, or a ridge forecasting nothing where fewer than two rows are awake."""
    if m.n < 2:
        return skill.Ridge(np.zeros(m.r.shape[1]), np.zeros(m.r.shape))
    return skill.fit(m, penalty)


def awake_counts(left: np.ndarray) -> np.ndarray:
    """At each horizon h, how many rows are awake: those with at least h - 1 minutes left."""
    counts = np.bincount(np.minimum(left, MOST - 1).astype(np.int64), minlength=MOST)
    return np.cumsum(counts[::-1])[::-1]


def added(feed, part: np.ndarray, early: np.ndarray, running: dict, hs) -> None:
    """Rows `part` of the feed, at horizons `hs`, into the running moments of their year:
    `early` marks those of FIT_YEAR."""
    import torch

    index = torch.as_tensor(part, device=feed.device)
    x, _ = feed.inputs.batch(index)
    found = feed.targets(index, hs)
    awake = found["awake"] > 0
    first = torch.as_tensor(early, device=feed.device)
    for kind, (columns, names) in KINDS.items():
        seen = (x if columns is None else x[:, list(columns)]).double()
        y = torch.stack([torch.where(awake, found[n], 0.0) for n in names], dim=2)
        y = y.reshape(len(part), -1)
        for year, mine in (("early", first), ("late", ~first)):
            if bool(mine.any()):
                running[(kind, year)].add(seen[mine], y[mine])


def moments_each(feed, early: np.ndarray):
    """Each horizon's moments, from the longest to the shortest, for each kind: on the learning
    rows of FIT_YEAR (`early`, a mask over the feed's rows), and on all of them. Yields (h,
    {(kind, "early" or "final"): skill.Moments}).

    The rows go in by the minutes they have left, most first. When horizon h's turn comes, every
    row awake at h has gone in and no other: the rows still to come have fewer than h - 1
    minutes left. So one pass gives each horizon its own rows' moments, and each row is read
    once."""
    left = feed.left.cpu().numpy()
    order = np.argsort(-left, kind="stable")
    upto = awake_counts(left)
    hs = horizons()
    running = {
        (kind, year): Running(inputs_of(kind), MOST * len(names), feed.device)
        for kind, (_, names) in KINDS.items()
        for year in ("early", "late")
    }
    done = 0
    for h in range(MOST, 0, -1):
        for start in range(done, upto[h - 1], CHUNK):
            part = order[start : min(start + CHUNK, upto[h - 1])]
            added(feed, part, early[part], running, hs[:h])
        done = upto[h - 1]
        found = {}
        for kind, (_, names) in KINDS.items():
            columns = slice((h - 1) * len(names), h * len(names))
            first = running[(kind, "early")].moments(columns)
            found[(kind, "early")] = first
            found[(kind, "final")] = first + running[(kind, "late")].moments(columns)
        yield h, found


def fitted(feed, early: np.ndarray, log=print, clock: dict | None = None) -> dict:
    """Every horizon's ridges, for each target at each penalty, on the learning rows of FIT_YEAR
    (`early`, a mask over the feed's rows) and on all of them; with each horizon's rows and
    the means of its targets. `clock` gets the seconds of the pass and of the fits."""
    found = {
        (kind, part): {
            "intercept": np.zeros((len(PENALTIES), MOST, len(names))),
            "beta": np.zeros((len(PENALTIES), inputs_of(kind), MOST, len(names))),
            "rows": np.zeros(MOST, dtype=np.int64),
            "mean": np.full((MOST, len(names)), np.nan),
        }
        for kind, (_, names) in KINDS.items()
        for part in ("early", "final")
    }
    started, solving = time.time(), 0.0
    for h, each in moments_each(feed, early):
        began = time.time()
        for key, m in each.items():
            into = found[key]
            into["rows"][h - 1] = m.n
            if m.n:
                into["mean"][h - 1] = m.t / m.n
            for p, penalty in enumerate(PENALTIES):
                ridge = fit(m, penalty)
                into["intercept"][p, h - 1] = ridge.intercept
                into["beta"][p, :, h - 1] = ridge.beta
        solving += time.time() - began
        if h % 50 == 1:
            log(
                f"  the ruler: horizons {h}-{MOST} fitted ({time.time() - started:.0f} s)"
            )
    if clock is not None:
        clock["moments"] = time.time() - started - solving
        clock["fits"] = solving
    return found


def chosen(feed, late: np.ndarray, found: dict, log=print) -> dict:
    """For each kind, target and band, the penalty whose FIT_YEAR ridges forecast CHOOSE_YEAR's
    awake pairs (`late`, a mask over the feed's rows) best: their correlation, as skill.choose
    scores a penalty, averaged over the band's horizons. A tie keeps the smaller penalty."""
    import torch

    hs, device = horizons(), feed.device
    weights, sums = {}, {}
    for kind, (_, names) in KINDS.items():
        fits = found[(kind, "early")]
        beta = torch.as_tensor(fits["beta"], dtype=torch.float32, device=device)
        weights[kind] = (
            beta.permute(1, 0, 2, 3).reshape(beta.shape[1], -1),
            torch.as_tensor(
                fits["intercept"].reshape(-1), dtype=torch.float32, device=device
            ),
        )
        shape = (len(PENALTIES), MOST, len(names))
        sums[kind] = {
            k: torch.zeros(
                shape[1:] if k in ("y", "yy") else shape,
                dtype=torch.float64,
                device=device,
            )
            for k in ("f", "ff", "fy", "y", "yy")
        } | {"n": torch.zeros(MOST, dtype=torch.float64, device=device)}
    started = time.time()
    with torch.no_grad():
        for _, part, index in positions(np.flatnonzero(late), device, CHUNK // 4):
            x, _ = feed.inputs.batch(index)
            target = feed.targets(index, hs)
            awake = target["awake"] > 0
            for kind, (columns, names) in KINDS.items():
                seen = x if columns is None else x[:, list(columns)]
                w, b = weights[kind]
                f = (seen @ w + b).reshape(len(part), len(PENALTIES), MOST, len(names))
                f = torch.where(awake[:, None, :, None], f.double(), 0.0)
                y = torch.stack(
                    [torch.where(awake, target[n], 0.0) for n in names], dim=2
                )
                s = sums[kind]
                s["f"] += f.sum(dim=0)
                s["ff"] += (f * f).sum(dim=0)
                s["fy"] += (f * y[:, None]).sum(dim=0)
                s["y"] += y.sum(dim=0)
                s["yy"] += (y * y).sum(dim=0)
                s["n"] += awake.sum(dim=0)
    log(
        f"  the ruler: penalties judged on {CHOOSE_YEAR} ({time.time() - started:.0f} s)"
    )
    choice = {}
    for kind, (_, names) in KINDS.items():
        s = {k: v.cpu().numpy() for k, v in sums[kind].items()}
        n = s["n"][:, None]
        cov = s["fy"] - s["f"] * ratio(s["y"], n)[None]
        vf = s["ff"] - s["f"] * ratio(s["f"], n[None])
        vy = (s["yy"] - s["y"] * ratio(s["y"], n))[None]
        ok = (vf > 0) & (vy > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(ok, cov / np.sqrt(np.where(ok, vf * vy, 1.0)), np.nan)
        choice[kind] = {}
        for k, name in enumerate(names):
            choice[kind][name] = []
            for lo, hi in BANDS:
                scores = quiet_nan(np.nanmean, corr[:, lo - 1 : hi, k], axis=1)
                best = 0 if np.isnan(scores).all() else int(np.nanargmax(scores))
                choice[kind][name].append(
                    {"penalty": PENALTIES[best], "scores": scores.tolist()}
                )
    return choice


def ruler_of(found: dict, choice: dict) -> dict:
    """The ridges kept: for each kind, target and band, the fit on all the learning rows at the
    penalty chosen; and each chance's rate of up on them, at each horizon."""
    arrays = {}
    for kind, (_, names) in KINDS.items():
        fits = found[(kind, "final")]
        intercept = np.zeros((MOST, len(names)))
        beta = np.zeros((inputs_of(kind), MOST, len(names)))
        for k, name in enumerate(names):
            for (lo, hi), kept in zip(BANDS, choice[kind][name], strict=True):
                p = PENALTIES.index(kept["penalty"])
                intercept[lo - 1 : hi, k] = fits["intercept"][p, lo - 1 : hi, k]
                beta[:, lo - 1 : hi, k] = fits["beta"][p, :, lo - 1 : hi, k]
        arrays[f"{kind}_intercept"], arrays[f"{kind}_beta"] = intercept, beta
        for k, name in enumerate(names):
            if name in CHANCES:
                arrays[f"base_{name}"] = fits["mean"][:, k]
    return arrays


class Ruler:
    """The ridges kept, on a device. `forecast(x)` gives every horizon's forecasts of the
    standardised inputs `x`, named as tree.forecast names them, the chances between 0 and 1;
    the range once its points, `low` and `high`, are in the arrays."""

    def __init__(self, arrays: dict, device):
        import torch

        def on(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)

        self.arrays = arrays
        self.parts = {
            kind: (
                on(arrays[f"{kind}_beta"].reshape(inputs_of(kind), -1)),
                on(arrays[f"{kind}_intercept"].reshape(-1)),
                None if columns is None else torch.as_tensor(columns, device=device),
            )
            for kind, (columns, _) in KINDS.items()
        }
        self.points = (
            (on(arrays["low"]), on(arrays["high"])) if "low" in arrays else None
        )

    def forecast(self, x, cost=None) -> dict:
        out = {}  # the ridges need no round trip
        for kind, (_, names) in KINDS.items():
            w, b, columns = self.parts[kind]
            seen = x if columns is None else x[:, columns]
            f = (seen @ w + b).reshape(len(x), MOST, len(names))
            out |= {name: f[:, :, k] for k, name in enumerate(names)}
        for c in CHANCES:
            out[c] = out[c].clamp(0.0, 1.0)
        if self.points is not None:
            width = out["size"].clamp(min=FLOOR)
            low, high = self.points
            out["low"], out["high"] = out["z"] + low * width, out["z"] + high * width
        return out


def range_points(feed, ruler: Ruler) -> tuple[np.ndarray, np.ndarray]:
    """At each horizon, where QUANTILES of the learning rows' z fell from the ruler's return, in
    the ruler's sizes (at least FLOOR), over RANGE_SAMPLE of the rows."""
    import torch

    rows, hs = sample(feed.count, RANGE_SAMPLE), horizons()
    found = np.full((len(rows), MOST), np.nan)
    with torch.no_grad():
        for start, part, index in positions(rows, feed.device):
            x, _ = feed.inputs.batch(index)
            target = feed.targets(index, hs)
            out = ruler.forecast(x)
            apart = (target["z"] - out["z"].double()) / out["size"].double().clamp(
                min=FLOOR
            )
            apart = torch.where(target["awake"] > 0, apart, torch.nan)
            found[start : start + len(part)] = apart.cpu().numpy()
    low, high = quiet_nan(np.nanquantile, found, QUANTILES, axis=0)
    return low, high


def learned_ruler(
    feed, year: np.ndarray, log=print, clock: dict | None = None
) -> tuple[dict, dict, dict]:
    """The ruler on the learning rows: its fits, the penalties chosen and the arrays kept.
    `clock` gets the seconds of each step."""
    clock = {} if clock is None else clock
    started = time.time()
    found = fitted(feed, year == FIT_YEAR, log, clock)
    began = time.time()
    choice = chosen(feed, year == CHOOSE_YEAR, found, log)
    arrays = ruler_of(found, choice)
    clock["choice"] = time.time() - began
    began = time.time()
    arrays["low"], arrays["high"] = range_points(feed, Ruler(arrays, feed.device))
    clock["range"] = time.time() - began
    log(f"  the ruler: done ({time.time() - started:.0f} s)")
    rows = {kind: found[(kind, "final")]["rows"] for kind in KINDS}
    return arrays, choice, rows


# --- the tree -------------------------------------------------------------------------------


class WithoutQQQ:
    """A feed whose inputs have QQQ's moves at their mean, zero once standardised, so that a
    tree learns without them."""

    def __init__(self, feed):
        import torch

        self.feed, self.count, self.device = feed, feed.count, feed.device
        self.columns = torch.as_tensor(QQQ_COLUMNS, device=feed.device)

    def batch(self, index, hs):
        x, targets, cost = self.feed.batch(index, hs)
        x[:, self.columns] = 0.0
        return x, targets, cost


def members_of(params) -> list[dict]:
    """A tree's weights as the members of an ensemble: one tree is an ensemble of one."""
    return params if isinstance(params, list) else [params]


def forward_of(members: list[dict], x, hs, cost=None) -> dict:
    """An ensemble's forecasts: each member's tree.forward, added up in their order and
    divided by how many there are, the chances as logits. One member's are its own, bit for
    bit. Given each row's round trip `cost`, the judges' log-odds are averaged too."""
    import tree

    total = None
    for params in members:
        out = tree.forward(params, x, hs, cost)
        total = out if total is None else {k: total[k] + v for k, v in out.items()}
    if len(members) == 1:
        return total
    return {k: v / len(members) for k, v in total.items()}


def tree_forecaster(params, blind: bool = False, calibrate=None):
    """The tree's forecasts of standardised inputs at every horizon, its chances from 0 to 1:
    one tree's or an ensemble's mean (forward_of), its chances' logits scaled first by
    `calibrate` (calibrated's) if given; one tree without it gives tree.forecast's own. A
    blind tree's inputs lose QQQ's moves first, and it gives no forecasts of QQQ, since its
    market expert has not seen them."""
    import torch

    hs = horizons()
    members = members_of(params)
    columns = None
    if blind:
        columns = torch.as_tensor(
            QQQ_COLUMNS, device=next(iter(members[0].values())).device
        )

    def forecast(x, cost=None):
        if columns is not None:
            x = x.clone()
            x[:, columns] = 0.0
        with torch.no_grad():
            out = forward_of(members, x, hs, cost)
            if calibrate is not None:
                out = calibrate(out)
        out = out | {
            c: torch.sigmoid(out[c]) for c in CHANCES + PAIR + BY_SIZE if c in out
        }
        if "beyond_up" in out:  # the judge's three chances, as tree.forecast gives them
            flat = torch.zeros_like(out["beyond_up"])
            three = torch.softmax(
                torch.stack([out["beyond_up"], flat, out["beyond_down"]]), dim=0
            )
            out |= {"beyond_up": three[0], "beyond_down": three[2]}
        if blind:
            out = {k: v for k, v in out.items() if not k.startswith("market_")}
        return out

    return forecast


def as_logits(forecaster):
    """A forecaster whose chances are turned into logits, as tree.loss takes them; a chance of
    0 or 1 is kept EDGE away from them first."""
    import torch

    def forecast(x, cost=None):
        out = forecaster(x, cost)
        return out | {
            c: torch.logit(out[c].clamp(EDGE, 1 - EDGE)) for c in CHANCES if c in out
        }

    return forecast


def sample_losses(feed, rows: np.ndarray, forecaster) -> dict:
    """Each part of tree.loss over the awake pairs of `rows` at every horizon; `forecaster`
    gives logits."""
    import torch
    import tree

    totals, pairs, hs = {}, 0, horizons()
    with torch.no_grad():
        for _, _, index in positions(rows, feed.device):
            x, targets, cost = feed.batch(index, hs)
            n = int(targets["awake"].sum())
            _, parts = tree.loss(forecaster(x, cost), targets)
            pairs += n
            for name, value in parts.items():
                totals[name] = totals.get(name, 0.0) + float(value) * n
    return {name: total / pairs for name, total in totals.items()} if pairs else {}


class Subset:
    """Some of a feed's rows as a feed of their own: its row i is the feed's row rows[i]."""

    def __init__(self, feed, rows: np.ndarray):
        import torch

        self.feed, self.count, self.device = feed, len(rows), feed.device
        self.rows = torch.as_tensor(rows, device=feed.device)

    def batch(self, index, hs):
        return self.feed.batch(self.rows[index], hs)


def tree_logits(params, calibrate=None):
    """One tree's or an ensemble's forecasts at every horizon (forward_of), the chances as
    logits, as tree.loss takes them; with `calibrate` (calibrated's), the chances' logits
    scaled. Given each row's round trip, the judge's log-odds too."""
    hs, members = horizons(), members_of(params)
    if calibrate is None:
        return lambda x, cost=None: forward_of(members, x, hs, cost)
    return lambda x, cost=None: calibrate(forward_of(members, x, hs, cost))


def cached(forecaster):
    """The forecaster, remembering its last forecast: asked again of the same inputs, it gives
    the same forecast without making it again, so that views of one tree cost one forecast a
    chunk."""
    last = {}

    def forecast(x, cost=None):
        if last.get("x") is not x or last.get("cost") is not cost:
            last.clear()
            last.update(x=x, cost=cost, out=forecaster(x, cost))
        return last["out"]

    return forecast


def views_of(forecaster) -> dict:
    """Views of a tree's direction, each a forecaster giving only `z`, so that the karne judges
    it as it judges a return forecast: each day's correlation with the return, and its
    strongest 1% after their own cost. "lean", the judge's P(up) − P(down) beyond the round
    trip; "pair lean", the rise and fall specialists' P(rise) − P(fall); "old lean", the old
    direction specialist's 2·P(up) − 1; "sized lean" and "soft lean", 2·P − 1 of the two heads
    of step 1b. `forecaster` gives chances; it should be cached."""

    def view(lean):
        return lambda x, cost=None: {"z": lean(forecaster(x, cost))}

    return {
        "lean": view(lambda out: out["beyond_up"] - out["beyond_down"]),
        "pair lean": view(lambda out: out["rise"] - out["fall"]),
        "old lean": view(lambda out: 2 * out["up"] - 1),
        "sized lean": view(lambda out: 2 * out["sized"] - 1),
        "soft lean": view(lambda out: 2 * out["soft"] - 1),
    }


# --- the chances' scales --------------------------------------------------------------------


def rate_logits(base: dict, device) -> dict:
    """Each chance's rate of up at each horizon, `base[c]`, as a logit [MOST], the rate kept
    EDGE away from 0 and 1; one half where no learning row was awake."""
    import torch

    out = {}
    for c in CHANCES:
        rate = np.nan_to_num(np.asarray(base[c], dtype=np.float64), nan=0.5)
        rate = np.clip(rate, EDGE, 1 - EDGE)
        out[c] = torch.as_tensor(
            np.log(rate / (1 - rate)), dtype=torch.float32, device=device
        )
    return out


def calibrated(scales: dict, base: dict, device):
    """A function of the tree's forecasts, its chances as logits, that pulls each chance toward
    the learning rows' rate of up at its horizon by its band's scale s: a logit l becomes
    b + s·(l − b), b the rate's logit. At s = 1 the tree's own chance; as s falls toward 0, the
    rate. At a horizon the chances keep their order. `scales` gives each chance's scale in each
    band, `base` its rate at each horizon."""
    import torch

    widths = [hi - lo + 1 for lo, hi in BANDS]
    scale = {
        c: torch.as_tensor(
            np.repeat(np.asarray(s, dtype=np.float32), widths), device=device
        )
        for c, s in scales.items()
    }
    rate = rate_logits(base, device)

    def calibrate(out: dict) -> dict:
        return out | {
            c: rate[c] + scale[c] * (out[c] - rate[c]) for c in scale if c in out
        }

    return calibrate


def scale_losses(
    feed, rows: np.ndarray, forecaster, base: dict
) -> tuple[dict, np.ndarray]:
    """At each horizon, each chance's cross-entropy summed over the awake pairs of `rows`, its
    logit pulled toward the rate's by 0 (the rate itself, row 0), then by each of SCALES; and
    the awake pairs at each horizon. `forecaster` gives logits."""
    import torch
    import tree

    hs, device = horizons(), feed.device
    grid = torch.tensor((0.0, *SCALES), dtype=torch.float32, device=device)
    rate = rate_logits(base, device)
    sums = {}
    pairs = torch.zeros(MOST, dtype=torch.float64, device=device)
    with torch.no_grad():
        for _, _, index in positions(rows, device, CHUNK // 2):
            # the scales are up's and QQQ's, which the round trip does not touch
            x, targets, _ = feed.batch(index, hs)
            out, awake = forecaster(x), targets["awake"]
            pairs += awake.sum(dim=0)
            for c in CHANCES:
                if c not in out:
                    continue
                into = sums.setdefault(
                    c,
                    torch.zeros(len(grid), MOST, dtype=torch.float64, device=device),
                )
                apart = out[c] - rate[c]
                for start in range(0, len(grid), SCALES_AT_ONCE):
                    s = grid[start : start + SCALES_AT_ONCE, None, None]
                    lost = tree.cross_entropy(rate[c] + s * apart, targets[c])
                    into[start : start + SCALES_AT_ONCE] += torch.where(
                        awake, lost, 0.0
                    ).sum(dim=1)
    return {c: s.cpu().numpy() for c, s in sums.items()}, pairs.cpu().numpy()


def chosen_scales(losses: dict, pairs: np.ndarray) -> dict:
    """For each chance and band, the scale of SCALES whose cross-entropy over the band's awake
    pairs is least, a tie keeping the smaller; 1, the tree's own chances, in a band without
    pairs. Beside it, the band's cross-entropy a pair at the scale kept (`loss`), at 1 (`tree`)
    and at 0, the rate itself (`rate`). `losses` and `pairs` are scale_losses'."""
    # the row of the tree's own chances; row 0 is the rate's
    one = 1 + SCALES.index(1.0)
    out = {}
    for c, found in losses.items():
        kept = {"scale": [], "loss": [], "tree": [], "rate": []}
        for lo, hi in BANDS:
            n = float(pairs[lo - 1 : hi].sum())
            if n == 0:
                kept["scale"].append(1.0)
                for k in ("loss", "tree", "rate"):
                    kept[k].append(math.nan)
                continue
            mean = found[:, lo - 1 : hi].sum(axis=1) / n
            best = 1 + int(np.argmin(mean[1:]))  # argmin keeps the first of a tie
            kept["scale"].append(SCALES[best - 1])
            kept["loss"].append(float(mean[best]))
            kept["tree"].append(float(mean[one]))
            kept["rate"].append(float(mean[0]))
        out[c] = kept
    return out


def scales_of(chosen: dict) -> dict:
    """Each chance's scale in each band, from chosen_scales' record of them."""
    return {c: found["scale"] for c, found in chosen.items()}


def kept_choice(losses: list[dict]) -> tuple[int, str]:
    """The epoch, counted from 1, and the way of WAYS whose CHOSEN_BY losses add up to the
    least; a tie keeps the earlier epoch, and within an epoch the earlier way."""
    least, kept = math.inf, (1, WAYS[0])
    for epoch, found in enumerate(losses, start=1):
        for way in WAYS:
            total = sum(found[way][part] for part in CHOSEN_BY)
            if total < least:
                least, kept = total, (epoch, way)
    return kept


def copied(params: dict) -> dict:
    """The weights as they stand now, which learning goes on to change."""
    return {k: v.detach().clone() for k, v in params.items()}


def learned_tree(
    feed,
    check: np.ndarray,
    epochs: int,
    base: dict,
    log=print,
    clock: dict | None = None,
):
    """The tree's epochs, its way and its chances' scales, chosen on the learning rows' last
    quarter, and the tree learned for them, an ensemble of a member for each of SEEDS; `check`
    marks the learning rows from CHECK_FROM on, and `base` gives each chance's rate of up on
    the learning rows at each horizon.

    Each member first learns (tree.learning, with its seed and DECAY) on the learning rows
    before the quarter, all of them one epoch at a time, for at most `epochs`. After each
    epoch the ensemble's loss on the quarter is taken, part by part, in both of WAYS: with its
    members' weights as they stand ("last") and with their averages ("average"). Once PATIENCE
    epochs in a row bring no new least, they stop. The epoch and the way whose CHOSEN_BY parts
    add up to the least are kept. The ensemble as it then stood, before it had seen the
    quarter, chooses each chance's scale in each band on the quarter (chosen_scales); its
    first member alone chooses its own, as one tree. Each member learns again on all the
    learning rows for the epochs kept, and keeps the weights of the way kept. The judged year
    is not looked at. `clock` gets the seconds of each learning, of the losses and of the
    scales."""
    import tree

    before, quarter = np.flatnonzero(~check), np.flatnonzero(check)
    if not len(before) or not len(quarter):
        raise ValueError(
            f"the learning rows must hold days before {CHECK_FROM} and after"
        )
    losses, states, started, looked = [], [], time.time(), 0.0
    learnings = [tree.learning(Subset(feed, before), DECAY, seed) for seed in SEEDS]
    for steps in learnings:
        next(steps)  # the weights as they start
    least, since = math.inf, 0
    for epoch in range(1, epochs + 1):
        stood = [next(steps) for steps in learnings]
        began = time.time()
        ways = {"last": [s[0] for s in stood], "average": [s[1] for s in stood]}
        states.append({way: [copied(w) for w in ws] for way, ws in ways.items()})
        losses.append(
            {
                way: sample_losses(feed, quarter, tree_logits(ws))
                for way, ws in ways.items()
            }
        )
        looked += time.time() - began
        totals = {
            way: sum(found[part] for part in CHOSEN_BY)
            for way, found in losses[-1].items()
        }
        log(
            f"  the tree: epoch {epoch} of at most {epochs} on the rows before {CHECK_FROM} "
            f"({time.time() - started:.0f} s), its loss on the quarter "
            + ", ".join(f"{way} {total:.5f}" for way, total in totals.items())
        )
        if min(totals.values()) < least:
            least, since = min(totals.values()), 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    chose = time.time() - started - looked
    kept, way = kept_choice(losses)
    began = time.time()
    chooser = states[kept - 1][way]
    scales = chosen_scales(*scale_losses(feed, quarter, tree_logits(chooser), base))
    one = chosen_scales(*scale_losses(feed, quarter, tree_logits(chooser[:1]), base))
    scaled = time.time() - began
    log(
        f"  the tree: epoch {kept} of {len(losses)} kept, its {way} weights; the chances' "
        "scales "
        + "; ".join(
            f"{c} " + ", ".join(f"{s:.2f}" for s in found_["scale"])
            for c, found_ in scales.items()
        )
        + f" ({scaled:.0f} s); it learns again on all the rows"
    )
    began = time.time()
    members = []
    for seed in SEEDS:
        steps = tree.learning(feed, DECAY, seed)
        next(steps)
        for _ in range(kept):
            params, average = next(steps)
        members.append(copied(params if way == "last" else average))
    if clock is not None:
        clock |= {
            "choose": chose,
            "check": looked,
            "scales": scaled,
            "refit": time.time() - began,
        }
    return members, {
        "seeds": list(SEEDS),
        "epochs": kept,
        "way": way,
        "run": len(losses),
        "average": tree.AVERAGE,
        "check": losses,
        "scales": scales,
        "one": one,
    }


# --- the karne ------------------------------------------------------------------------------


def awake_at(feed, index):
    """Which of `index`'s pairs are awake at every horizon, as tree_data reckons it."""
    import torch

    minutes = torch.arange(MOST, device=feed.device)
    return minutes[None, :] <= feed.left[index][:, None]


def cuts(feed, rows: np.ndarray, forecaster) -> dict:
    """From a forecaster's forecasts of the judged sample `rows`: at each horizon, the size its
    return forecast must reach to be among the STRONGEST; and in each band, the edges of each of
    its chances' tenths."""
    import torch

    size = np.full((len(rows), MOST), np.nan)
    chance = {c: np.full((len(rows), MOST), np.nan) for c in CHANCES}
    with torch.no_grad():
        for start, part, index in positions(rows, feed.device):
            x, _ = feed.inputs.batch(index)
            awake = awake_at(feed, index)
            out = forecaster(x, feed.cost[index])
            keep = slice(start, start + len(part))
            size[keep] = (
                torch.where(awake, out["z"].double().abs(), torch.nan).cpu().numpy()
            )
            for c in CHANCES:
                if c in out:
                    chance[c][keep] = (
                        torch.where(awake, out[c].double(), torch.nan).cpu().numpy()
                    )
    inner = np.arange(1, TENTHS) / TENTHS
    return {
        "strongest": quiet_nan(np.nanquantile, size, 1 - STRONGEST, axis=0),
        "tenths": {
            c: np.array(
                [
                    quiet_nan(np.nanquantile, chance[c][:, lo - 1 : hi], inner)
                    for lo, hi in BANDS
                ]
            )
            for c in CHANCES
            if np.isfinite(chance[c]).any()
        },
    }


class Karne:
    """Sums over the awake pairs of each judged day and horizon, from which every measure of the
    karne follows; and for each chance, in each band and tenth, its pairs, their chances and
    their ups."""

    def __init__(self, days: int, device):
        self.days, self.device, self.sums, self.tenths = days, device, {}, {}

    def add(self, key: tuple, day, values) -> None:
        import torch

        if key not in self.sums:
            self.sums[key] = torch.zeros(
                self.days, values.shape[1], dtype=torch.float64, device=self.device
            )
        self.sums[key].index_add_(0, day, values)

    def add_tenths(self, key: tuple, band: int, found) -> None:
        import torch

        if key not in self.tenths:
            self.tenths[key] = torch.zeros(
                len(BANDS), TENTHS, 3, dtype=torch.float64, device=self.device
            )
        self.tenths[key][band] += found

    def numpy(self) -> tuple[dict, dict]:
        return (
            {k: v.cpu().numpy() for k, v in self.sums.items()},
            {k: v.cpu().numpy() for k, v in self.tenths.items()},
        )


def judged_one(karne: Karne, name: str, out: dict, target: dict, ctx: dict) -> None:
    """One forecaster's forecasts of a chunk into the karne."""
    import torch
    import tree

    awake, y, day = ctx["awake"], ctx["y"], ctx["day"]
    for v in VALUES:
        if v in out:
            f = torch.where(awake, out[v].double(), 0.0)
            karne.add((name, "f", v), day, f)
            karne.add((name, "ff", v), day, f * f)
            karne.add((name, "fy", v), day, f * y[v])
            karne.add((name, "se", v), day, (f - y[v]) ** 2)
    for c in CHANCES:
        if c not in out:
            continue
        p = torch.where(awake, out[c].double(), 0.0)
        karne.add((name, "f", c), day, p)
        karne.add((name, "ff", c), day, p * p)
        karne.add((name, "fy", c), day, p * y[c])
        karne.add((name, "brier", c), day, (p - y[c]) ** 2)
        edges = ctx["tenths"].get((name, c))
        for b, (lo, hi) in enumerate(BANDS):
            if edges is None or not bool(torch.isfinite(edges[b]).all()):
                continue
            inside = awake[:, lo - 1 : hi]
            chances = out[c][:, lo - 1 : hi].double()[inside]
            ups = target[c][:, lo - 1 : hi][inside]
            tenth = torch.bucketize(chances, edges[b])
            found = [
                torch.zeros(
                    TENTHS, dtype=torch.float64, device=chances.device
                ).index_add_(0, tenth, values)
                for values in (torch.ones_like(chances), chances, ups)
            ]
            karne.add_tenths((name, c), b, torch.stack(found, dim=1))
    if "low" in out:
        z, low, high = target["z"], out["low"].double(), out["high"].double()
        karne.add((name, "below"), day, (awake & (z < low)).double())
        karne.add((name, "above"), day, (awake & (z > high)).double())
        lost = tree.pinball(z - low, QUANTILES[0]) + tree.pinball(
            z - high, QUANTILES[1]
        )
        karne.add((name, "pinball"), day, torch.where(awake, lost, 0.0))
    f = out["z"].double()
    chosen_ = awake & (f != 0) & (f.abs() >= ctx["strongest"][name][None, :])
    karne.add((name, "signals"), day, chosen_.double())
    gain = torch.sign(f) * ctx["gross"] - ctx["paid"]
    karne.add((name, "net"), day, torch.where(chosen_, gain, 0.0))


def judged(feed, day: np.ndarray, forecasters: dict, cut: dict, base: dict, log=print):
    """Every judged row through every forecaster, into a karne. `forecasters` maps a name to a
    function of the standardised inputs giving tree.forecast's names, chances from 0 to 1; `cut`
    maps it to its cuts; `base` gives each chance's rate of up at each horizon on the learning
    rows. Returns the karne's sums and tenths, and the days, as numpy."""
    import torch

    hs, device = horizons(), feed.device
    days, where = np.unique(day, return_inverse=True)
    karne = Karne(len(days), device)
    position = torch.as_tensor(where, device=device)

    def on(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

    rates = {c: on(base[c]) for c in CHANCES}
    ctx = {
        "strongest": {name: on(c["strongest"]) for name, c in cut.items()},
        "tenths": {
            (name, c): on(edges)
            for name, found in cut.items()
            for c, edges in found["tenths"].items()
        },
    }
    started = time.time()
    with torch.no_grad():
        for _, _, index in positions(np.arange(feed.count), device, CHUNK // 2):
            x, _ = feed.inputs.batch(index)
            target = feed.targets(index, hs)
            awake = target["awake"] > 0
            ctx |= {
                "awake": awake,
                "day": position[index],
                "y": {v: torch.where(awake, target[v], 0.0) for v in VALUES + CHANCES},
                "gross": target["apart"] * 1e4,
                "paid": feed.cost[index].double()[:, None],
            }
            karne.add(("n",), ctx["day"], awake.double())
            for v in VALUES + CHANCES:
                karne.add(("y", v), ctx["day"], ctx["y"][v])
                karne.add(("yy", v), ctx["day"], ctx["y"][v] ** 2)
            for c in CHANCES:
                missed = torch.where(awake, (rates[c][None, :] - ctx["y"][c]) ** 2, 0.0)
                karne.add(("base", "brier", c), ctx["day"], missed)
            # one object a chunk, so a cached tree is asked once
            cost = feed.cost[index]
            for name, forecaster in forecasters.items():
                judged_one(karne, name, forecaster(x, cost), target, ctx)
    log(f"  the karne: {feed.count:,} rows judged ({time.time() - started:.0f} s)")
    sums, tenths = karne.numpy()
    return sums, tenths, days


# --- the measures, from the karne's sums ----------------------------------------------------


def per_day_correlation(s: dict, name: str, v: str) -> np.ndarray:
    """Each day's correlation of `name`'s forecast of v with v at each horizon, about the means
    of all the pairs at that horizon, as skill.daily_correlation takes it: NaN for a day with
    fewer than two pairs, or with a forecast or a target that does not vary about those means."""
    n = s[("n",)]
    f, ff, fy = (s[(name, k, v)] for k in ("f", "ff", "fy"))
    y, yy = s[("y", v)], s[("yy", v)]
    total = n.sum(axis=0)
    fm, ym = ratio(f.sum(axis=0), total), ratio(y.sum(axis=0), total)
    cov = fy - fm * y - ym * f + n * fm * ym
    vf = ff - 2 * fm * f + n * fm**2
    vy = yy - 2 * ym * y + n * ym**2
    ok = (n >= 2) & (vf > 0) & (vy > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, cov / np.sqrt(np.where(ok, vf * vy, 1.0)), np.nan)


def loss_key(name: str, spec: str) -> tuple:
    """Where a forecaster's loss of a specialist is summed: the square error of a value, the
    Brier score of a chance, the pinball loss of the range."""
    if spec == "range":
        return (name, "pinball")
    if spec in CHANCES:
        return (name, "brier", spec)
    return (name, "se", spec)


def by_horizon(per_day: np.ndarray) -> dict:
    """At each horizon, the mean over the days, its t and the days counted."""
    found = [skill.mean_and_t(per_day[:, j]) for j in range(per_day.shape[1])]
    return {k: [f[k] for f in found] for k in ("mean", "t", "n")}


def by_band(per_day: np.ndarray) -> list[dict]:
    """In each band: each day's mean over the band's horizons, then their mean and its t."""
    return [
        skill.mean_and_t(quiet_nan(np.nanmean, per_day[:, lo - 1 : hi], axis=1))
        for lo, hi in BANDS
    ]


def band_means(values: np.ndarray) -> list[float]:
    """Each band's mean of values given at each horizon, NaNs left out."""
    return [float(quiet_nan(np.nanmean, values[lo - 1 : hi])) for lo, hi in BANDS]


def clustered(net: np.ndarray, signals: np.ndarray, days: int) -> dict:
    """skill.clustered_mean from each day's sum and count: the mean return a signal, its t with
    the days as clusters, and the signals a day."""
    n = float(signals.sum())
    if n < 2:
        return {
            "net": math.nan,
            "t": math.nan,
            "signals_a_day": n / days if days else math.nan,
        }
    mean = float(net.sum()) / n
    se = math.sqrt(float(((net - signals * mean) ** 2).sum())) / n
    return {
        "net": mean,
        "t": mean / se if se > 0 else math.nan,
        "signals_a_day": n / days,
    }


def margin(s: dict, a: str, b: str, spec: str, measure: str) -> dict:
    """`a`'s margin over `b`, day by day, at each horizon and in each band: in each day's
    correlation (a's less b's) or in each day's loss (b's less a's), so that above zero `a` is
    the better."""
    if measure == "corr":
        per_day = per_day_correlation(s, a, spec) - per_day_correlation(s, b, spec)
    else:
        n = s[("n",)]
        per_day = ratio(s[loss_key(b, spec)], n) - ratio(s[loss_key(a, spec)], n)
    return by_horizon(per_day) | {"bands": by_band(per_day)}


def tenths_of(found: np.ndarray) -> list[dict]:
    """Each band's tenths: their pairs, the mean chance and how often up came; and the band's
    largest gap between the two."""
    out = []
    for band in found:
        pairs, chance, came = (
            band[:, 0],
            ratio(band[:, 1], band[:, 0]),
            ratio(band[:, 2], band[:, 0]),
        )
        gaps = np.abs(chance - came)
        out.append(
            {
                "pairs": pairs.tolist(),
                "chance": chance.tolist(),
                "came": came.tolist(),
                "gap": float(quiet_nan(np.nanmax, gaps))
                if np.isfinite(gaps).any()
                else math.nan,
            }
        )
    return out


def forecaster_summary(s: dict, tenths: dict, name: str) -> dict:
    """Every measure of one forecaster at each horizon and in each band."""
    n = s[("n",)]
    total = n.sum(axis=0)
    days = n.shape[0]
    out = {}
    for v in VALUES:
        if (name, "f", v) not in s:
            continue
        corr = per_day_correlation(s, name, v)
        loss = ratio(s[(name, "se", v)].sum(axis=0), total)
        out[v] = {
            "corr": by_horizon(corr),
            "corr_bands": by_band(corr),
            "loss": loss.tolist(),
            "loss_bands": band_means(loss),
        }
    for c in CHANCES:
        if (name, "brier", c) not in s:
            continue
        corr = per_day_correlation(s, name, c)
        loss = ratio(s[(name, "brier", c)].sum(axis=0), total)
        out[c] = {
            "corr": by_horizon(corr),
            "corr_bands": by_band(corr),
            "loss": loss.tolist(),
            "loss_bands": band_means(loss),
        }
        if (name, c) in tenths:
            out[c]["tenths"] = tenths_of(tenths[(name, c)])
    if (name, "pinball") in s:
        shares = {}
        for side in ("below", "above"):
            shares[side] = ratio(s[(name, side)].sum(axis=0), total).tolist()
            shares[f"{side}_bands"] = [
                float(
                    s[(name, side)][:, lo - 1 : hi].sum()
                    / max(total[lo - 1 : hi].sum(), 1)
                )
                for lo, hi in BANDS
            ]
        loss = ratio(s[(name, "pinball")].sum(axis=0), total)
        out["range"] = shares | {"loss": loss.tolist(), "loss_bands": band_means(loss)}
    net, signals = s[(name, "net")], s[(name, "signals")]
    each = [clustered(net[:, j], signals[:, j], days) for j in range(MOST)]
    out["strongest"] = {
        k: [e[k] for e in each] for k in ("net", "t", "signals_a_day")
    } | {
        "bands": [
            clustered(
                net[:, lo - 1 : hi].sum(axis=1),
                signals[:, lo - 1 : hi].sum(axis=1),
                days,
            )
            for lo, hi in BANDS
        ]
    }
    return out


# How a specialist beats its ruler: in each day's correlation where the edge is small and a
# forecast's own noise would decide a loss; elsewhere in its loss. Against the rate of up, which
# does not vary, in the Brier score.
MARK = {"z": "corr", "up": "corr", "market_move": "corr", "market_up": "corr"}
SPECS = ("z", "up", "size", "worst", "best", "range")
MARKET_SPECS = ("market_move", "market_up", "market_size", "market_worst")


def karne_of(
    s: dict, tenths: dict, names: list[str], pairs: list[tuple[str, str]]
) -> dict:
    """The karne: every forecaster's measures, and each pair's margins (`a` over `b`) for each
    specialist both have, with each horizon's mark: 1 where `a` beats `b` at a t of PROOF, -1
    where it loses at that t, 0 between."""
    n = s[("n",)]
    out = {
        "days": int(n.shape[0]),
        "pairs": n.sum(axis=0).tolist(),
        "forecasters": {name: forecaster_summary(s, tenths, name) for name in names},
        "base": {},
        "margins": {},
    }
    total = n.sum(axis=0)
    for c in CHANCES:
        loss = ratio(s[("base", "brier", c)].sum(axis=0), total)
        out["base"][c] = {"loss": loss.tolist(), "loss_bands": band_means(loss)}
    for a, b in pairs:
        found = {}
        for spec in SPECS + MARKET_SPECS:
            if loss_key(a, spec) not in s or loss_key(b, spec) not in s:
                continue
            measure = "loss" if b == "base" else MARK.get(spec, "loss")
            m = margin(s, a, b, spec, measure)
            t = np.array(m["t"], dtype=float)
            m["mark"] = np.where(t >= PROOF, 1, np.where(t <= -PROOF, -1, 0)).tolist()
            m["measure"] = measure
            found[spec] = m
        out["margins"][f"{a} over {b}"] = found
    return out


def verdict(karne: dict) -> dict:
    """The placebo's verdict on random walks: no direction measure may reach |t| PLACEBO_T in
    any band. For the tree and the ruler: each day's correlation with what came of the return,
    the direction, QQQ's move and QQQ's direction; the strongest 1%'s return after their cost,
    on the earning side. And the tree's margins over the ruler in the return's and the
    direction's correlation. For each lean of the direction study the record has (LEANS: the
    judge's, and step 1b's two): its correlation with the return, its strongest 1%, and its
    margin over the old direction. A t that is not a number has not reached.

    A loss is not asked: a forecast's own noise adds to its loss every day, so a noisier
    forecaster loses to a quieter one by a steady margin even where nothing can be known."""
    f, m = karne["forecasters"], karne["margins"]
    checks = []
    for name in ("tree", "ruler"):
        for spec in ("z", "up", "market_move", "market_up"):
            for band, found in zip(BANDS, f[name][spec]["corr_bands"], strict=True):
                checks.append(
                    (
                        f"{name}, {spec}, each day's correlation, {label(band)}",
                        found["t"],
                        2,
                    )
                )
        for band, found in zip(BANDS, f[name]["strongest"]["bands"], strict=True):
            checks.append(
                (f"{name}, the strongest 1% after cost, {label(band)}", found["t"], 1)
            )
    for spec in ("z", "up"):
        for band, found in zip(BANDS, m["tree over ruler"][spec]["bands"], strict=True):
            checks.append((f"tree over ruler, {spec}, {label(band)}", found["t"], 2))
    for lean in LEANS:
        if lean not in f:
            continue
        for band, found in zip(BANDS, f[lean]["z"]["corr_bands"], strict=True):
            checks.append(
                (f"{lean}, each day's correlation, {label(band)}", found["t"], 2)
            )
        for band, found in zip(BANDS, f[lean]["strongest"]["bands"], strict=True):
            checks.append(
                (f"{lean}, the strongest 1% after cost, {label(band)}", found["t"], 1)
            )
        for band, found in zip(
            BANDS, m[f"{lean} over old lean"]["z"]["bands"], strict=True
        ):
            checks.append((f"{lean} over old lean, {label(band)}", found["t"], 2))
    finite = [c for c in checks if c[1] is not None and math.isfinite(c[1])]
    reached = [c for c in finite if (abs(c[1]) if c[2] == 2 else c[1]) >= PLACEBO_T]
    largest = max(finite, key=lambda c: abs(c[1]), default=("none", math.nan, 2))
    return {
        "passed": not reached,
        "reached": [[c[0], c[1]] for c in reached],
        "largest": [largest[0], largest[1]],
        "checked": len(checks),
    }


def label(band) -> str:
    lo, hi = band
    return f"{lo}-{hi} min"


# --- the runs -------------------------------------------------------------------------------


def tables(data: Path, source: str, years, days: int | None = None):
    """tree_data.load's rows of `years`, their curve and costs; with `days`, only the first
    sessions of each year and of the check quarter. Whole days are kept, so each session's rows
    stay together."""
    net, curve, cost = tree_data.load(data, source, years)
    if days is None:
        return net, curve, cost
    keep = np.zeros(len(net["day"]), dtype=bool)
    for year in years:
        end = date(year + 1, 1, 1).toordinal()
        for start in [date(year, 1, 1)] + [CHECK_FROM] * (CHECK_FROM.year == year):
            inside = (net["day"] >= start.toordinal()) & (net["day"] < end)
            keep |= np.isin(net["day"], np.unique(net["day"][inside])[:days])
    return (
        {k: v[keep] for k, v in net.items()},
        {k: v[keep] for k, v in curve.items()},
        cost[keep],
    )


def years_of(day: np.ndarray) -> np.ndarray:
    """Each row's year, from its session's date as an ordinal."""
    days, where = np.unique(day, return_inverse=True)
    return np.array([date.fromordinal(int(d)).year for d in days], dtype=np.int64)[
        where
    ]


def feeds(learn_tables, judge_tables):
    """The learning and judged rows on the device, both standardised on the learning rows."""
    learn_net, learn_curve, learn_cost = learn_tables
    judge_net, judge_curve, judge_cost = judge_tables
    device = net_harness.device()
    mean, scale = net_harness.standardisation(learn_net, device)
    unit = tree_data.market_unit(learn_curve, np.arange(len(learn_curve["o"])))
    learn = tree_data.TreeRows(
        learn_net, learn_curve, mean, scale, learn_cost, unit, device
    )
    judge = tree_data.TreeRows(
        judge_net, judge_curve, mean, scale, judge_cost, unit, device
    )
    return learn, judge


def screened(
    learn_tables, judge_tables, epochs: int = EPOCHS, log=print
) -> tuple[dict, dict]:
    """The screen on rows already loaded: the ruler and the tree learned on the first, their
    karne on the second. Returns the record, and what was learned: the tree's parameters and
    the ruler's arrays."""
    checked_bands()
    gpu_peak(net_harness.device(), reset=True)
    timing, started = {}, time.time()
    learn, judge = feeds(learn_tables, judge_tables)
    timing["load"] = time.time() - started
    log(
        f"  {learn.count:,} learning rows and {judge.count:,} judged rows on {learn.device}"
    )
    arrays, choice, rows = learned_ruler(
        learn, years_of(learn_tables[0]["day"]), log, timing
    )
    ruler = Ruler(arrays, learn.device)
    base = {c: arrays[f"base_{c}"] for c in CHANCES}
    check = learn_tables[0]["day"] >= CHECK_FROM.toordinal()
    members, chosen_tree = learned_tree(learn, check, epochs, base, log, timing)
    calibrate = calibrated(scales_of(chosen_tree["scales"]), base, learn.device)
    alone = calibrated(scales_of(chosen_tree["one"]), base, learn.device)
    began = time.time()
    picked = sample(judge.count, SAMPLE)
    ensemble = cached(tree_forecaster(members, calibrate=calibrate))
    forecasters = {
        "tree": ensemble,
        "one tree": tree_forecaster(members[:1], calibrate=alone),
        "ruler": ruler.forecast,
    } | views_of(ensemble)
    judged_loss = {
        "tree": sample_losses(judge, picked, tree_logits(members, calibrate)),
        "one tree": sample_losses(judge, picked, tree_logits(members[:1], alone)),
        "ruler": sample_losses(judge, picked, as_logits(ruler.forecast)),
    }
    cut = {name: cuts(judge, picked, f) for name, f in forecasters.items()}
    timing["cuts"] = time.time() - began
    began = time.time()
    sums, tenths, _ = judged(judge, judge_tables[0]["day"], forecasters, cut, base, log)
    timing["karne"] = time.time() - began
    peaked = gpu_peak(learn.device)
    record = {
        "settings": settings(epochs),
        "rows": {
            "learning": learn.count,
            "judged": judge.count,
            "before": int((~check).sum()),
            "quarter": int(check.sum()),
        },
        "ruler": {
            "choice": choice,
            "rows": {k: v.tolist() for k, v in rows.items()},
            "low": arrays["low"].tolist(),
            "high": arrays["high"].tolist(),
        },
        "tree": chosen_tree,
        "judged_loss": judged_loss,
        "cuts": {
            name: {"strongest": c["strongest"].tolist()} for name, c in cut.items()
        },
        "karne": karne_of(
            sums,
            tenths,
            ["tree", "one tree", "ruler", *VIEWS],
            [
                ("tree", "ruler"),
                ("tree", "base"),
                ("ruler", "base"),
                ("tree", "one tree"),
                ("one tree", "ruler"),
                # the direction study: the judge against the old direction, the pair and
                # the ridge's return; the pair against the old direction
                ("lean", "old lean"),
                ("lean", "pair lean"),
                ("lean", "ruler"),
                ("pair lean", "old lean"),
                # step 1b: each head taught by the move's size against the old direction
                # and the ridge's return
                ("sized lean", "old lean"),
                ("soft lean", "old lean"),
                ("sized lean", "ruler"),
                ("soft lean", "ruler"),
            ],
        ),
        "timing": timing,
        "gpu_peak_gb": peaked,
    }
    return record, {
        "members": members,
        "arrays": arrays,
        "scales": scales_of(chosen_tree["scales"]),
    }


def gpu_peak(device, reset: bool = False) -> float | None:
    """The most memory taken on the GPU `device` since the last reset, in GB; None on the
    CPU."""
    import torch

    if device.type != "cuda":
        return None
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.max_memory_allocated(device) / 2**30


def settings(epochs: int) -> dict:
    return {
        "learn": list(LEARN_YEARS),
        "judge": JUDGE_YEAR,
        "seeds": list(SEEDS),
        "epochs": epochs,
        "check_from": CHECK_FROM.isoformat(),
        "chosen_by": list(CHOSEN_BY),
        "patience": PATIENCE,
        "ways": list(WAYS),
        "scales": [SCALES[0], SCALES[-1], len(SCALES)],
        "decay": DECAY,
        "bands": [list(b) for b in BANDS],
        "penalties": list(PENALTIES),
        "strongest": STRONGEST,
        "sample": SAMPLE,
    }


def blind_screened(learn_tables, judge_tables, kept: dict, log=print) -> dict:
    """The tree learned again without QQQ's moves, judged beside the screen's tree and ruler,
    `kept` as the screen learned them."""
    started = time.time()
    learn, judge = feeds(learn_tables, judge_tables)
    ruler = Ruler(kept["arrays"], learn.device)
    base = {c: kept["arrays"][f"base_{c}"] for c in CHANCES}
    check = learn_tables[0]["day"] >= CHECK_FROM.toordinal()
    members, chosen_tree = learned_tree(WithoutQQQ(learn), check, EPOCHS, base, log)
    picked = sample(judge.count, SAMPLE)
    forecasters = {
        "tree": tree_forecaster(
            kept["members"], calibrate=calibrated(kept["scales"], base, learn.device)
        ),
        "without QQQ": tree_forecaster(
            members,
            blind=True,
            calibrate=calibrated(scales_of(chosen_tree["scales"]), base, learn.device),
        ),
        "ruler": ruler.forecast,
    }
    cut = {name: cuts(judge, picked, f) for name, f in forecasters.items()}
    sums, tenths, _ = judged(judge, judge_tables[0]["day"], forecasters, cut, base, log)
    return {
        "settings": settings(EPOCHS),
        "tree": chosen_tree,
        "karne": karne_of(
            sums,
            tenths,
            list(forecasters),
            [("without QQQ", "tree"), ("without QQQ", "ruler"), ("tree", "ruler")],
        ),
        "timing": {"all": time.time() - started},
        "members": members,
    }


# --- what is kept between runs --------------------------------------------------------------


def fingerprint(folder: Path = HERE) -> dict:
    """Each file of CODE's SHA-256, or None for one not written yet."""
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if (folder / name).exists()
        else None
        for name in CODE
    }


def changed(record: dict, code: dict) -> list[str]:
    return [name for name in code if record.get("code", {}).get(name) != code[name]]


def latest(folder: Path, prefix: str) -> Path | None:
    found = sorted(folder.glob(f"{prefix}-*.json"))
    return found[-1] if found else None


def refusal(folder: Path, command: str, code: dict) -> str | None:
    """Why `command` may not run yet, or None. The screen waits for a placebo that passed on
    today's code; `without-qqq` for that and a screen on today's code, whose tree and ruler are
    kept."""
    placebo = folder / "placebo.json"
    if not placebo.exists():
        return "run the placebo first"
    record = json.loads(placebo.read_text())
    if not record["verdict"]["passed"]:
        return "the placebo failed; nothing runs on real prices until it passes"
    if changed(record, code):
        return (
            f"the placebo ran on other code ({', '.join(changed(record, code))} changed "
            "since); run the placebo again"
        )
    if command == "screen":
        return None
    last = latest(folder, "screen")
    if last is None:
        return "run the screen first"
    record = json.loads(last.read_text())
    if changed(record, code):
        return (
            f"the screen ran on other code ({', '.join(changed(record, code))} changed "
            "since); run the screen again"
        )
    ruler = folder / "ruler.npz"
    if not (folder / "tree.pt").exists() or not ruler.exists():
        return "the screen's tree and ruler are missing; run the screen again"
    with np.load(ruler) as stored:
        if str(stored["stamp"]) != record["run_utc"]:
            return "the ruler kept is not the latest screen's; run the screen again"
    return None


def keep(folder: Path, stamp: str, learned: dict) -> None:
    """The screen's tree, its members' weights in order, its chances' scales and the ruler,
    for `without-qqq`."""
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    members = [
        {k: v.detach().cpu() for k, v in params.items()}
        for params in learned["members"]
    ]
    torch.save(
        {"stamp": stamp, "members": members, "scales": learned["scales"]},
        folder / "tree.pt",
    )
    np.savez(folder / "ruler.npz", stamp=np.array(stamp), **learned["arrays"])


def kept(folder: Path, stamp: str, device) -> dict:
    """The tree, its chances' scales and the ruler the screen of `stamp` kept."""
    import torch

    found = torch.load(folder / "tree.pt", weights_only=True)
    if found["stamp"] != stamp:
        raise SystemExit(
            "the tree kept is not the latest screen's; run the screen again"
        )
    with np.load(folder / "ruler.npz") as stored:
        arrays = {k: stored[k] for k in stored.files if k != "stamp"}
    return {
        "members": [
            {k: v.to(device) for k, v in params.items()} for params in found["members"]
        ],
        "arrays": arrays,
        "scales": found["scales"],
    }


def write(folder: Path, name: str, record: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(net_harness.plain(record)))
    path = folder / "screen.html"
    path.write_text(page(folder))
    return path


def work_of(rows: dict, run: int, kept: int) -> dict:
    """What each step reads, when the tree learns `run` epochs on the rows before the quarter
    and keeps `kept`: some rows, or rows for some epochs, or a set number of rows; the fits
    are the same whatever the rows. The quarter is read in each of WAYS after each epoch."""
    return {
        "load": rows["learning"] + rows["judged"],
        "moments": rows["learning"],
        "fits": 1,
        "choice": rows["learning"],
        "range": min(RANGE_SAMPLE, rows["learning"]),
        "choose": rows["before"] * run,
        "check": rows["quarter"] * run * len(WAYS),
        "scales": rows["quarter"],
        "refit": rows["learning"] * kept,
        "cuts": min(SAMPLE, rows["judged"]),
        "karne": rows["judged"],
    }


def estimated(t: dict, smaller: dict, full: dict) -> float:
    """A full screen's seconds, from a smaller run's: each step's, by how much more it reads."""
    return sum(t[step] * full[step] / smaller[step] for step in t)


def estimates(t: dict, rows: dict, learned: dict, full: dict) -> tuple[float, float]:
    """A full screen's seconds from a smaller run's steps `t` on its `rows`, its tree having
    learned and kept the epochs `learned` says: if the first epoch is kept, so that PATIENCE
    more are learned, and if all EPOCHS are learned and kept."""
    smaller = work_of(rows, learned["run"], learned["epochs"])
    fewest = estimated(t, smaller, work_of(full, min(EPOCHS, 1 + PATIENCE), 1))
    return fewest, estimated(t, smaller, work_of(full, EPOCHS, EPOCHS))


def smoke(data: Path, log=print) -> dict:
    """Every step on the random walks' first SMOKE_DAYS sessions of each year and of the check
    quarter, one epoch, timed; and how long a full screen would take, from what each step
    reads: if the first epoch is kept, so that PATIENCE more are learned, and if all EPOCHS
    are learned and kept."""
    began = time.time()
    learn_tables = tables(data, "random", LEARN_YEARS, SMOKE_DAYS)
    judge_tables = tables(data, "random", (JUDGE_YEAR,), SMOKE_DAYS)
    read = time.time() - began  # the whole years are read, as in a full screen
    record, _ = screened(learn_tables, judge_tables, epochs=1, log=log)
    day = np.concatenate(
        [
            np.load(net_data.folder(data, "random") / f"{year}.npz")["day"]
            for year in LEARN_YEARS
        ]
    )
    quarter = int((day >= CHECK_FROM.toordinal()).sum())
    full = {
        "learning": len(day),
        "judged": net_data.manifest(data, "random")[str(JUDGE_YEAR)]["rows"],
        "before": len(day) - quarter,
        "quarter": quarter,
    }
    t, rows = record["timing"], record["rows"]
    fewest, most = (read + e for e in estimates(t, rows, record["tree"], full))
    finite = all(
        all(math.isfinite(x) for x in record["ruler"][side]) for side in ("low", "high")
    )
    log(
        f"smoke: {rows['learning']:,} learning rows ({rows['quarter']:,} in the check "
        f"quarter) and {rows['judged']:,} judged; read {read:.0f} s, "
        + ", ".join(f"{k} {v:.1f} s" for k, v in t.items())
        + f"; a full screen about {fewest / 60:.0f} min if one epoch is kept, "
        f"{most / 60:.0f} if all {EPOCHS} are; the ruler's range "
        + ("finite" if finite else "NOT finite")
        + (
            ""
            if record["gpu_peak_gb"] is None
            else f"; GPU peak {record['gpu_peak_gb']:.1f} GB"
        )
    )
    return record | {"estimate_s": [fewest, most]}


# --- the page -------------------------------------------------------------------------------

NAMES = {
    "z": "return (Getiri)",
    "up": "direction (Yön)",
    "size": "size (Büyüklük)",
    "worst": "worst moment (En kötü an)",
    "best": "best moment (En iyi an)",
    "range": "range (Aralık)",
    "market_move": "QQQ's move",
    "market_up": "QQQ's direction",
    "market_size": "QQQ's size",
    "market_worst": "QQQ's worst moment",
}
MEASURED = {"corr": "each day's correlation", "loss": "its loss"}

CHART_STYLE = """:root { --blue-strong: #256abf; --blue-weak: #86b6ef; --red-strong: #c93a3a;
  --red-weak: #ec8f8c; --even: #f0efec; --empty: #fcfcfb; --line: #2a78d6; --axis: #c3c2b7; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --blue-strong: #5598e7;
  --blue-weak: #184f95; --red-strong: #e66767; --red-weak: #8f3533; --even: #383835;
  --empty: #1a1a19; --line: #3987e5; --axis: #383835; } }
:root[data-theme="dark"] { --blue-strong: #5598e7; --blue-weak: #184f95; --red-strong: #e66767;
  --red-weak: #8f3533; --even: #383835; --empty: #1a1a19; --line: #3987e5; --axis: #383835; }
svg text { fill: var(--muted); font-size: 11px; }
.strip rect.cell:hover { stroke: var(--text); stroke-width: 1px; }
.key { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--secondary);
  margin: 6px 0 12px; }
.key span::before { content: ""; display: inline-block; width: 12px; height: 12px;
  border-radius: 3px; margin-right: 6px; vertical-align: -2px; background: var(--swatch); }
#tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--text);
  border: 1px solid var(--grid); border-radius: 6px; padding: 6px 8px; font-size: 12px;
  display: none; box-shadow: 0 2px 8px rgba(0,0,0,0.12); }
#tip b { font-size: 13px; }
details { margin: 8px 0; }"""

TIP_SCRIPT = """<div id=tip></div><script>
(() => {
  const tip = document.getElementById("tip");
  function show(event, lines) {
    tip.replaceChildren();
    lines.forEach((line, i) => {
      const row = document.createElement(i === 0 ? "b" : "div");
      row.textContent = line;
      tip.appendChild(row);
    });
    tip.style.display = "block";
    tip.style.left = Math.min(event.clientX + 12, window.innerWidth - 240) + "px";
    tip.style.top = event.clientY + 12 + "px";
  }
  document.querySelectorAll("[data-tip]").forEach((mark) => {
    const lines = mark.getAttribute("data-tip").split("|");
    mark.addEventListener("pointermove", (event) => show(event, lines));
    mark.addEventListener("pointerleave", () => { tip.style.display = "none"; });
    mark.addEventListener("focus", (event) => {
      const box = mark.getBoundingClientRect();
      show({clientX: box.right, clientY: box.bottom}, lines);
    });
    mark.addEventListener("blur", () => { tip.style.display = "none"; });
  });
})();
</script>"""


def signed(x, digits: int = 3) -> str:
    return net_harness.signed(x, digits)


def with_t(found: dict, digits: int = 4) -> str:
    return f"{signed(found['mean'], digits)} ({signed(found['t'], 1)})"


def x_of(h: float, width: float) -> float:
    """Where horizon h stands across a chart `width` wide: evenly in log h, as the tree sees
    horizons."""
    return width * math.log(h) / math.log(MOST + 0.5)


def strip_svg(margins: dict, specs, title: str, names: dict | None = None) -> str:
    """A row a specialist, a cell a horizon, coloured by the margin's t: blue where the first
    beats the second at a t of PROOF, red where it loses, grey between. Each row is named by
    `names`, NAMES unless given."""
    names = NAMES if names is None else names
    width, row, left = 760.0, 22, 190
    rows = [s for s in specs if s in margins]
    height = row * len(rows) + 28
    parts = [
        (
            f'<svg class=strip viewBox="0 0 {left + width + 10:.0f} {height}" width="100%" '
            f'role=img aria-label="{html.escape(title)}">'
        )
    ]
    for i, spec in enumerate(rows):
        m, y = margins[spec], i * row
        parts.append(
            f'<text x="{left - 8}" y="{y + 15}" text-anchor=end>{html.escape(names[spec])}</text>'
        )
        for j in range(MOST):
            h, t, mean = j + 1, m["t"][j], m["mean"][j]
            x0 = left + (x_of(h - 0.5, width) if h > 1 else 0.0)
            x1 = left + x_of(h + 0.5, width)
            if t is None or not math.isfinite(t):
                colour = "var(--empty)"
            elif t >= PLACEBO_T:
                colour = "var(--blue-strong)"
            elif t >= PROOF:
                colour = "var(--blue-weak)"
            elif t <= -PLACEBO_T:
                colour = "var(--red-strong)"
            elif t <= -PROOF:
                colour = "var(--red-weak)"
            else:
                colour = "var(--even)"
            tip = (
                f"KUTBIT-{h}, {names[spec]}|margin {signed(mean, 4)}, t {signed(t, 1)}"
            )
            parts.append(
                f'<rect class=cell x="{x0:.2f}" y="{y + 2}" width="{max(x1 - x0, 0.6):.2f}" '
                f'height="{row - 4}" fill="{colour}" data-tip="{html.escape(tip)}"/>'
            )
    for h in (1, 5, 15, 30, 60, 120, MOST):
        x = left + x_of(h, width) if h > 1 else left
        parts.append(
            f'<text x="{x:.1f}" y="{height - 6}" text-anchor=middle>{h}</text>'
        )
    parts.append("</svg>")
    key = (
        "<div class=key>"
        "<span style='--swatch: var(--blue-strong)'>ahead, t ≥ 3</span>"
        "<span style='--swatch: var(--blue-weak)'>ahead, t ≥ 2</span>"
        "<span style='--swatch: var(--even)'>neither, |t| &lt; 2</span>"
        "<span style='--swatch: var(--red-weak)'>behind, t ≤ −2</span>"
        "<span style='--swatch: var(--red-strong)'>behind, t ≤ −3</span>"
        "</div>"
    )
    return "".join(parts) + key


def curve_svg(
    lines: dict[str, list[float]],
    level: float | None = None,
    kept: tuple[int, str] | None = None,
    what: str = "the tree's loss",
) -> str:
    """A loss after each epoch, a line for each of `lines`, the first solid and the others
    dashed, each named at its end; a level beside them, if given; and the epoch kept, on its
    line, if given, marked."""
    lines = {name: totals for name, totals in lines.items() if totals}
    if not lines:
        return ""
    level = math.nan if level is None else level
    values = [v for totals in lines.values() for v in totals]
    values += [level] if math.isfinite(level) else []
    low, high = min(values), max(values)
    pad = (high - low) * 0.1 or 1e-6
    low, high = low - pad, high + pad
    width, height, left, bottom, right = 600.0, 180.0, 64, 24, 120
    epochs = max(len(totals) for totals in lines.values())

    def x(i):
        return left + (width - left - right) * (i / max(epochs - 1, 1))

    def y(v):
        return 8 + (height - bottom - 8) * (1 - (v - low) / (high - low))

    parts = [
        (
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" width="100%" role=img '
            f'aria-label="{html.escape(what)} by epoch">'
        ),
        (
            f'<line x1="{left}" x2="{width - right}" y1="{height - bottom}" '
            f'y2="{height - bottom}" stroke="var(--axis)" stroke-width=1 />'
        ),
    ]
    for v in (low + pad, high - pad):
        parts.append(
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor=end>{v:.4f}</text>'
        )
    if math.isfinite(level):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(level):.1f}" '
            f'y2="{y(level):.1f}" stroke="var(--muted)" stroke-width=1 />'
            f'<text x="{width - right + 6}" y="{y(level) + 4:.1f}">the ruler</text>'
        )
    for i in range(epochs):
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 6}" text-anchor=middle>{i + 1}</text>'
        )
    for n, (name, totals) in enumerate(lines.items()):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(totals))
        dashes = "" if n == 0 else " stroke-dasharray='6 4'"
        parts.append(
            f'<polyline points="{points}" fill=none stroke="var(--line)" stroke-width=2 '
            f"stroke-linejoin=round stroke-linecap=round{dashes} />"
            f'<text x="{x(len(totals) - 1) + 8:.1f}" y="{y(totals[-1]) + 4:.1f}">'
            f"{html.escape(name)}</text>"
        )
        for i, v in enumerate(totals):
            tip = f"epoch {i + 1}, {name}|{what} {v:.5f}" + (
                f"|the ruler's {level:.5f}" if math.isfinite(level) else ""
            )
            if kept == (i + 1, name):
                tip += "|kept"
                parts.append(
                    f'<text x="{x(i):.1f}" y="{y(v) - 10:.1f}" text-anchor=middle>kept</text>'
                )
            parts.append(
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r=4 fill="var(--line)" '
                f'stroke="var(--surface)" stroke-width=2 tabindex=0 '
                f'data-tip="{html.escape(tip)}"/>'
            )
    parts.append("</svg>")
    return "".join(parts)


# how the page names each way of the tree's weights
WAY_NAMES = {"last": "as they stand", "average": "their average"}


def check_lines(found: dict) -> tuple[dict, tuple[int, str]]:
    """The KUTBITs' loss on the quarter after each epoch, a line for each way of the weights,
    and the epoch and line kept; from a record of before the average, one line."""
    check = found["check"]

    # a record from before rise and fall has fewer parts
    def total(parts: dict) -> float:
        return sum(parts[p] for p in CHOSEN_BY if p in parts)

    if check and "last" in check[0]:
        lines = {WAY_NAMES[way]: [total(e[way]) for e in check] for way in WAYS}
        return lines, (found["epochs"], WAY_NAMES[found["way"]])
    lines = {WAY_NAMES["last"]: [total(e) for e in check]}
    return lines, (found["epochs"], WAY_NAMES["last"])


# the direction study's comparisons, as the page names them: step 1's
VIEW_PAIRS = {
    "lean over old lean": "the judge against the old direction",
    "lean over pair lean": "the judge against rise and fall without it",
    "pair lean over old lean": "rise and fall against the old direction",
    "lean over ruler": "the judge against the ridge's return",
}
VIEW_NAMES = {
    "lean": "the judge's lean",
    "pair lean": "rise − fall",
    "old lean": "the old direction",
    "tree": "the return specialist",
    "ruler": "the ridge's return",
}
# and step 1b's
STEP1B_PAIRS = {
    "sized lean over old lean": "weighed by the move's size, against the old direction",
    "soft lean over old lean": "the soft label, against the old direction",
    "sized lean over ruler": "weighed by the move's size, against the ridge's return",
    "soft lean over ruler": "the soft label, against the ridge's return",
}
STEP1B_NAMES = {
    "sized lean": "weighed by the move's size",
    "soft lean": "the soft label Φ(z)",
    "old lean": "the old direction",
    "tree": "the return specialist",
    "ruler": "the ridge's return",
}


def views_table(
    karne: dict, pairs: dict | None = None, names: dict | None = None
) -> str:
    """The direction study's views: each pair's margin in each band, with how many horizons it
    is ahead at, neither and behind; then each view's correlation with the return, day by
    day. Step 1's pairs and views unless given others."""
    head = ["", "ahead", "neither", "behind", *(label(b) for b in BANDS)]
    rows = []
    for key, name in (VIEW_PAIRS if pairs is None else pairs).items():
        m = karne["margins"][key]["z"]
        rows.append([name, *counted(m), *(with_t(b) for b in m["bands"])])
    for key, name in (VIEW_NAMES if names is None else names).items():
        bands = karne["forecasters"][key]["z"]["corr_bands"]
        rows.append([f"{name}: its correlation", "", "", "", *map(with_t, bands)])
    return costs.table_html(head, rows, numeric_from=1)


PARTS = NAMES | {"low": "range, its 10%", "high": "range, its 90%"}


def judged_loss_table(found: dict) -> str:
    """Each part of tree.loss on the judged sample: the tree kept's, the ruler's, and how far
    apart, as a share of the ruler's."""
    head = ["part of the loss", "the tree", "the ruler", "the tree against the ruler"]
    rows = []
    for part, mine in found["tree"].items():
        theirs = found["ruler"].get(part, math.nan)
        rows.append(
            [
                PARTS.get(part, part),
                f"{mine:.5f}",
                f"{theirs:.5f}",
                f"{100 * (mine / theirs - 1):+.2f}%".replace("-", "−"),
            ]
        )
    return costs.table_html(head, rows)


def karne_table(margins: dict, specs) -> str:
    head = ["specialist", "measured by", "ahead", "neither", "behind"]
    head += [label(b) for b in BANDS]
    rows = []
    for spec in specs:
        if spec not in margins:
            continue
        m = margins[spec]
        rows.append(
            [
                NAMES[spec],
                MEASURED[m["measure"]],
                *counted(m),
                *(with_t(band) for band in m["bands"]),
            ]
        )
    return costs.table_html(head, rows, numeric_from=2)


def counted(m: dict) -> list[str]:
    """How many horizons a margin is ahead at, neither and behind, of those it was measured
    at."""
    marks = [
        x
        for x, t in zip(m["mark"], m["t"], strict=True)
        if t is not None and math.isfinite(t)
    ]
    return [str(marks.count(1)), str(marks.count(0)), str(marks.count(-1))]


def measures_table(karne: dict, names: list[str]) -> str:
    """Each forecaster's measure of each specialist, in each band."""
    head = ["specialist", "forecaster", *(label(b) for b in BANDS)]
    rows = []
    f = karne["forecasters"]
    for spec in SPECS + MARKET_SPECS:
        for name in names:
            mine = f[name].get(spec)
            if mine is None:
                continue
            if spec in VALUES:
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: each day's corr.",
                        *(with_t(b) for b in mine["corr_bands"]),
                    ]
                )
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: square error",
                        *(f"{v:.4f}" for v in mine["loss_bands"]),
                    ]
                )
            elif spec in CHANCES:
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: each day's corr.",
                        *(with_t(b) for b in mine["corr_bands"]),
                    ]
                )
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: Brier",
                        *(f"{v:.5f}" for v in mine["loss_bands"]),
                    ]
                )
            else:
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: pinball",
                        *(f"{v:.4f}" for v in mine["loss_bands"]),
                    ]
                )
                rows.append(
                    [
                        NAMES[spec],
                        f"{name}: below / above",
                        *(
                            f"{lo:.1%} / {hi:.1%}"
                            for lo, hi in zip(
                                mine["below_bands"], mine["above_bands"], strict=True
                            )
                        ),
                    ]
                )
        if spec in CHANCES and spec in karne["base"]:
            rows.append(
                [
                    NAMES[spec],
                    "rate of up: Brier",
                    *(f"{v:.5f}" for v in karne["base"][spec]["loss_bands"]),
                ]
            )
    return costs.table_html(head, rows, numeric_from=2)


def strongest_table(karne: dict, names: list[str]) -> str:
    head = ["forecaster", *(label(b) for b in BANDS)]
    rows = []
    for name in names:
        bands = karne["forecasters"][name]["strongest"]["bands"]
        rows.append(
            [
                name,
                *(
                    f"{signed(b['net'], 2)} bps ({signed(b['t'], 1)}), {b['signals_a_day']:.0f}/day"
                    for b in bands
                ),
            ]
        )
    return costs.table_html(head, rows)


def tenths_table(karne: dict, name: str, c: str) -> str:
    found = karne["forecasters"][name].get(c, {}).get("tenths")
    if not found:
        return ""
    head = ["band", *(f"tenth {i + 1}" for i in range(TENTHS)), "largest gap"]
    rows = []
    for band, t in zip(BANDS, found, strict=True):
        cells = [
            "—" if not math.isfinite(ch) else f"{ch:.3f} → {came:.3f}"
            for ch, came in zip(t["chance"], t["came"], strict=True)
        ]
        rows.append(
            [label(band), *cells, f"{t['gap']:.3f}" if math.isfinite(t["gap"]) else "—"]
        )
    return costs.table_html(head, rows)


def scales_table(scales: dict) -> str:
    """Each chance's scale in each band, and the check quarter's cross-entropy a pair at the
    rate of up, at the tree's own chances and scaled."""

    def fixed(v: float) -> str:
        return f"{v:.5f}" if math.isfinite(v) else "—"

    head = ["", *(label(b) for b in BANDS)]
    rows = []
    for c, found in scales.items():
        rows += [
            [f"{NAMES[c]}: its scale", *(f"{s:.2f}" for s in found["scale"])],
            [
                "the quarter's loss at the rate of up",
                *(fixed(v) for v in found["rate"]),
            ],
            ["at the tree's own chances", *(fixed(v) for v in found["tree"])],
            ["scaled", *(fixed(v) for v in found["loss"])],
        ]
    return costs.table_html(head, rows)


def horizon_table(margins: dict, specs) -> str:
    """Every horizon's margins and t, the strip as a table."""
    present = [s for s in specs if s in margins]
    head = ["horizon", *(NAMES[s] for s in present)]
    rows = [
        [
            str(h),
            *(
                f"{signed(margins[s]['mean'][h - 1], 4)} ({signed(margins[s]['t'][h - 1], 1)})"
                for s in present
            ),
        ]
        for h in horizons()
    ]
    return (
        "<details><summary>Every horizon, as a table</summary>"
        + costs.table_html(head, rows)
        + "</details>"
    )


def choice_table(choice: dict) -> str:
    head = ["ridge", *(label(b) for b in BANDS)]
    rows = [
        [NAMES[name], *(f"{kept['penalty']:g}" for kept in bands)]
        for kind in choice.values()
        for name, bands in kind.items()
    ]
    return costs.table_html(head, rows)


def screen_section(record: dict, title: str) -> list[str]:
    k = record["karne"]
    margins = k["margins"]["tree over ruler"]
    days = k["days"]
    settings_ = record["settings"]
    seeds = settings_.get("seeds", [settings_.get("seed")])
    seeded = (
        f"Seed {seeds[0]}"
        if len(seeds) == 1
        else f"An ensemble of {len(seeds)} seeds ({', '.join(map(str, seeds))})"
    )
    names = [n for n in ("tree", "one tree", "ruler") if n in k["forecasters"]]
    study = []
    if "lean over old lean" in k["margins"]:  # the direction study, step 1
        study = [
            "<h3>The direction study, step 1: the judge's lean against the old direction</h3>",
            (
                "<p class=note>Three views of the tree's direction, each judged as a return "
                "forecast, by each day's correlation with the return: the judge's lean, "
                "P(up) − P(down) beyond the round trip; the rise and fall specialists' "
                "P(rise) − P(fall), before the judge; and the old direction specialist's "
                f"2·P(up) − 1. A margin counts where it reaches a t of {PROOF:g}.</p>"
            ),
            strip_svg(
                {"z": k["margins"]["lean over old lean"]["z"]},
                ("z",),
                "the judge's lean against the old direction",
            ),
            views_table(k),
            "<p class=note>Their strongest 1%, after their own cost:</p>",
            strongest_table(k, [*STEP1, "tree", "ruler"]),
        ]
    if "sized lean over old lean" in k["margins"]:  # the direction study, step 1b
        study += [
            "<h3>The direction study, step 1b: the old direction taught by the move's size</h3>",
            (
                "<p class=note>Two heads learn the old label, up, by the move's size: one "
                "weighs each pair's cross-entropy by |z|, so its lean, 2·P − 1, tends to "
                "E[z] / E|z|; the other learns the soft label Φ(z), the chance that the drift "
                "was up given the move. Each lean is judged as a return forecast against the "
                "old direction's 2·P(up) − 1, by each day's correlation with the return. A "
                f"margin counts where it reaches a t of {PROOF:g}.</p>"
            ),
            strip_svg(
                {
                    "sized": k["margins"]["sized lean over old lean"]["z"],
                    "soft": k["margins"]["soft lean over old lean"]["z"],
                },
                ("sized", "soft"),
                "step 1b's leans against the old direction",
                {"sized": "weighed by the move's size", "soft": "the soft label Φ(z)"},
            ),
            views_table(k, STEP1B_PAIRS, STEP1B_NAMES),
            "<p class=note>Their strongest 1%, after their own cost:</p>",
            strongest_table(k, [*STEP1B, "old lean", "tree", "ruler"]),
        ]
    alone = []
    if "tree over one tree" in k["margins"]:  # what the seeds add
        alone = [
            "<h3>What the seeds add: the ensemble against one tree, its first seed alone</h3>",
            (
                "<p class=note>Blue where the ensemble's margin over one tree, day by day, "
                f"reaches a t of {PROOF:g}. One tree learned the same epochs in the same way, "
                "and its scales were chosen on the quarter for it alone.</p>"
            ),
            strip_svg(
                k["margins"]["tree over one tree"],
                SPECS,
                "the ensemble against one tree",
            ),
            karne_table(k["margins"]["tree over one tree"], SPECS),
            "<p class=note>One tree against the ruler:</p>",
            karne_table(k["margins"]["one tree over ruler"], SPECS),
        ]
    if "tree" in record:  # its epochs chosen on the learning years' last quarter
        kept = record["tree"]["epochs"]
        way = WAY_NAMES[record["tree"].get("way", "last")]
        epochs = (
            f"at most {settings_['epochs']} epochs, {kept} kept on the learning years' "
            f"last quarter, from {settings_['check_from']}, the weights {way}"
        )
        lines, marked = check_lines(record["tree"])
        learning = [
            (
                "<h3>The tree's epochs, chosen on the learning years' last quarter: "
                f"{kept} kept, the weights {way}</h3>"
            ),
            (
                (
                    "<p class=note>The horizon KUTBITs' loss on the quarter after each epoch "
                    "of learning on the rows before it: with the weights as they stood "
                    "(solid) and with their average over the steps so far (dashed). Learning "
                    "stopped once the quarter went "
                    f"{settings_.get('patience', PATIENCE)} epochs without a new least. "
                )
                if "way" in record["tree"]
                else (
                    "<p class=note>The horizon KUTBITs' loss on the quarter after each epoch "
                    "of learning on the rows before it. "
                )
            )
            + (
                "The tree then learned again on all the learning rows for the epochs kept; "
                "the judged days were not looked at.</p>"
            ),
            curve_svg(lines, None, marked, "the KUTBITs' loss on the quarter"),
            "<h3>The judged days' loss, part by part: the tree kept against the ruler</h3>",
            judged_loss_table(record["judged_loss"]),
        ]
        scaled = []
        if "scales" in record["tree"]:  # its chances scaled on the quarter
            scaled = [
                "<h3>The chances' scales, chosen on the learning years' last quarter</h3>",
                (
                    "<p class=note>Each chance's logit l becomes b + s·(l − b), b the logit of "
                    "the learning rows' rate of up at its horizon: a scale s below 1 pulls the "
                    "tree's chances toward that rate. It was chosen in each band on the quarter "
                    "by the tree as it stood after the epochs kept, before it had seen the "
                    "quarter. Beneath it, the quarter's cross-entropy a pair.</p>"
                ),
                scales_table(record["tree"]["scales"]),
            ]
    else:  # a record from before the check quarter, its curve on the judged days
        scaled = []
        epochs = f"{settings_['epochs']} epochs"
        learning = [
            "<h3>The tree's learning: its loss on a sample of the judged days</h3>",
            curve_svg(
                {"the tree's loss": [sum(e.values()) for e in record["curve"]]},
                sum(record["ruler_loss"].values())
                if record.get("ruler_loss")
                else None,
            ),
        ]
    out = [
        f"<h2>{html.escape(title)}</h2>",
        (
            f"<p class=note>Learned on {record['settings']['learn'][0]}-"
            f"{record['settings']['learn'][-1]}, judged on {record['settings']['judge']}: "
            f"{record['rows']['judged']:,} rows on {days} days. {seeded}, "
            f"{epochs}, decay {settings_['decay']:g}. "
            "A t is in brackets; a specialist is ahead of its ruler where its margin, day by "
            f"day, reaches a t of {PROOF:g}.</p>"
        ),
        "<h3>The karne: each horizon KUTBIT against its ruler</h3>",
        strip_svg(margins, SPECS, "the tree's specialists against their rulers"),
        karne_table(margins, SPECS),
        horizon_table(margins, SPECS),
        *study,
        *alone,
        "<h3>Does it pay? The strongest 1% of the return's forecasts, after their own cost</h3>",
        strongest_table(k, names),
        *scaled,
        "<h3>The direction's chances: in each tenth, the chance said → how often up came</h3>",
        tenths_table(k, "tree", "up"),
        "<p class=note>The ruler's:</p>",
        tenths_table(k, "ruler", "up"),
        "<h3>Every measure, band by band</h3>",
        measures_table(k, names),
        "<h3>The market expert against its rulers (information only)</h3>",
        strip_svg(margins, MARKET_SPECS, "the market expert against its rulers"),
        karne_table(margins, MARKET_SPECS),
        *learning,
        "<h3>The ruler's penalties, chosen on the second learning year</h3>",
        choice_table(record["ruler"]["choice"]),
    ]
    return out


def blind_section(record: dict, title: str) -> list[str]:
    margins = record["karne"]["margins"]["without QQQ over tree"]
    return [
        f"<h2>{html.escape(title)}</h2>",
        (
            "<p class=note>The same tree learned again, its eye without QQQ's moves, against "
            "the screen's tree on the same days: blue where the tree without QQQ is ahead.</p>"
        ),
        (
            (
                "<p class=note>Its epochs chosen the same way: "
                f"{record['tree']['epochs']} kept, the weights "
                f"{WAY_NAMES[record['tree'].get('way', 'last')]}.</p>"
            )
            if "tree" in record
            else ""
        ),
        strip_svg(margins, SPECS, "the tree without QQQ against the tree"),
        karne_table(margins, SPECS),
        "<p class=note>Against the ruler:</p>",
        karne_table(record["karne"]["margins"]["without QQQ over ruler"], SPECS),
        strongest_table(record["karne"], ["without QQQ", "tree", "ruler"]),
    ]


def placebo_section(record: dict) -> list[str]:
    v = record["verdict"]
    if v["passed"]:
        said = (
            f"The placebo passed: of {v['checked']} direction measures on the random walks, "
            f"none reached |t| {PLACEBO_T:g}. The largest: {v['largest'][0]}, "
            f"t {signed(v['largest'][1], 2)}."
        )
    else:
        said = (
            "The placebo failed, so the harness is wrong and nothing runs on real prices: "
            + "; ".join(f"{name} (t {signed(t, 2)})" for name, t in v["reached"])
        )
    return [
        f"<h2>The placebo, on random walks, {html.escape(record['run_utc'])} UTC</h2>",
        f"<p class=verdict>{html.escape(said)}</p>",
        karne_table(
            record["karne"]["margins"]["tree over ruler"], SPECS + MARKET_SPECS
        ),
        strongest_table(record["karne"], ["tree", "ruler"]),
    ]


def page(folder: Path) -> str:
    """The page of the latest screen, the latest tree without QQQ, the placebo, and the list of
    every screen run."""
    sections = [
        "<h1>The KUTBIT tree: the screen</h1>",
        (
            "<p class=note>Step 2c. Every horizon KUTBIT, 1 to 389 minutes ahead, judged on days "
            "it never saw against a ruler of its own: a ridge for its horizon and target, on the "
            "same rows and inputs.</p>"
        ),
    ]
    screens = sorted(folder.glob("screen-*.json"))
    if screens:
        record = json.loads(screens[-1].read_text())
        sections += screen_section(record, f"The screen of {record['run_utc']} UTC")
    blind = latest(folder, "without-qqq")
    if blind is not None:
        record = json.loads(blind.read_text())
        sections += blind_section(record, f"Without QQQ, {record['run_utc']} UTC")
    if (folder / "placebo.json").exists():
        sections += placebo_section(json.loads((folder / "placebo.json").read_text()))
    if len(screens) > 1:
        sections.append(
            "<h2>Every screen run, so each look at 2018 stays on the record</h2>"
        )
        sections.append(
            "<ul>"
            + "".join(f"<li>{html.escape(p.stem)}</li>" for p in screens)
            + "</ul>"
        )
    return (
        "<!doctype html>\n<html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width, initial-scale=1">'
        f"<title>KUTBIT screen</title><style>{costs.STYLE}\n{CHART_STYLE}</style></head>"
        "<body><main>" + "".join(sections) + "</main>" + TIP_SCRIPT + "</body></html>\n"
    )


# --- the commands ---------------------------------------------------------------------------


def main(argv: list[str]) -> None:
    commands = ("smoke", "placebo", "screen", "without-qqq")
    if not argv or argv[0] not in commands:
        raise SystemExit("usage: screen.py smoke|placebo|screen|without-qqq [DATA]")
    data = Path(argv[1]) if len(argv) > 1 else DATA
    folder = data / "kutbit" / "screen"
    code = fingerprint()  # of the code just loaded
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    started = time.time()
    if argv[0] == "smoke":
        smoke(data)
        return
    if argv[0] == "placebo":
        learn = tables(data, "random", LEARN_YEARS)
        judge = tables(data, "random", (JUDGE_YEAR,))
        record, _ = screened(learn, judge)
        record |= {"run_utc": stamp, "code": code, "verdict": verdict(record["karne"])}
        record["seconds"] = time.time() - started
        path = write(folder, "placebo", record)
        said = "passes" if record["verdict"]["passed"] else "FAILS"
        print(f"placebo: {said} ({record['seconds']:.0f} s); {path}")
        return
    why = refusal(folder, argv[0], code)
    if why:
        raise SystemExit(why)
    name = f"{argv[0]}-{stamp.replace(' ', '-').replace(':', '')}"
    learn = tables(data, "real", LEARN_YEARS)
    judge = tables(data, "real", (JUDGE_YEAR,))
    if argv[0] == "screen":
        record, learned = screened(learn, judge)
        keep(folder, stamp, learned)
    else:
        screen = json.loads(latest(folder, "screen").read_text())
        record = blind_screened(
            learn, judge, kept(folder, screen["run_utc"], net_harness.device())
        )
        record.pop("members")
    record |= {"run_utc": stamp, "code": code, "seconds": time.time() - started}
    path = write(folder, name, record)
    print(f"{argv[0]}: done ({record['seconds']:.0f} s); {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
