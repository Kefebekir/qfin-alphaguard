"""The initiative, enter or wait: step 4 in TECHNIQUES.md, 26 December 2026.

The tree's specialists say which way a stock will go, how far, and how bad the way there may
get. This part decides whether that is worth a trade. INITIATIVE_GUIDE.md explains it step by
step. For each row and horizon there is one reckoning, in the horizon's usual moves:

    value = (trust × promise − cost) / risk

- `promise` is the move the tree expects: the direction's lean times the size. The `sized` head
  learned with each pair weighed by its move, so its lean, 2·P − 1, is E[z] / E|z|, and times
  the size specialist's E|z| it is E[z] itself.
- `trust` is how much of the promise to believe.
- `cost` is the round trip on that day (day_costs.py), over the horizon's usual move.
- `risk` is the worst moment expected on the way, for the side taken. A trade is sized so that
  this moment costs the same in every trade, so a value is a gain for one unit of risk.

Above zero it enters, on the promise's side; otherwise it waits. Three rules make this
reckoning, and differ in their trust alone:

- `word` takes the tree at its word: a trust of one.
- `simple` learns one number for each band: how much of its promise the tree keeps.
- `arbiter` is Efe's: simple's trust, raised or lowered by the situation (KNOBS). It never sees
  a price's direction, so it cannot forecast on its own account; it can only say when the
  tree is worth more. Where the days do not agree on a knob, the knob stays near zero, so
  without evidence the arbiter is the simple rule.

The two that learn do so by least squares of z on the promise, on days whose tree had not
learned them (crossfit.py).
"""

import math

import curve_data
import numpy as np
import screen
import tree_data

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS

# --- step 1: the constants ------------------------------------------------------------------

RULES = ("word", "simple", "arbiter")
# the horizons looked at: every one of the first hour, then fewer, since neighbours far ahead
# are nearly the same
HORIZONS = (*range(1, 61), *range(65, 121, 5), *range(135, curve_data.MOST + 1, 15))
# what the arbiter sees of a row, and of a row at a horizon
ROW_KNOBS = ("storm", "wild", "clock", "news", "fund", "dear")
PAIR_KNOBS = ("strength", "agree", "chorus")
KNOBS = ROW_KNOBS + PAIR_KNOBS
CLIP = 3.0  # a situation further than this from the usual counts as this far
# how much one usual swing of a knob may change the trust, before the days have spoken: half
SWING = 0.5
LEAST_RISK = 0.2  # usual moves: no trade is sized as if its way were calmer
LEAST_PROMISE = 1e-3  # usual moves: a smaller promise's strength counts as this
LEAST_DAYS = 60  # with fewer days to learn from, the arbiter stays the simple rule


def band_of(horizons=HORIZONS) -> np.ndarray:
    """The place in screen.BANDS of each horizon's band."""
    ends = [hi for _, hi in screen.BANDS]
    return np.searchsorted(ends, np.asarray(horizons))


# --- step 2: what the arbiter sees of a row -------------------------------------------------


def situation(table: dict, cost: np.ndarray) -> np.ndarray:
    """Each row's ROW_KNOBS, [rows, 6], none of them with a side:
    - `storm`: log of the VIX's last close before the session;
    - `wild`: log of the instrument's typical move so far today, in usual moves;
    - `clock`: log of one plus the minutes since the open;
    - `news`: log of one plus the headlines since the previous close;
    - `fund`: 1 for an ETF;
    - `dear`: log of its round trip today in bps, `cost`.
    `table` is net_data.load's: a session's rows stay together, from its first minute on."""
    scalars, minute = table["scalars"], table["minute"].astype(np.int64)

    def scalar(name: str) -> np.ndarray:
        return scalars[:, SCALARS.index(name)].astype(np.float64)

    headlines = np.expm1(
        table["channels"][:, CHANNELS.index("news")].astype(np.float64)
    )
    so_far = np.concatenate([[0.0], np.cumsum(headlines)])
    rows = np.arange(len(minute))
    today = so_far[rows + 1] - so_far[rows - minute]
    return np.stack(
        [
            scalar("vix"),
            scalar("day_vol"),
            np.log1p(minute),
            np.log1p(today + np.expm1(scalar("news_before"))),
            scalar("etf"),
            np.log(np.asarray(cost, dtype=np.float64)),
        ],
        axis=1,
    )


# --- step 3: what the tree says -------------------------------------------------------------


def opinion(members: list[dict], x, horizons=HORIZONS) -> dict:
    """What an ensemble of trees says of the standardised inputs `x` at each horizon, [rows,
    horizons] each, in float64:
    - `promise`: the move it expects, in usual moves, up above zero;
    - `risk`: the worst moment expected on the way for the promise's side, at least LEAST_RISK:
      for a long position the `worst` specialist's, turned over; for a short one the `best`'s;
    and the PAIR_KNOBS:
    - `strength`: log of the promise's size;
    - `agree`: the lean over itself plus the spread of the members' own leans: near one where
      the five trees say the same, a half where they differ by as much as they say;
    - `chorus`: how far the other three voices, the return, the old direction and the rise and
      fall pair, take the same side: 1 for all of them, −1 for none.
    The members are averaged as screen.forward_of averages them."""
    import torch
    import tree

    total, leans = None, []
    with torch.no_grad():
        for params in members:
            out = tree.forward(params, x, horizons)
            leans.append(2 * torch.sigmoid(out["sized"].double()) - 1)
            total = out if total is None else {k: total[k] + v for k, v in out.items()}
    mean = {k: (v / len(members)).double() for k, v in total.items()}
    lean = 2 * torch.sigmoid(mean["sized"]) - 1
    promise = lean * mean["size"]
    side = torch.sign(promise)
    apart = torch.stack(leans).std(dim=0, correction=0)
    voices = (mean["z"], mean["up"], mean["rise"] - mean["fall"])
    return {
        "promise": promise,
        "risk": torch.where(promise > 0, -mean["worst"], mean["best"]).clamp(
            min=LEAST_RISK
        ),
        "strength": promise.abs().clamp(min=LEAST_PROMISE).log(),
        "agree": lean.abs() / (lean.abs() + apart).clamp(min=1e-12),
        "chorus": sum(torch.sign(voice) * side for voice in voices) / len(voices),
    }


def outcomes(feed, index, horizons=HORIZONS) -> dict:
    """What came of the rows `index` of a tree_data.TreeRows at each horizon, [rows, horizons]:
    `apart`, the hedged move as a fraction; `usual`, the usual move of the minutes held, known
    before the entry; `z`, the first over the second, clipped as the tree's target is; and
    `awake`, whether the session reaches the horizon."""
    import torch

    h = torch.as_tensor(tuple(horizons), device=feed.device)[None, :]
    p, left = feed.prices, feed.left[index][:, None]
    exit_row = index[:, None] + torch.minimum(h - 1, left)
    own = p["c"][exit_row] / p["o"][index][:, None] - 1
    market = p["qc"][exit_row] / p["qo"][index][:, None] - 1
    apart = own - p["beta"][index][:, None] * market
    usual = tree_data.root(p["b"][exit_row] - p["a"][index][:, None])
    return {
        "apart": apart,
        "usual": usual,
        "z": torch.clamp(apart / usual, -tree_data.CLIP, tree_data.CLIP),
        "awake": h - 1 <= left,
    }


# --- step 4: the knobs, turned --------------------------------------------------------------


def raw_knobs(rows, said: dict):
    """The KNOBS as they come, [rows, horizons, 9]: `rows` are the rows' ROW_KNOBS, a tensor,
    and `said` is opinion's."""
    import torch

    wide = said["promise"].shape[1]
    pairs = torch.stack([said[name] for name in PAIR_KNOBS], dim=2)
    return torch.cat([rows[:, None, :].expand(-1, wide, -1), pairs], dim=2)


def turned(raw, usual: dict, horizons=HORIZONS):
    """The knobs as the trust reads them, [rows, horizons, 10]: a one, then each knob's
    distance from its usual value in its band, in its usual swings there, at most CLIP either
    way. `usual` holds the `mean` and the `swing` of each knob in each band, [bands, 9]."""
    import torch

    band = band_of(horizons)

    def on(values):
        return torch.as_tensor(np.asarray(values)[band], device=raw.device)

    apart = (raw - on(usual["mean"])) / on(usual["swing"])
    ones = torch.ones_like(apart[:, :, :1])
    return torch.cat([ones, apart.clamp(-CLIP, CLIP)], dim=2)


# --- step 5: the reckoning ------------------------------------------------------------------


def trust(weights: np.ndarray, dials, horizons=HORIZONS):
    """How much of each promise to believe, [rows, horizons]: a rule's `weights` in the
    horizon's band, [bands, 10], times the turned knobs, added up."""
    import torch

    each = torch.as_tensor(np.asarray(weights)[band_of(horizons)], device=dials.device)
    return (dials * each).sum(dim=2)


def value(believed, said: dict, usual, cost):
    """What entering is worth for one unit of risk, [rows, horizons]: the promise as far as it
    is `believed`, less the round trip in usual moves, over the risk. `usual` is a fraction
    and `cost`, each row's round trip, in bps."""
    paid = cost[:, None] / (usual * 1e4)
    return (believed * said["promise"].abs() - paid) / said["risk"]


def gains(said: dict, came: dict, cost) -> dict:
    """What a trade on the promise's side brought and paid, [rows, horizons] each: `gross` and
    `paid` for one unit of risk, `gross_bps` and `paid_bps` for the same dollars in each."""
    import torch

    unit = said["risk"] * came["usual"] * 1e4  # the worst moment expected, in bps
    gross = torch.sign(said["promise"]) * came["apart"] * 1e4
    paid = cost[:, None].expand_as(gross)
    return {
        "gross": gross / unit,
        "paid": paid / unit,
        "gross_bps": gross,
        "paid_bps": paid,
    }


# --- step 6: learning the trust -------------------------------------------------------------


def lessons(said: dict, came: dict, dials, horizons=HORIZONS):
    """What the rules learn from, a row at a time: for each band the products of the promise's
    turned knobs with each other, [rows, bands, 10, 10], and with z, [rows, bands, 10], added up
    over the band's awake horizons. Least squares of z on them asks how much of its promise
    the tree kept, and when."""
    import torch

    band = band_of(horizons)
    seen = dials * said["promise"][:, :, None]
    seen = torch.where(came["awake"][:, :, None], seen, 0.0)
    xx, xy = [], []
    for b in range(len(screen.BANDS)):
        mine = torch.as_tensor(np.flatnonzero(band == b), device=seen.device)
        d = seen[:, mine]
        xx.append(d.transpose(1, 2) @ d)
        xy.append((d * came["z"][:, mine, None]).sum(dim=1))
    return torch.stack(xx, dim=1), torch.stack(xy, dim=1)


def days_t(pulls: np.ndarray) -> float:
    """The t of a sum over days, from each day's part of it, `pulls`: the sum over the root of
    the parts' squares. The parts are to be what lies apart from what is asked about, so that
    they add up to nothing if there is nothing.

    The usual t with the days as clusters takes each part from the mean found instead. That is
    the same where many days count alike. But a rule may put half its trades on a few stormy
    days, and those few then agree with a mean they made themselves: with half the trades on
    four days the usual t is past 3 about two times in a hundred by luck alone, where three in
    a thousand are expected. This one is not: n days alone never take it past the root of n."""
    size = math.sqrt(float((pulls**2).sum()))
    return float(pulls.sum()) / size if size > 0 else math.nan


def kept_share(xx: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    """How much of its promise the tree kept, z's slope on the promise, and its t (days_t), from
    each day's sums of the promise's square and of its product with z."""
    if not xx.sum() > 0:
        return 0.0, math.nan
    return float(xy.sum() / xx.sum()), days_t(xy)


def learned(xx: np.ndarray, xy: np.ndarray) -> dict:
    """The rules' weights in each band, [bands, 10] each, from each day's lessons, `xx` [days,
    bands, 10, 10] and `xy` [days, bands, 10].

    `simple` is the share of its promise the tree kept, never below zero. The arbiter starts
    from it: before the days have spoken each of its weights is simple's, give or take SWING of
    simple's trust. Least squares gives the weights the days ask for. How far those can be
    believed is in how the days pull away from the simple rule: many that pull alike are
    evidence, a few that pull hard are not (days_t says why). What is kept lies between the
    two, each weighed by how sure it is. Beside them, for the page: the share and its t
    (`kept`, `kept_t`), and how many errors the days' own weights lie from simple's (`t`)."""
    bands, width = xy.shape[1:]
    one = np.zeros(width)
    one[0] = 1.0
    out = {
        "word": np.tile(one, (bands, 1)),
        "simple": np.zeros((bands, width)),
        "arbiter": np.zeros((bands, width)),
        "kept": np.zeros(bands),
        "kept_t": np.full(bands, math.nan),
        "t": np.full((bands, width), math.nan),
    }
    for b in range(bands):
        kept, t = kept_share(xx[:, b, 0, 0], xy[:, b, 0])
        level = max(0.0, kept)
        out["kept"][b], out["kept_t"][b] = kept, t
        out["simple"][b] = out["arbiter"][b] = level * one
        whole = xx[:, b].sum(axis=0)
        moves = np.diag(whole) > 0  # a knob that never left its usual teaches nothing
        days = np.count_nonzero(xx[:, b, 0, 0])
        if level == 0 or days < LEAST_DAYS:
            continue
        x, y = xx[:, b][:, moves][:, :, moves], xy[:, b][:, moves]
        whole, start = x.sum(axis=0), level * one[moves]
        asked = np.linalg.solve(whole, y.sum(axis=0))
        scatter = y - x @ start  # each day's pull away from the simple rule
        sure = whole @ np.linalg.solve(scatter.T @ scatter, whole)
        before = np.eye(len(start)) / (SWING * level) ** 2
        out["arbiter"][b, moves] = start + np.linalg.solve(
            sure + before, sure @ (asked - start)
        )
        out["t"][b, moves] = (asked - start) / np.sqrt(np.diag(np.linalg.inv(sure)))
    return out
