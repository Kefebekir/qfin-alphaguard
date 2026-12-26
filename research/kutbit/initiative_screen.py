"""The screen of the initiative (initiative.py): does the arbiter know when to trust the tree?

Three rules value every look, a row at a horizon: `word`, `simple` and `arbiter`. Of each rule's
looks the 1% it values most at each horizon are traded, each sized to the same risk, so that a
gain is counted in R: one R is the worst moment the tree expected on the way. The round trip is
the day's own (day_costs.py). What is asked was set before the run:

1. A first exam, before 2018 is read. Each half-year of 2016-2017 is forecast by trees learned
   on the other three (crossfit.py) and valued by rules learned on the other three. Unless a
   trade of the arbiter's brings more there than one of the simple rule's, by however little,
   the arbiter is dropped and never sees 2018.
2. One question of 2018, with the tree the latest screen kept and the rules learned on both
   years: at 16 to 60 minutes ahead (ASKED) does a trade of the arbiter's bring more, after its
   cost, than one of the simple rule's, with a t of PROOF? If so the arbiter is the tree's
   initiative from then on. If not, the simple rule is.
3. Money is a claim of its own. The initiative pays only if what its trades bring after cost is
   above zero with a t of PROOF.

The simple rule is a stiffer ruler than the tree taken at its word: it has learned how much of
its promise the tree keeps. An arbiter that beat only `word` might have learned that one number
and nothing about when. Everything else shown is for information and decides nothing.

A day's trades move together, so days are what is counted, and a few stormy ones can hold half of
a rule's trades. The usual t with days as clusters then takes a few lucky days for proof. The one
used here (initiative.days_t) measures each day's part from what is asked about, not from the
mean found, so a few days alone cannot make it large.

The runs, each in data/llmenv with eight threads, after a screen on today's code:
- `smoke`: a thin slice of the random walks through every step, timed. It shows no score.
- `placebo`: the same on the random walks, where no tree keeps any promise. The trees that
  stand in for 2016-2017 learn on the walks; the one kept never saw them. No gain, no margin and
  no share kept may reach |t| PLACEBO_T, or nothing runs on real prices. Both exams are sat
  there whatever the first one says.
- `screen`: on real prices, after a placebo that passed on today's code beside today's tree. It
  first checks that the tree kept gives the screen's own loss again. It looks at 2018 once
  more, so every run is kept.

The records, initiative-<stamp>.json and placebo-initiative.json, the half-years' trees,
folds-<source>.pt, and the page, initiative.html, are in DATA/kutbit/screen. None of this step's
files is one of the screen's CODE, so writing them leaves the screen's records valid.

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/initiative_screen.py \\
        smoke|placebo|screen [DATA]
"""

import hashlib
import html
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import crossfit
import day_costs
import experts_screen
import initiative
import numpy as np
import screen

HERE = Path(__file__).parent
CODE = (  # beside the screen's own
    "day_costs.py",
    "crossfit.py",
    "initiative.py",
    "initiative_screen.py",
    "experts_screen.py",
)
RULES, HORIZONS = initiative.RULES, initiative.HORIZONS
ASKED = (
    experts_screen.ASKED
)  # the horizons of the one question, 16 to 60, as one number
QUESTION = ("arbiter", "simple")
PAIRS = (QUESTION, ("arbiter", "word"), ("simple", "word"))
KINDS = (
    "best",
    "own",
)  # the STRONGEST share a rule values most; all it values above zero
# what is counted of a trade: after cost and before it, in R, and for equal dollars in bps
WHATS = ("net", "gross", "net_bps", "gross_bps")
IN_R = WHATS[:2]
STORM = 20.0  # the VIX a stormy day starts at, for the page
OPENING = 30  # and the minutes the open lasts
TRAITS = (
    "after a VIX of 20 or more",
    "in the first 30 minutes",
    "in an ETF",
    "with headlines since the last close",
    "usual move, bps",
    "round trip, bps",
    "promise, usual moves",
    "risk, usual moves",
)
SMOKE_STEP = 53  # the smoke reads one session of this many: about one a day
EXAMS = {"first": "2016-2017", "judged": "2018"}


def at(band) -> np.ndarray:
    """The places in HORIZONS of the horizons in `band`, its two ends included."""
    return np.array([i for i, h in enumerate(HORIZONS) if band[0] <= h <= band[1]])


# --- the looks ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """Rows of a feed that the same trees forecast and the same rules value: the `rows`, the
    trees' `members`, and each rule's `weights`, [bands, 10], none before they are learned."""

    rows: np.ndarray
    members: list
    weights: dict


class Desk:
    """A feed's rows with what the reckoning reads beside their inputs: each row's ROW_KNOBS, its
    round trip today in bps (`charge`), and its session's place among `days`."""

    def __init__(self, feed, table: dict, charge: np.ndarray):
        import torch

        self.feed, self.count, self.device = feed, feed.count, feed.device
        self.days, place = np.unique(table["day"], return_inverse=True)

        def on(a, kind):
            return torch.as_tensor(np.asarray(a, dtype=kind), device=feed.device)

        self.knobs = on(initiative.situation(table, charge), np.float32)
        self.charge = on(charge, np.float64)
        self.place = on(place, np.int64)


def looked(desk: Desk, groups: list[Group], usual: dict | None = None, rows=None):
    """The groups' rows a chunk at a time, or only those among `rows`: the chunk's rows, what
    their group's trees say of them, what came, their knobs, turned if `usual` is given and as
    they come if not, and their group's weights."""
    for group in groups:
        mine = group.rows
        if rows is not None:
            mine = np.intersect1d(mine, rows, assume_unique=True)
        for _, _, index in screen.positions(mine, desk.device):
            x, _ = desk.feed.inputs.batch(index)
            said = initiative.opinion(group.members, x)
            came = initiative.outcomes(desk.feed, index)
            knobs = initiative.raw_knobs(desk.knobs[index].double(), said)
            if usual is not None:
                knobs = initiative.turned(knobs, usual)
            yield index, said, came, knobs, group.weights


def usual_knobs(desk: Desk, groups: list[Group], rows: np.ndarray) -> dict:
    """Each knob's usual value and usual swing in each band, its mean and its spread over the
    awake looks of `rows`, [bands, 9] each; a swing of one for a knob that does not vary. No
    return is read."""
    import torch

    wide, many = len(HORIZONS), len(initiative.KNOBS)

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.float64, device=desk.device)

    n, sums, squares = zeros(wide), zeros(wide, many), zeros(wide, many)
    for _, _, came, knobs, _ in looked(desk, groups, rows=rows):
        knobs = torch.where(came["awake"][:, :, None], knobs, 0.0)
        n += came["awake"].sum(dim=0)
        sums += knobs.sum(dim=0)
        squares += (knobs**2).sum(dim=0)
    band = initiative.band_of()
    each = np.arange(len(screen.BANDS))[:, None] == band[None, :]  # [bands, horizons]
    n = np.maximum(each @ n.cpu().numpy(), 1.0)[:, None]
    mean = each @ sums.cpu().numpy() / n
    spread = np.sqrt(np.maximum(each @ squares.cpu().numpy() / n - mean**2, 0.0))
    return {"mean": mean, "swing": np.where(spread > 1e-9, spread, 1.0)}


def taught(desk: Desk, groups: list[Group], usual: dict) -> tuple:
    """Each day's lessons (initiative.lessons) over all the groups' rows, [days, bands, 10, 10]
    and [days, bands, 10]."""
    import torch

    shape = (len(desk.days), len(screen.BANDS), len(initiative.KNOBS) + 1)
    xx = torch.zeros(*shape, shape[-1], dtype=torch.float64, device=desk.device)
    xy = torch.zeros(*shape, dtype=torch.float64, device=desk.device)
    for index, said, came, dials, _ in looked(desk, groups, usual):
        products, answers = initiative.lessons(said, came, dials)
        xx.index_add_(0, desk.place[index], products)
        xy.index_add_(0, desk.place[index], answers)
    return xx.cpu().numpy(), xy.cpu().numpy()


# --- an exam --------------------------------------------------------------------------------


def marks(desk: Desk, groups: list[Group], usual: dict, rows: np.ndarray) -> dict:
    """What an exam must know before it is sat, from the looks of `rows`, a sample of its own: for
    each rule the value a look must reach at each horizon to be among the STRONGEST share
    (`cut`); and the edges of the tenths of the arbiter's trust at the horizons ASKED (`edges`).
    No return is read."""
    import torch

    values, trusts, asked = {}, [], at(ASKED)
    for index, said, came, dials, rules in looked(desk, groups, usual, rows):
        for rule, weights in rules.items():
            believed = initiative.trust(weights, dials)
            worth = initiative.value(believed, said, came["usual"], desk.charge[index])
            worth = torch.where(came["awake"], worth, torch.nan)
            values.setdefault(rule, []).append(worth.cpu().numpy())
            if rule == "arbiter":
                awake = came["awake"][:, asked]
                trusts.append(believed[:, asked][awake].cpu().numpy())
    inner = np.arange(1, screen.TENTHS) / screen.TENTHS
    return {
        "cut": {
            rule: screen.quiet_nan(
                np.nanquantile, np.concatenate(found), 1 - screen.STRONGEST, axis=0
            )
            for rule, found in values.items()
        },
        "edges": np.quantile(np.concatenate(trusts), inner) if trusts else None,
    }


def traits_of(desk: Desk, index, said: dict, came: dict):
    """Each look's TRAITS, [rows, horizons, 8]."""
    import torch

    knobs = dict(zip(initiative.ROW_KNOBS, desk.knobs[index].double().T, strict=True))
    of_a_row = (
        knobs["storm"] >= math.log(STORM) - 1e-6,
        desk.feed.inputs.minute[index] < OPENING,
        knobs["fund"] > 0.5,
        knobs["news"] > 1e-6,
    )
    like = said["promise"]
    return torch.stack(
        [
            *(t.double()[:, None].expand_as(like) for t in of_a_row),
            came["usual"] * 1e4,
            desk.charge[index][:, None].expand_as(like),
            like.abs(),
            said["risk"],
        ],
        dim=2,
    )


def sat(desk: Desk, groups: list[Group], usual: dict, marked: dict) -> dict:
    """The exam: every look of the groups' rows valued by each rule, and what its trades of each
    of KINDS brought, summed by day and horizon as (rule, kind, what). Beside them, the looks
    awake (`looks`); at the horizons ASKED, the TRAITS of each rule's best and of every look; and
    in each tenth of the arbiter's trust each day's sums of the trust times the promise's
    square, of the promise times z, and of the promise's square (`tenths`)."""
    import torch

    days = len(desk.days)
    asked = torch.as_tensor(at(ASKED), device=desk.device)
    sums = {}

    def add(key, place, values, size=days):
        if key not in sums:
            sums[key] = torch.zeros(
                size, *values.shape[1:], dtype=torch.float64, device=desk.device
            )
        sums[key].index_add_(0, place, values)

    cut = {
        rule: torch.as_tensor(found, device=desk.device)
        for rule, found in marked["cut"].items()
    }
    nowhere = torch.tensor(-math.inf, dtype=torch.float64, device=desk.device)
    for index, said, came, dials, rules in looked(desk, groups, usual):
        place, awake = desk.place[index], came["awake"]
        brought = initiative.gains(said, came, desk.charge[index])
        traits = traits_of(desk, index, said, came)[:, asked]
        once = torch.zeros(len(index), dtype=torch.int64, device=desk.device)
        add("looks", place, awake.double())
        among = awake[:, asked].double()
        add(("traits", "every look"), once, (traits * among[:, :, None]).sum(dim=1), 1)
        add(("chosen", "every look"), once, among.sum(dim=1, keepdim=True), 1)
        for rule, weights in rules.items():
            believed = initiative.trust(weights, dials)
            worth = initiative.value(believed, said, came["usual"], desk.charge[index])
            worth = torch.where(awake, worth, nowhere)
            for kind, trades in (("best", worth >= cut[rule]), ("own", worth > 0)):
                add((rule, kind, "trades"), place, trades.double())
                for what, each in brought.items():
                    add((rule, kind, what), place, torch.where(trades, each, 0.0))
                if kind == "best":
                    mine = trades[:, asked].double()
                    add(
                        ("traits", rule),
                        once,
                        (traits * mine[:, :, None]).sum(dim=1),
                        1,
                    )
                    add(("chosen", rule), once, mine.sum(dim=1, keepdim=True), 1)
            if rule == "arbiter":
                edges = torch.as_tensor(marked["edges"], device=desk.device)
                tenth = torch.bucketize(believed[:, asked].contiguous(), edges)
                promise = said["promise"][:, asked]
                each = torch.stack(
                    [
                        believed[:, asked] * promise**2,
                        promise * came["z"][:, asked],
                        promise**2,
                    ],
                    dim=2,
                )
                where = (place[:, None] * screen.TENTHS + tenth)[awake[:, asked]]
                add("tenths", where, each[awake[:, asked]], days * screen.TENTHS)
    found = {key: total.cpu().numpy() for key, total in sums.items()}
    if "tenths" in found:
        found["tenths"] = found["tenths"].reshape(days, screen.TENTHS, 3)
    return found


# --- the measures ---------------------------------------------------------------------------


def total(sums: dict, rule: str, kind: str, what: str, band) -> np.ndarray:
    """Each day's sum of `what` over the rule's trades of `kind` at the horizons of `band`."""

    def of(name: str) -> np.ndarray:
        return sums[(rule, kind, name)][:, at(band)].sum(axis=1)

    if what == "net":
        return of("gross") - of("paid")
    if what == "net_bps":
        return of("gross_bps") - of("paid_bps")
    return of(what)


def a_trade(sums: dict, rule: str, kind: str, what: str, band) -> dict:
    """What a trade brought, its t (initiative.days_t: what is asked about is a mean of zero, so
    a day's part is what it brought), and the trades a day."""
    trades = total(sums, rule, kind, "trades", band)
    brought = total(sums, rule, kind, what, band)
    n = float(trades.sum())
    return {
        "mean": float(brought.sum()) / n if n else math.nan,
        "t": initiative.days_t(brought),
        "a_day": n / len(trades),
    }


def half_days(trades: np.ndarray) -> int:
    """The fewest days that hold half of the trades counted by day: how much of a year a mean
    really stands on."""
    ordered = np.sort(trades)[::-1]
    return int(np.searchsorted(np.cumsum(ordered), ordered.sum() / 2)) + 1


def margin(sums: dict, a: str, b: str, what: str, band) -> dict:
    """How much more a trade of `a`'s best brought than one of `b`'s, and its t
    (initiative.days_t). What is asked about is one mean for both, that of all their trades; a
    day's part is how far it pulled the two apart from there, so a day that was as good to both
    counts for nothing."""
    brought = [total(sums, rule, "best", what, band) for rule in (a, b)]
    trades = [total(sums, rule, "best", "trades", band) for rule in (a, b)]
    n = [float(t.sum()) for t in trades]
    if not all(n):
        return {"mean": math.nan, "t": math.nan}
    alike = float(sum(x.sum() for x in brought)) / sum(n)
    pulls = [(x - alike * t) / m for x, t, m in zip(brought, trades, n, strict=True)]
    return {
        "mean": float(brought[0].sum()) / n[0] - float(brought[1].sum()) / n[1],
        "t": initiative.days_t(pulls[0] - pulls[1]),
    }


def promises(tenths: np.ndarray) -> list[dict]:
    """In each tenth of the arbiter's trust, least first: the trust it gave there (`given`), the
    share of the promise the tree kept there (`kept`) and that share's error, with the days as
    clusters."""
    out = []
    for t in range(tenths.shape[1]):
        believed, product, square = tenths[:, t].T
        whole = square.sum()
        if not whole > 0:
            out.append({"given": math.nan, "kept": math.nan, "error": math.nan})
            continue
        kept = float(product.sum() / whole)
        error = math.sqrt(float(((product - kept * square) ** 2).sum())) / whole
        out.append(
            {
                "given": float(believed.sum() / whole),
                "kept": kept,
                "error": float(error),
            }
        )
    return out


def summary(sums: dict) -> dict:
    """An exam's measures: what a trade of each rule brought and each pair's margin, at the
    horizons ASKED as one number and in each band; the share of the looks each rule enters; the
    traits of each rule's best and the fewest days that hold half of them (`half_days`); and
    the promises kept in each tenth of the arbiter's trust."""
    rules = [r for r in RULES if (r, "best", "trades") in sums]
    spans = (ASKED, *screen.BANDS)
    looks = [float(sums["looks"][:, at(b)].sum()) for b in spans]

    def each(measure) -> dict:
        found = [measure(band) for band in spans]
        return {"asked": found[0], "bands": found[1:]}

    return {
        "days": len(sums["looks"]),
        "trades": {
            rule: {
                kind: {
                    what: each(
                        lambda band, r=rule, k=kind, w=what: a_trade(
                            sums, r, k, w, band
                        )
                    )
                    for what in WHATS
                }
                for kind in KINDS
            }
            for rule in rules
        },
        "margins": {
            f"{a} over {b}": {
                what: each(lambda band, a=a, b=b, w=what: margin(sums, a, b, w, band))
                for what in WHATS
            }
            for a, b in PAIRS
            if a in rules and b in rules
        },
        "entered": {
            rule: [
                float(total(sums, rule, "own", "trades", band).sum()) / max(n, 1.0)
                for band, n in zip(spans, looks, strict=True)
            ]
            for rule in rules
        },
        "traits": {
            who: (
                sums[("traits", who)][0] / max(float(sums[("chosen", who)][0, 0]), 1.0)
            ).tolist()
            for who in ("every look", *rules)
        },
        "half_days": {
            "every look": half_days(sums["looks"][:, at(ASKED)].sum(axis=1)),
            **{
                rule: half_days(total(sums, rule, "best", "trades", ASKED))
                for rule in rules
            },
        },
        "promises": promises(sums["tenths"]) if "tenths" in sums else None,
    }


# --- the screen -----------------------------------------------------------------------------


def screened(
    learn_tables,
    judge_tables,
    kept: dict,
    chosen: dict,
    prices: dict,
    path: Path | None = None,
    key: dict | None = None,
    both: bool = False,
    wanted: dict | None = None,
    log=print,
) -> dict:
    """The screen on rows already loaded: the half-years' trees and the rules learned on the
    first, and the tree `kept` valued by those rules on the second. `chosen` is the screen's
    record of that tree, whose epochs and way the half-years' trees take, and `prices` is
    day_costs' fit. The half-years' trees are kept at `path`, if given, under `key`. The arbiter
    sits the second exam only if it earned it in the first, unless `both`. Given `wanted`, the
    losses the screen's record says its tree gave on the judged sample, the tree must give them
    again. Returns the record."""
    screen.checked_bands()
    device = screen.net_harness.device()
    screen.gpu_peak(device, reset=True)
    timing, began = {}, time.time()

    def lap(step: str) -> None:
        nonlocal began
        timing[step] = time.time() - began
        began = time.time()

    learn, judge = screen.feeds(learn_tables, judge_tables)
    desk, court = (
        Desk(feed, found[0], day_costs.charges(found[2], found[0], prices))
        for feed, found in ((learn, learn_tables), (judge, judge_tables))
    )
    some = screen.sample(learn.count, screen.SAMPLE)
    others = screen.sample(judge.count, screen.SAMPLE)
    lap("load")
    log(f"  {learn.count:,} learning rows and {judge.count:,} judged rows on {device}")
    if wanted is not None:
        experts_screen.same_tree(judge, others, kept["members"], wanted)
        log("  the tree kept gives the screen's own losses again")
        lap("same")

    half = crossfit.half_of(learn_tables[0]["day"])
    stood, learned_now = crossfit.trees(learn, half, chosen, path, key or {}, log)
    groups = [Group(np.flatnonzero(half == i), m, {}) for i, m in enumerate(stood)]
    lap("trees")
    usual = usual_knobs(desk, groups, some)
    lap("knobs")
    xx, xy = taught(desk, groups, usual)
    lap("lessons")
    log(f"  the rules' lessons are read ({timing['lessons']:.0f} s)")

    # the first exam: each half-year valued by rules learned on the other three
    of_day = crossfit.half_of(desk.days)
    apart = [
        initiative.learned(xx[of_day != i], xy[of_day != i]) for i in range(len(groups))
    ]
    seated = [
        Group(g.rows, g.members, {rule: found[rule] for rule in RULES})
        for g, found in zip(groups, apart, strict=True)
    ]
    first = summary(sat(desk, seated, usual, marks(desk, seated, usual, some)))
    earned = ahead(first)
    lap("first")
    log(f"  the first exam is sat ({timing['first']:.0f} s)")

    # the second: 2018, by the tree kept and rules learned on both years
    rules = initiative.learned(xx, xy)
    names = [rule for rule in RULES if earned or both or rule != "arbiter"]
    bench = [
        Group(
            np.arange(judge.count),
            kept["members"],
            {rule: rules[rule] for rule in names},
        )
    ]
    second = summary(sat(court, bench, usual, marks(court, bench, usual, others)))
    lap("judged")
    log(f"  {screen.JUDGE_YEAR} is judged ({timing['judged']:.0f} s)")
    return {
        "settings": settings(),
        "rows": {
            "learning": learn.count,
            "judged": judge.count,
            "halves": np.bincount(half, minlength=len(crossfit.HALVES)).tolist(),
        },
        "trees": {
            "epochs": chosen["epochs"],
            "way": chosen["way"],
            "learned_now": learned_now,
        },
        "prices": prices,
        "usual": {name: found.tolist() for name, found in usual.items()},
        "rules": {name: found.tolist() for name, found in rules.items()},
        "apart": [
            {name: found.tolist() for name, found in one.items()} for one in apart
        ],
        "first": first | {"earned": earned},
        "judged": second,
        "timing": timing,
        "gpu_peak_gb": screen.gpu_peak(device),
    }


def settings() -> dict:
    return {
        "learn": list(screen.LEARN_YEARS),
        "judge": screen.JUDGE_YEAR,
        "halves": list(crossfit.HALVES),
        "asked": list(ASKED),
        "proof": screen.PROOF,
        "rules": list(RULES),
        "horizons": list(HORIZONS),
        "bands": [list(b) for b in screen.BANDS],
        "strongest": screen.STRONGEST,
        "sample": screen.SAMPLE,
        "knobs": list(initiative.KNOBS),
        "clip": initiative.CLIP,
        "swing": initiative.SWING,
        "least_risk": initiative.LEAST_RISK,
        "least_promise": initiative.LEAST_PROMISE,
        "least_days": initiative.LEAST_DAYS,
        "traits": list(TRAITS),
        "seeds": list(screen.SEEDS),
    }


# --- what is asked --------------------------------------------------------------------------


def reached(found: dict) -> bool:
    """Whether a measure is above zero with a t of PROOF. A t that is no number has not
    reached."""
    t = found["t"]
    return t is not None and math.isfinite(t) and t >= screen.PROOF


def asked_margin(exam: dict) -> dict | None:
    """The one question's number in an exam: the arbiter's margin over the simple rule after
    cost at the horizons ASKED, or None if the arbiter did not sit it."""
    found = exam["margins"].get("{} over {}".format(*QUESTION))
    return None if found is None else found["net"]["asked"]


def ahead(exam: dict) -> bool:
    """Whether the arbiter is ahead of the simple rule in an exam, by however little."""
    m = asked_margin(exam)
    return m is not None and m["mean"] is not None and m["mean"] > 0


def initiative_of(record: dict) -> str:
    """The rule that is the tree's initiative from this run on: the arbiter if it earned its
    look at the judged year and answered the one question yes there, else the simple rule."""
    m = asked_margin(record["judged"])
    won = record["first"]["earned"] and m is not None and reached(m)
    return "arbiter" if won else "simple"


def pays(record: dict) -> bool:
    """Whether the initiative's trades bring more than their cost on the judged year, at the
    horizons ASKED, with a t of PROOF."""
    trades = record["judged"]["trades"][initiative_of(record)]["best"]
    return reached(trades["net"]["asked"])


def verdict(record: dict) -> dict:
    """The placebo's verdict on random walks, where nothing may reach |t| PLACEBO_T. Asked are,
    in both exams, at the horizons ASKED and in each band, what each rule's best brought and the
    one question's margin; and the share of its promise the tree kept in each band. What a
    trade brings before cost, the margin before cost and the share may lean neither way. After
    cost only a gain is a fault: a trade on the walks loses its cost, and a rule that likes
    cheap looks loses less."""
    checks = []
    places = [screen.label(ASKED), *(screen.label(b) for b in screen.BANDS)]
    for exam in ("first", "judged"):
        found = record[exam]
        asked_of = {
            f"{rule}'s best": found["trades"][rule]["best"] for rule in found["trades"]
        } | {
            pair: found["margins"][pair]
            for pair in ("{} over {}".format(*QUESTION),)
            if pair in found["margins"]
        }
        for name, measures in asked_of.items():
            for what, sides in (("gross", 2), ("net", 1)):
                each = [measures[what]["asked"], *measures[what]["bands"]]
                for place, one in zip(places, each, strict=True):
                    said_of = "before" if what == "gross" else "after"
                    checks.append(
                        (
                            f"{name} {said_of} cost, {place}, {EXAMS[exam]}",
                            one["t"],
                            sides,
                        )
                    )
    for band, t in zip(screen.BANDS, record["rules"]["kept_t"], strict=True):
        checks.append((f"the share of its promise kept, {screen.label(band)}", t, 2))
    finite = [c for c in checks if c[1] is not None and math.isfinite(c[1])]
    over = [c for c in finite if (abs(c[1]) if c[2] == 2 else c[1]) >= screen.PLACEBO_T]
    largest = max(
        (c for c in finite if c[2] == 2),
        key=lambda c: abs(c[1]),
        default=("none", math.nan, 2),
    )
    return {
        "passed": not over,
        "reached": [[c[0], c[1]] for c in over],
        "largest": [largest[0], largest[1]],
        "checked": len(checks),
    }


# --- what is kept between runs --------------------------------------------------------------


def fingerprint() -> dict:
    """The SHA-256 of each file of the screen's CODE and of this one's."""
    return screen.fingerprint() | {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in CODE
    }


def trees_key(source: str, code: dict) -> dict:
    """What the half-years' trees depend on: the prices they learned, and the code that taught
    them. The rules are not in it: they may change without the trees being learned again."""
    names = (*screen.CODE, "crossfit.py")
    return {"source": source, "code": {name: code[name] for name in names}}


def refusal(folder: Path, command: str, code: dict) -> str | None:
    """Why `command` may not run yet, or None. All wait for a screen on today's code, whose
    tree, with its `sized` head, is kept; the screen also for the initiative's own placebo,
    passed on today's code beside that tree."""
    why = experts_screen.refusal(
        folder, "placebo", code
    )  # it asks the same of the tree
    if why or command != "screen":
        return why
    placebo = folder / "placebo-initiative.json"
    if not placebo.exists():
        return "run the initiative's placebo first"
    record = json.loads(placebo.read_text())
    if not record["verdict"]["passed"]:
        return "the initiative's placebo failed; nothing runs on real prices until it passes"
    if screen.changed(record, code):
        return (
            "the initiative's placebo ran on other code "
            f"({', '.join(screen.changed(record, code))} changed since); run it again"
        )
    last = json.loads(screen.latest(folder, "screen").read_text())
    if record["tree"] != last["run_utc"]:
        return "the initiative's placebo ran beside another screen's tree; run it again"
    return None


def looks(folder: Path) -> list[str]:
    """Every run that has judged 2018 for the tree, the oldest first."""
    found = experts_screen.looks(folder)
    found += [p.stem for p in folder.glob("initiative-*.json")]
    return sorted(found, key=lambda stem: stem[-15:])  # by its stamp, 2026-12-25-1648


def write(folder: Path, name: str, record: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(screen.net_harness.plain(record)))
    path = folder / "initiative.html"
    path.write_text(page(folder))
    return path


# --- the smoke ------------------------------------------------------------------------------


def thinned(found, step: int = SMOKE_STEP):
    """Every `step`th session of screen.tables' rows, each session whole, so that a thin slice
    still has every half-year in it and a session on most days."""
    net, curve, cost = found
    session = np.cumsum(net["minute"] == 0) - 1
    keep = session % step == 0
    return (
        {k: v[keep] for k, v in net.items()},
        {k: v[keep] for k, v in curve.items()},
        cost[keep],
    )


def work_of(rows: dict, epochs: int) -> dict:
    """The rows each step reads. The trees read each half-year's rows three times an epoch, once
    for each half-year they stand in for."""
    sample = min(screen.SAMPLE, rows["learning"])
    return {
        "load": rows["learning"] + rows["judged"],
        "same": min(screen.SAMPLE, rows["judged"]),
        "trees": rows["learning"] * (len(crossfit.HALVES) - 1) * epochs,
        "knobs": sample,
        "lessons": rows["learning"],
        "first": rows["learning"] + sample,
        "judged": rows["judged"] + min(screen.SAMPLE, rows["judged"]),
    }


def smoke(data: Path, kept: dict, chosen: dict, prices: dict, log=print) -> dict:
    """Every step on a thin slice of the random walks, timed; and how long a full run would
    take. The half-years' trees are not kept."""
    began = time.time()
    whole = [
        screen.tables(data, "random", years)
        for years in (screen.LEARN_YEARS, (screen.JUDGE_YEAR,))
    ]
    read = time.time() - began  # the whole years are read, as in a full run
    full = {"learning": len(whole[0][2]), "judged": len(whole[1][2])}
    learn, judge = (thinned(found) for found in whole)
    del whole
    record = screened(learn, judge, kept, chosen, prices, both=True, log=log)
    t, rows = record["timing"], record["rows"]
    seconds = read + screen.estimated(
        t, work_of(rows, chosen["epochs"]), work_of(full, chosen["epochs"])
    )
    log(
        f"smoke: {rows['learning']:,} learning rows and {rows['judged']:,} judged; read "
        f"{read:.0f} s, "
        + ", ".join(f"{k} {v:.1f} s" for k, v in t.items())
        + f"; a full run about {seconds / 60:.0f} min"
        + (
            ""
            if record["gpu_peak_gb"] is None
            else f"; GPU peak {record['gpu_peak_gb']:.1f} GB"
        )
    )
    return record | {"estimate_s": seconds}


# --- the page -------------------------------------------------------------------------------

NAMES = {
    "word": "the tree at its word",
    "simple": "the simple rule",
    "arbiter": "the arbiter",
    "every look": "every look",
}
WORDS = {
    "net": "after its cost, R",
    "gross": "before its cost, R",
    "net_bps": "after its cost, bps",
    "gross_bps": "before its cost, bps",
}
MARKS = {  # how the charts draw each rule: its fill and its outline
    "word": ("var(--surface)", "var(--muted)"),
    "simple": ("var(--muted)", "var(--muted)"),
    "arbiter": ("var(--line)", "var(--line)"),
}
KNOB_NAMES = {
    "storm": "a higher VIX at its last close",
    "wild": "larger moves so far today",
    "clock": "later in the session",
    "news": "more headlines since the last close",
    "fund": "an ETF, not a stock",
    "dear": "a dearer round trip today",
    "strength": "a larger promise",
    "agree": "the five trees agree",
    "chorus": "the other voices take the same side",
}
STYLE = """.mark { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; background: var(--swatch); }
.key span.ring::before { box-sizing: border-box; border: 2px solid var(--muted); }
.panels { display: flex; flex-wrap: wrap; gap: 16px; }
.panels figure { margin: 0; flex: 1 1 320px; }
figcaption { color: var(--secondary); font-size: 12px; }"""


def in_r(found: dict) -> str:
    return f"{screen.signed(found['mean'], 3)} R"


def said(record: dict) -> list[str]:
    """What the two exams and the money say, in words, and what follows from them."""
    first, second = record["first"], record["judged"]
    m = asked_margin(first)
    each = {rule: first["trades"][rule]["best"]["net"]["asked"] for rule in QUESTION}
    words = [
        (
            f"The first exam, {EXAMS['first']}, each half-year by trees and rules that had not "
            f"learned it: at {screen.label(ASKED)} a trade of the arbiter's best 1% brought "
            f"{in_r(each['arbiter'])} after its cost and one of the simple rule's "
            f"{in_r(each['simple'])}, a margin of {in_r(m)} (t {screen.signed(m['t'], 1)}). "
        )
        + (
            f"The arbiter is ahead, so it earned its look at {EXAMS['judged']}."
            if first["earned"]
            else f"The arbiter is not ahead, so it is dropped before {EXAMS['judged']} is read."
        )
    ]
    m, kept = asked_margin(second), initiative_of(record)
    if m is not None:
        words.append(
            f"The one question, {EXAMS['judged']}: the arbiter's margin over the simple rule is "
            f"{in_r(m)}, t {screen.signed(m['t'], 2)}. "
            + (
                f"That reaches the t of {screen.PROOF:g} set before the run: the arbiter is "
                "the tree's initiative from here on, and the simple rule its ruler."
                if kept == "arbiter"
                else f"That does not reach the t of {screen.PROOF:g} set before the run: the "
                "simple rule is the tree's initiative."
            )
        )
    else:
        words.append("The simple rule is the tree's initiative.")
    brought = second["trades"][kept]["best"]
    net, bps = brought["net"]["asked"], brought["net_bps"]["asked"]
    words.append(
        f"The money: in {EXAMS['judged']} a trade of its best 1% brought {in_r(net)} after its "
        f"cost, t {screen.signed(net['t'], 2)}; with the same dollars in each, "
        f"{screen.signed(bps['mean'], 2)} bps. "
        + (
            "It pays."
            if pays(record)
            else f"Without a t of {screen.PROOF:g} above zero, it does not pay."
        )
    )
    return words


def spans() -> list[str]:
    return [screen.label(ASKED), *(screen.label(b) for b in screen.BANDS)]


def along(found: dict, digits: int = 3) -> list[str]:
    """A measure and its t at the horizons ASKED and in each band."""
    return [screen.with_t(one, digits) for one in (found["asked"], *found["bands"])]


def gains_table(exam: dict) -> str:
    """What a trade of each rule's best brought after its cost, and each pair's margin; folded
    away, the same before the cost and for the same dollars in each trade, and how many there
    are."""

    def table(what: str, pairs=()) -> str:
        digits = 3 if what in IN_R else 2
        rows = [
            [NAMES[rule], *along(found["best"][what], digits)]
            for rule, found in exam["trades"].items()
        ]
        rows += [
            [f"{NAMES[a]} over {NAMES[b]}", *along(exam["margins"][pair][what], digits)]
            for a, b in pairs
            if (pair := f"{a} over {b}") in exam["margins"]
        ]
        return screen.costs.table_html([WORDS[what], *spans()], rows)

    counts = [
        [
            NAMES[rule],
            *(
                f"{one['a_day']:,.0f}"
                for one in (
                    found["best"]["net"]["asked"],
                    *found["best"]["net"]["bands"],
                )
            ),
        ]
        for rule, found in exam["trades"].items()
    ]
    return (
        table("net", PAIRS)
        + "<details><summary>Before the cost, in bps, and how many trades</summary>"
        + table("gross", PAIRS)
        + table("net_bps", (QUESTION,))
        + table("gross_bps", (QUESTION,))
        + screen.costs.table_html(["trades a day", *spans()], counts)
        + "</details>"
    )


def ticks(low: float, high: float) -> list[float]:
    """Three to seven round numbers from `low` to `high`, zero among them if it is inside."""
    step = 10.0 ** math.floor(math.log10(high - low))
    step = next(
        step * k for k in (0.1, 0.2, 0.5, 1, 2) if (high - low) / (step * k) <= 6
    )
    return [i * step for i in range(math.ceil(low / step), math.floor(high / step) + 1)]


def reach(one: dict) -> tuple[float, float] | None:
    """A mean less and plus two of its errors, or None without a t."""
    mean, t = one["mean"], one["t"]
    if mean is None or t is None or not math.isfinite(t) or t == 0:
        return None
    error = abs(mean / t)
    return mean - 2 * error, mean + 2 * error


def gains_svg(exam: dict) -> str:
    """What a trade of each rule's best brought after cost, in R, at the horizons ASKED and in
    each band from there on: a dot a rule, and two errors either way. The shorter bands, whose
    round trip is a large part of their moves, would flatten the rest, and are in the table."""
    shown = [0] + [i for i, b in enumerate(screen.BANDS, start=1) if b[0] >= ASKED[0]]
    found = {}
    for rule, t in exam["trades"].items():
        net = [t["best"]["net"]["asked"], *t["best"]["net"]["bands"]]
        found[rule] = [net[i] for i in shown]
    ends = [e for each in found.values() for one in each for e in reach(one) or ()]
    if not ends:
        return ""
    low, high = min(0.0, *ends), max(0.0, *ends)
    low, high = low - 0.05 * (high - low), high + 0.05 * (high - low)
    width, height, left, bottom = 760.0, 260.0, 56.0, 26.0
    group = (width - left - 8) / len(shown)

    def y(v: float) -> float:
        return 8 + (height - bottom - 8) * (high - v) / (high - low)

    parts = [
        (
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" width="100%" role=img '
            'aria-label="what a trade brought after cost, by rule and horizon">'
        )
    ]
    for v in ticks(low, high):
        zero = abs(v) < 1e-12
        parts.append(
            f'<line x1="{left}" x2="{width - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            f'stroke="var({"--axis" if zero else "--grid"})" stroke-width=1 />'
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor=end>{v:g}</text>'
        )
    # the one question's horizons stand apart from the bands they are made of
    parts.append(
        f'<line x1="{left + group:.1f}" x2="{left + group:.1f}" y1=8 '
        f'y2="{height - bottom}" stroke="var(--axis)" stroke-width=1 />'
    )
    for i, place in enumerate(spans()[i] for i in shown):
        middle = left + (i + 0.5) * group
        parts.append(
            f'<text x="{middle:.1f}" y="{height - 8}" text-anchor=middle>{place}</text>'
        )
        for j, (rule, each) in enumerate(found.items()):
            one, x = each[i], middle + (j - (len(found) - 1) / 2) * 20
            if one["mean"] is None or not math.isfinite(one["mean"]):
                continue
            fill, line = MARKS[rule]
            two = reach(one)
            if two is not None:
                parts.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(two[0]):.1f}" '
                    f'y2="{y(two[1]):.1f}" stroke="{line}" stroke-width=2 />'
                )
            tip = (
                f"{NAMES[rule]}, {place}|{in_r(one)} after cost, "
                f"t {screen.signed(one['t'], 1)}|{one['a_day']:,.0f} trades a day"
            )
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y(one["mean"]):.1f}" r=5 fill="{fill}" '
                f'stroke="{line}" stroke-width=2 tabindex=0 data-tip="{html.escape(tip)}"/>'
            )
    parts.append("</svg>")
    key = "".join(
        f"<span{' class=ring' if rule == 'word' else ''} "
        f"style='--swatch: {MARKS[rule][0]}'>{NAMES[rule]}</span>"
        for rule in found
    )
    return f"<div class=key>{key}</div>" + "".join(parts)


def kept_svg(tenths: list[dict], ranges: tuple, title: str) -> str:
    """In each tenth of the arbiter's trust, least first, the trust it gave, across, and the
    share of its promise the tree kept there, up, with two errors either way. On the slanted
    line the two are the same. `ranges` are the ends of the two axes."""
    (x0, x1), (y0, y1) = ranges
    width, height, left, bottom = 360.0, 260.0, 46.0, 38.0

    def x(v: float) -> float:
        return left + (width - left - 10) * (v - x0) / (x1 - x0)

    def y(v: float) -> float:
        return 8 + (height - bottom - 8) * (y1 - v) / (y1 - y0)

    parts = [
        (
            f'<figure><figcaption>{html.escape(title)}</figcaption><svg viewBox="0 0 '
            f'{width:.0f} {height:.0f}" width="100%" role=img aria-label="trust given and '
            f'promise kept, {html.escape(title)}">'
        )
    ]
    for v in ticks(y0, y1):
        parts.append(
            f'<line x1="{left}" x2="{width - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            f'stroke="var({"--axis" if abs(v) < 1e-12 else "--grid"})" stroke-width=1 />'
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor=end>{v:g}</text>'
        )
    for v in ticks(x0, x1):
        parts.append(
            f'<text x="{x(v):.1f}" y="{height - 22}" text-anchor=middle>{v:g}</text>'
        )
    parts.append(
        f'<text x="{(left + width - 10) / 2:.1f}" y="{height - 6}" text-anchor=middle>'
        "the trust it gave</text>"
    )
    a, b = max(x0, y0), min(x1, y1)
    if a < b:
        parts.append(
            f'<line x1="{x(a):.1f}" y1="{y(a):.1f}" x2="{x(b):.1f}" y2="{y(b):.1f}" '
            'stroke="var(--muted)" stroke-width=1 stroke-dasharray="4 4" />'
        )
    for i, t in enumerate(tenths):
        if t["given"] is None or not math.isfinite(t["given"]):
            continue
        low, high = t["kept"] - 2 * t["error"], t["kept"] + 2 * t["error"]
        tip = (
            f"tenth {i + 1} of its trust|gave {screen.signed(t['given'], 2)}|the tree kept "
            f"{screen.signed(t['kept'], 2)}, give or take {2 * t['error']:.2f}"
        )
        parts.append(
            f'<line x1="{x(t["given"]):.1f}" x2="{x(t["given"]):.1f}" y1="{y(low):.1f}" '
            f'y2="{y(high):.1f}" stroke="var(--line)" stroke-width=2 />'
            f'<circle cx="{x(t["given"]):.1f}" cy="{y(t["kept"]):.1f}" r=4 '
            'fill="var(--line)" stroke="var(--surface)" stroke-width=2 tabindex=0 '
            f'data-tip="{html.escape(tip)}"/>'
        )
    return "".join(parts) + "</svg></figure>"


def kept_panels(record: dict) -> str:
    """kept_svg for each exam the arbiter sat, on the same axes."""
    exams = {
        name: [t for t in record[name]["promises"] or () if t["given"] is not None]
        for name in EXAMS
    }
    exams = {
        name: [t for t in each if math.isfinite(t["given"])]
        for name, each in exams.items()
    }
    every = [t for each in exams.values() for t in each]
    if not every:
        return ""

    def wide(values) -> tuple[float, float]:
        low, high = min(0.0, *values), max(0.0, *values)
        room = 0.05 * (high - low) or 0.1
        return low - room, high + room

    ranges = (
        wide([t["given"] for t in every]),
        wide([t["kept"] + k * t["error"] for t in every for k in (-2, 2)]),
    )
    return (
        "<div class=panels>"
        + "".join(
            kept_svg(each, ranges, f"{EXAMS[name]}, {screen.label(ASKED)}")
            for name, each in exams.items()
            if each
        )
        + "</div>"
    )


def knobs_table(rules: dict) -> str:
    """The rules' weights in each band: the share the tree kept, which is simple's trust; the
    arbiter's trust where every knob is at its usual; and what one usual swing of each knob adds
    to it, with how many errors the days' own weight lies from none."""

    def cell(value, t) -> str:
        if t is None or not math.isfinite(t) or abs(t) < screen.PROOF:
            colour = "var(--even)"
        else:
            strong = "strong" if abs(t) >= screen.PLACEBO_T else "weak"
            colour = f"var(--{'blue' if t > 0 else 'red'}-{strong})"
        return (
            f"<td class=num><span class=mark style='--swatch: {colour}'></span>"
            f"{screen.signed(value, 3)} ({screen.signed(t, 1)})</td>"
        )

    def row(name: str, values, ts) -> str:
        cells = "".join(cell(v, t) for v, t in zip(values, ts, strict=True))
        return f"<tr><td>{html.escape(name)}</td>{cells}</tr>"

    weights = np.array(rules["arbiter"], dtype=float)
    ts = np.array(rules["t"], dtype=float)
    head = "".join(f"<th class=num>{screen.label(b)}</th>" for b in screen.BANDS)
    body = [
        row("the share of its promise the tree kept", rules["kept"], rules["kept_t"]),
        row("the arbiter's trust, all as usual", weights[:, 0], ts[:, 0]),
    ] + [
        row(KNOB_NAMES[knob], weights[:, i + 1], ts[:, i + 1])
        for i, knob in enumerate(initiative.KNOBS)
    ]
    key = (
        "<div class=key>"
        "<span style='--swatch: var(--blue-strong)'>more, t ≥ 3</span>"
        "<span style='--swatch: var(--blue-weak)'>more, t ≥ 2</span>"
        "<span style='--swatch: var(--even)'>neither, |t| &lt; 2</span>"
        "<span style='--swatch: var(--red-weak)'>less, t ≤ −2</span>"
        "<span style='--swatch: var(--red-strong)'>less, t ≤ −3</span>"
        "</div>"
    )
    return (
        f"<div class=tables><table><tr><th></th>{head}</tr>{''.join(body)}</table></div>"
        + key
    )


def traits_table(exam: dict) -> str:
    """What the looks each rule values most have in common, beside every look."""
    shares = 4  # the first of TRAITS are shares of the looks, the others means
    who = list(exam["traits"])
    rows = [
        [
            trait,
            *(
                f"{exam['traits'][w][i]:.0%}"
                if i < shares
                else f"{exam['traits'][w][i]:.2f}"
                for w in who
            ),
        ]
        for i, trait in enumerate(TRAITS)
    ]
    rows.append(
        [
            f"the days, of {exam['days']}, that hold half of them",
            *(str(exam["half_days"][w]) for w in who),
        ]
    )
    return screen.costs.table_html(["", *(NAMES[w] for w in who)], rows)


def entered_table(exam: dict) -> str:
    """How often each rule enters of its own accord, above zero, and what that brought."""
    rows = []
    for rule, found in exam["trades"].items():
        rows += [
            [
                f"{NAMES[rule]}, enters of 10,000 looks",
                *(f"{1e4 * v:,.1f}" for v in exam["entered"][rule]),
            ],
            [f"{NAMES[rule]}, after cost, R", *along(found["own"]["net"])],
        ]
    return screen.costs.table_html(["", *spans()], rows)


def exam_section(record: dict, name: str) -> list[str]:
    exam = record[name]
    return [
        f"<h3>What a trade of the 1% each rule values most brought, {EXAMS[name]}</h3>",
        gains_svg(exam),
        (
            "<p class=note>After its cost, in R, with two errors either way. The horizons under "
            f"{ASKED[0]} minutes, whose cost is a large part of their moves, are in the "
            "table.</p>"
        ),
        gains_table(exam),
        f"<h3>Where they are, at {screen.label(ASKED)}, {EXAMS[name]}</h3>",
        traits_table(exam),
        f"<h3>What each rule enters of its own accord, {EXAMS[name]}</h3>",
        entered_table(exam),
    ]


def rules_section(record: dict) -> list[str]:
    return [
        "<h3>What moves the arbiter's trust, learned on both years</h3>",
        (
            "<p class=note>The first row is the simple rule's trust: of a promised move, the "
            "share that came. Each knob's row is what one usual swing of it adds to the "
            "arbiter's, and in brackets how many errors the days' own answer lies from none, "
            "or, for its trust when all is as usual, from the simple rule's.</p>"
        ),
        knobs_table(record["rules"]),
        "<h3>Where it trusts the tree more, does the tree keep more of its promise?</h3>",
        kept_panels(record),
        (
            "<p class=note>Across, the trust the arbiter gave; up, the share of its promise the "
            "tree kept, with two errors either way. Its looks are in ten equal parts, from the "
            "least trusted to the most. On the dashed line the tree keeps just the share it was "
            "trusted for.</p>"
        ),
    ]


def screen_section(record: dict) -> list[str]:
    stock = record["prices"]["stock"]
    return [
        f"<h2>The screen of {html.escape(record['run_utc'])} UTC</h2>",
        *(f"<p class=verdict>{html.escape(words)}</p>" for words in said(record)),
        (
            "<p class=note>One R is the worst moment the tree expected on the way: each trade "
            "is sized to risk the same. The round trip follows the day: a stock's is its usual "
            f"one × {stock['level']:.2f} × (VIX / {day_costs.USUAL:g})^{stock['power']:.2f}. "
            f"The tree is the screen's of {html.escape(record['tree'])} UTC. Only the first "
            "exam's sign and the one question decide; the rest is for information.</p>"
        ),
        *exam_section(record, "judged"),
        *rules_section(record),
        *exam_section(record, "first"),
    ]


def placebo_section(record: dict) -> list[str]:
    v = record["verdict"]
    if v["passed"]:
        found = (
            f"The placebo passed: of {v['checked']} measures on the random walks none reached "
            f"|t| {screen.PLACEBO_T:g}. The largest: {v['largest'][0]}, "
            f"t {screen.signed(v['largest'][1], 2)}."
        )
    else:
        found = (
            "The placebo failed, so the harness is wrong and nothing runs on real prices: "
            + "; ".join(f"{name} (t {screen.signed(t, 2)})" for name, t in v["reached"])
        )
    return [
        f"<h2>The placebo, on random walks, {html.escape(record['run_utc'])} UTC</h2>",
        f"<p class=verdict>{html.escape(found)}</p>",
        f"<h3>What a trade of the 1% each rule values most brought, {EXAMS['judged']}</h3>",
        gains_table(record["judged"]),
        f"<h3>And in {EXAMS['first']}</h3>",
        gains_table(record["first"]),
        *rules_section(record)[:3],
    ]


def page(folder: Path) -> str:
    """The page of the latest screen of the initiative, its placebo, and every look at 2018."""
    sections = [
        "<h1>The initiative: enter or wait</h1>",
        (
            "<p class=note>Step 4 of KUTBIT's tree. For every stock, minute and horizon: trust × "
            "the move the tree promises − the day's round trip, over the worst moment it "
            "expects. Above zero it enters, else it waits. The simple rule learns one trust for "
            "each band; the arbiter lets the situation raise or lower it. The question, set "
            f"before the run: at {html.escape(screen.label(ASKED))} ahead, does a trade of the "
            "1% the arbiter values most bring more, after its cost, than one of the simple "
            "rule's?</p>"
        ),
    ]
    latest = screen.latest(folder, "initiative")
    if latest is not None:
        sections += screen_section(json.loads(latest.read_text()))
    if (folder / "placebo-initiative.json").exists():
        sections += placebo_section(
            json.loads((folder / "placebo-initiative.json").read_text())
        )
    if latest is not None:
        judged = looks(folder)
        sections.append(
            f"<h2>Every run that has judged {screen.JUDGE_YEAR}: {len(judged)}</h2><ul>"
            + "".join(f"<li>{html.escape(stem)}</li>" for stem in judged)
            + "</ul>"
        )
    return (
        "<!doctype html>\n<html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width, initial-scale=1">'
        "<title>KUTBIT initiative</title>"
        f"<style>{screen.costs.STYLE}\n{screen.CHART_STYLE}\n{STYLE}</style></head>"
        "<body><main>"
        + "".join(sections)
        + "</main>"
        + screen.TIP_SCRIPT
        + "</body></html>\n"
    )


# --- the commands ---------------------------------------------------------------------------


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("smoke", "placebo", "screen"):
        raise SystemExit("usage: initiative_screen.py smoke|placebo|screen [DATA]")
    command = argv[0]
    data = Path(argv[1]) if len(argv) > 1 else screen.DATA
    folder = data / "kutbit" / "screen"
    code = fingerprint()  # of the code just loaded
    why = refusal(folder, command, code)
    if why:
        raise SystemExit(why)
    last = json.loads(screen.latest(folder, "screen").read_text())
    kept = screen.kept(folder, last["run_utc"], screen.net_harness.device())
    prices = day_costs.load(data)
    if command == "smoke":
        smoke(data, kept, last["tree"], prices)
        return
    stamp, started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M"), time.time()
    source = "real" if command == "screen" else "random"
    learn = screen.tables(data, source, screen.LEARN_YEARS)
    judge = screen.tables(data, source, (screen.JUDGE_YEAR,))
    record = screened(
        learn,
        judge,
        kept,
        last["tree"],
        prices,
        folder / f"folds-{source}.pt",
        trees_key(source, code),
        both=command == "placebo",
        # on the walks there is no record of the tree's losses to compare
        wanted=last["judged_loss"]["tree"] if command == "screen" else None,
    )
    record |= {
        "run_utc": stamp,
        "tree": last["run_utc"],
        "code": code,
        "seconds": time.time() - started,
    }
    if command == "placebo":
        record["verdict"] = verdict(record)
        path = write(folder, "placebo-initiative", record)
        passed = "passes" if record["verdict"]["passed"] else "FAILS"
        print(f"placebo: {passed} ({record['seconds']:.0f} s); {path}")
        return
    name = f"initiative-{stamp.replace(' ', '-').replace(':', '')}"
    path = write(folder, name, record)
    print(f"screen: done ({record['seconds']:.0f} s); {path}")
    for words in said(record):
        print(words)


if __name__ == "__main__":
    main(sys.argv[1:])
