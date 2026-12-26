"""The screen of the direction's view experts and their router (experts.py): step 2 of the
direction study, judged on days they never saw.

The new direction is half the tree's, `sized`, and half the experts'. Each half's lean, twice
its chance of up less one, is first divided by its usual size at that horizon, so that half
means half. The tree is the one the latest screen kept: it is not learned again, and nothing in
it changes. What is asked was set before the run:

1. One question of 2018: at 16 to 60 minutes ahead (ASKED), as one number, is the new direction
   ahead of `sized` in each day's correlation with the return, with a t of PROOF? If so it is
   the tree's direction from then on, and `sized` its ruler. If not, `sized` stays, the
   direction is polished no further, and the next step is the initiative.
2. The router has to earn its place before 2018 is looked at. On the learning years' last
   quarter, with experts that have not seen it, the same number is taken of the forecast shared
   out by the router and of the experts' plain mean; unless the router's is the higher, the
   plain mean stands for the experts.

Everything else the screen shows, each expert alone, each band, the strongest 1% after its own
cost, is for information and decides nothing.

The experts learn as the tree does (screen.learned_tree): an ensemble of a member for each of
SEEDS, on the rows of 2016-2017 before CHECK_FROM, for as many epochs, and in the way of WAYS,
as did best on the last quarter by the loss of their two mixtures; then again on all of
2016-2017 for that many.

The runs, each in data/llmenv with eight threads, after a screen on today's code:
- `smoke`: the random walks' first days through every step, timed. It shows no score.
- `placebo`: the same screen on the random walks, where nothing can be forecast, neither by
  experts learned on them nor by the tree kept, which never saw them. No correlation, no margin
  and no strongest 1% may reach |t| PLACEBO_T, or nothing runs on real prices.
- `screen`: on real prices, after a placebo that passed on today's code beside today's tree. It
  first checks that the tree kept gives the screen's own loss again. It looks at 2018 once
  more, so every run is kept, and it keeps the experts it learned.

The records, experts-<stamp>.json and placebo-experts.json, the experts, experts.pt, and the
page, experts.html, are in DATA/kutbit/screen. Neither this file nor experts.py is one of the
screen's CODE, so writing them leaves the screen's records valid.

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/experts_screen.py \\
        smoke|placebo|screen [DATA]
"""

import hashlib
import html
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import screen
import skill

from qfin_alphaguard.kutbit.features import SCALARS, WINDOW

HERE = Path(__file__).parent
CODE = ("experts.py", "experts_screen.py")  # beside the screen's own
ASKED = (16, 60)  # the horizons of the one question, as one number
# experts.py's names, written out here so that the page needs no PyTorch; a test compares them
EXPERTS = ("last5", "last30", "shape", "qqq", "line")
MIXTURES = ("mean", "routed")
# each pair whose margins are taken, the first over the second
PAIRS = (
    ("new", "sized"),
    ("routed", "mean"),
    ("routed", "sized"),
    ("mean", "sized"),
    *((who, "sized") for who in EXPERTS),
    ("new", "return"),
    ("new", "ruler"),
)
QUESTION = "new over sized"
ROUTER = "routed over mean"
SMOKE_DAYS = 6  # the smoke's first sessions of each year and of the check quarter
# how near, as a share, the kept tree's loss must come to the screen's record
CLOSE = 1e-5


# --- the forecasters ------------------------------------------------------------------------


class Part(screen.Subset):
    """Some of a feed's rows as a feed of their own, as screen.Subset gives them, with what the
    karne asks of a feed besides."""

    def __init__(self, feed, rows: np.ndarray):
        super().__init__(feed, rows)
        self.inputs = SimpleNamespace(
            batch=lambda index: feed.inputs.batch(self.rows[index])
        )
        self.cost, self.left = feed.cost[self.rows], feed.left[self.rows]

    def targets(self, index, hs):
        return self.feed.targets(self.rows[index], hs)


def leans_of(members: list[dict]) -> dict:
    """The leans of the experts' ensemble, each a forecaster giving only `z`, so that the karne
    judges it as it judges a return forecast: each expert's, and each of MIXTURES. One forecast
    a chunk serves them all."""
    import experts

    hs = screen.horizons()
    asked = screen.cached(lambda x, cost=None: experts.forecast(members, x, hs))

    def of(name):
        return lambda x, cost=None: {"z": experts.lean(asked(x, cost)[name])}

    return {name: of(name) for name in (*MIXTURES, *EXPERTS)}


def of_the_tree(kept: dict, device) -> dict:
    """What the tree and the ruler the screen kept forecast, each a forecaster giving only `z`:
    `sized`, the tree's direction, as the screen's own view of it; `return`, its return
    specialist; and `ruler`, the ridge's return."""
    forecaster = screen.tree_forecaster(kept["members"])
    # without the round trips, which only the judge reads
    asked = screen.cached(lambda x, cost=None: forecaster(x))
    ridge = screen.Ruler(kept["arrays"], device)
    return {
        "sized": screen.views_of(asked)["sized lean"],
        "return": lambda x, cost=None: {"z": asked(x, cost)["z"]},
        "ruler": lambda x, cost=None: {"z": ridge.forecast(x)["z"]},
    }


def usual_sizes(feed, rows: np.ndarray, forecasters: dict) -> dict:
    """How widely each forecaster's `z` spreads about its mean at each horizon, over the awake
    pairs of `rows`: its usual size there, [MOST]; one where it does not vary. No target is
    read."""
    import torch

    def zeros():
        return torch.zeros(screen.MOST, dtype=torch.float64, device=feed.device)

    n, sums, squares = zeros(), {}, {}
    with torch.no_grad():
        for _, _, index in screen.positions(rows, feed.device):
            x, _ = feed.inputs.batch(index)
            awake = screen.awake_at(feed, index)
            n += awake.sum(dim=0)
            for name, forecaster in forecasters.items():
                f = torch.where(awake, forecaster(x)["z"].double(), 0.0)
                sums[name] = sums.get(name, 0.0) + f.sum(dim=0)
                squares[name] = squares.get(name, 0.0) + (f * f).sum(dim=0)
    n = n.clamp(min=1)
    spread = {
        name: (squares[name] / n - (sums[name] / n) ** 2).clamp(min=0).sqrt()
        for name in forecasters
    }
    return {name: torch.where(s > 1e-12, s, 1.0) for name, s in spread.items()}


def half(first, second, sizes: tuple):
    """The mean of two forecasters' `z`, each first divided by its usual size at the horizon,
    `sizes`, so that neither counts for more by speaking louder."""

    def forecast(x, cost=None):
        a, b = first(x, cost)["z"].double(), second(x, cost)["z"].double()
        return {"z": (a / sizes[0] + b / sizes[1]) / 2}

    return forecast


def same_tree(judge, picked: np.ndarray, members: list[dict], wanted: dict) -> None:
    """The tree kept must give, on the judged sample, the losses the screen's record says its
    tree gave there, or the run stops: the tree, the rows or their scaling are not the
    screen's."""
    found = screen.sample_losses(judge, picked, screen.tree_logits(members))
    for part in ("z", "sized"):
        if not math.isclose(found[part], wanted[part], rel_tol=CLOSE):
            raise SystemExit(
                f"the tree kept is not the screen's: its {part} loss on the judged sample is "
                f"{found[part]:.6f}, the record's {wanted[part]:.6f}; run the screen again"
            )


# --- the one number -------------------------------------------------------------------------


def one_number(per_day: np.ndarray) -> dict:
    """Each day's mean over the horizons ASKED, then the days' mean and its t."""
    lo, hi = ASKED
    return skill.mean_and_t(
        screen.quiet_nan(np.nanmean, per_day[:, lo - 1 : hi], axis=1)
    )


def level(sums: dict, name: str) -> dict:
    """A forecaster's correlation with the return at the horizons ASKED, as one number."""
    return one_number(screen.per_day_correlation(sums, name, "z"))


def margin(sums: dict, a: str, b: str) -> dict:
    """How far `a`'s correlation with the return is ahead of `b`'s, day by day, at the horizons
    ASKED, as one number."""
    return one_number(
        screen.per_day_correlation(sums, a, "z")
        - screen.per_day_correlation(sums, b, "z")
    )


# --- learning -------------------------------------------------------------------------------


def quarter_losses(feed, rows: np.ndarray, ways: dict) -> dict:
    """The loss of each way's ensemble over the awake pairs of `rows` at every horizon: each
    expert's and each mixture's. `ways` maps a way of the weights to its members."""
    import experts
    import torch

    hs, names, pairs = screen.horizons(), (*EXPERTS, *MIXTURES), 0
    totals = {way: dict.fromkeys(names, 0.0) for way in ways}
    with torch.no_grad():
        for _, _, index in screen.positions(rows, feed.device):
            x, targets, _ = feed.batch(index, hs)
            n = int(targets["awake"].sum())
            pairs += n
            for way, members in ways.items():
                out = experts.forecast(members, x, hs)
                for name in names:
                    totals[way][name] += float(experts.sized(out[name], targets)) * n
    return {
        way: {name: total / pairs for name, total in found.items()}
        for way, found in totals.items()
    }


def kept_choice(losses: list[dict]) -> tuple[int, str]:
    """The epoch, counted from 1, and the way of WAYS whose two mixtures' losses add up to the
    least; a tie keeps the earlier epoch, and within an epoch the earlier way."""
    totals = {
        (epoch, way): sum(found[way][name] for name in MIXTURES)
        for epoch, found in enumerate(losses, start=1)
        for way in screen.WAYS
    }
    return min(totals, key=totals.get)  # the first of a tie


def chosen_mixture(feed, day: np.ndarray, members: list[dict], base: dict, log) -> dict:
    """Which of MIXTURES stands for the experts, on the rows of the check quarter, `feed`, by
    experts that have not seen it: the router's if its number (level) is above the plain
    mean's, else the plain mean. Both numbers and the margin are kept beside it."""
    leans = leans_of(members)
    # no signal is traded on the quarter, so none is strong enough
    never = {"strongest": np.full(screen.MOST, np.inf), "tenths": {}}
    sums, _, _ = screen.judged(
        feed,
        day,
        {name: leans[name] for name in MIXTURES},
        dict.fromkeys(MIXTURES, never),
        base,
        log,
    )
    found = {name: level(sums, name) for name in MIXTURES}
    ahead = margin(sums, "routed", "mean")
    return found | {
        ROUTER: ahead,
        "kept": "routed" if ahead["mean"] > 0 else "mean",
    }


def learned_experts(
    feed,
    check: np.ndarray,
    day: np.ndarray,
    base: dict,
    epochs: int,
    log=print,
    clock: dict | None = None,
) -> tuple[list[dict], dict]:
    """The experts' ensemble, learned as screen.learned_tree teaches the tree's; `check` marks
    the learning rows from CHECK_FROM on and `day` gives each row's session.

    Each member first learns on the rows before the quarter, all of them one epoch at a time,
    for at most `epochs`. After each epoch the ensemble's losses on the quarter are taken in
    both of WAYS. Once PATIENCE epochs in a row bring no new least sum of the two mixtures',
    they stop. The epoch and way of the least are kept; the ensemble as it then stood, before
    it had seen the quarter, says which mixture stands for the experts (chosen_mixture). Then
    each member learns again on all the learning rows for the epochs kept. The judged year is
    not looked at. `clock` gets the seconds of each step."""
    import experts

    before, quarter = np.flatnonzero(~check), np.flatnonzero(check)
    if not len(before) or not len(quarter):
        raise ValueError(
            f"the learning rows must hold days before {screen.CHECK_FROM} and after"
        )
    losses, states, started, looked = [], [], time.time(), 0.0
    learnings = [
        experts.learning(screen.Subset(feed, before), screen.DECAY, seed)
        for seed in screen.SEEDS
    ]
    for steps in learnings:
        next(steps)  # the weights as they start
    least, since = math.inf, 0
    for epoch in range(1, epochs + 1):
        stood = [next(steps) for steps in learnings]
        began = time.time()
        states.append(
            {
                way: [screen.copied(each[i]) for each in stood]
                for i, way in enumerate(screen.WAYS)
            }
        )
        losses.append(quarter_losses(feed, quarter, states[-1]))
        looked += time.time() - began
        totals = {
            way: sum(found[name] for name in MIXTURES)
            for way, found in losses[-1].items()
        }
        log(
            f"  the experts: epoch {epoch} of at most {epochs} on the rows before "
            f"{screen.CHECK_FROM} ({time.time() - started:.0f} s), their mixtures' loss on "
            "the quarter "
            + ", ".join(f"{way} {total:.5f}" for way, total in totals.items())
        )
        if min(totals.values()) < least:
            least, since = min(totals.values()), 0
        else:
            since += 1
            if since >= screen.PATIENCE:
                break
    chose = time.time() - started - looked
    kept, way = kept_choice(losses)
    began = time.time()
    mixture = chosen_mixture(
        Part(feed, quarter), day[quarter], states[kept - 1][way], base, log
    )
    mixed = time.time() - began
    log(
        f"  the experts: epoch {kept} of {len(losses)} kept, their {way} weights; on the "
        f"quarter the router's number is {mixture['routed']['mean']:.5f} and the plain "
        f"mean's {mixture['mean']['mean']:.5f}, so "
        + ("the router" if mixture["kept"] == "routed" else "the plain mean")
        + f" stands for them ({mixed:.0f} s); they learn again on all the rows"
    )
    began = time.time()
    members = []
    for seed in screen.SEEDS:
        steps = experts.learning(feed, screen.DECAY, seed)
        next(steps)
        for _ in range(kept):
            stood = next(steps)
        members.append(screen.copied(stood[screen.WAYS.index(way)]))
    if clock is not None:
        clock |= {
            "choose": chose,
            "check": looked,
            "mixture": mixed,
            "refit": time.time() - began,
        }
    return members, {
        "seeds": list(screen.SEEDS),
        "epochs": kept,
        "way": way,
        "run": len(losses),
        "check": losses,
        "mixture": mixture,
    }


# --- whom the router hears ------------------------------------------------------------------


def situations(feed, index, x) -> dict:
    """Which of the rows `index`, whose inputs are `x`, are in each situation the page shows
    the router's shares in, [rows] of booleans each."""
    vix = x[:, WINDOW * len(screen.CHANNELS) + SCALARS.index("vix")]
    left, minute = feed.left[index], feed.inputs.minute[index]
    return {
        "every row": left >= 0,
        "the first hour": minute < 60,
        "the last hour": left < 60,
        "the VIX above its usual": vix > 0,
        "the VIX below its usual": vix <= 0,
    }


def shares_of(feed, rows: np.ndarray, members: list[dict]) -> dict:
    """The router's mean share of each expert over the awake pairs of `rows`, the experts in
    order: in each band (`bands`), and in each of `situations` at the horizons ASKED
    (`situations`)."""
    import experts
    import torch

    hs, sums, pairs = screen.horizons(), {}, {}
    with torch.no_grad():
        for _, _, index in screen.positions(rows, feed.device):
            x, _ = feed.inputs.batch(index)
            awake = screen.awake_at(feed, index)
            share = experts.forecast(members, x, hs)["share"].double()
            for name, inside in situations(feed, index, x).items():
                mine = (awake & inside[:, None]).double()
                pairs[name] = pairs.get(name, 0.0) + mine.sum(dim=0)
                sums[name] = sums.get(name, 0.0) + (share * mine[:, :, None]).sum(dim=0)

    def mean(name: str, lo: int, hi: int) -> list[float]:
        n = float(pairs[name][lo - 1 : hi].sum())
        whole = sums[name][lo - 1 : hi].sum(dim=0)
        return [float(v) / n if n else math.nan for v in whole]

    return {
        "experts": list(EXPERTS),
        "bands": [mean("every row", lo, hi) for lo, hi in screen.BANDS],
        "situations": {name: mean(name, *ASKED) for name in sums},
    }


# --- the screen -----------------------------------------------------------------------------


def screened(
    learn_tables,
    judge_tables,
    kept: dict,
    epochs: int = screen.EPOCHS,
    wanted: dict | None = None,
    log=print,
) -> tuple[dict, dict]:
    """The screen on rows already loaded: the experts learned on the first, and judged on the
    second beside the tree `kept`. Given `wanted`, the losses the screen's record says its tree
    gave on the judged sample, the tree must give them again. Returns the record, and what was
    learned."""
    screen.checked_bands()
    device = screen.net_harness.device()
    screen.gpu_peak(device, reset=True)
    timing, began = {}, time.time()
    learn, judge = screen.feeds(learn_tables, judge_tables)
    timing["load"] = time.time() - began
    log(f"  {learn.count:,} learning rows and {judge.count:,} judged rows on {device}")
    picked = screen.sample(judge.count, screen.SAMPLE)
    if wanted is not None:
        same_tree(judge, picked, kept["members"], wanted)
        log("  the tree kept gives the screen's own losses again")
    base = {c: kept["arrays"][f"base_{c}"] for c in screen.CHANCES}
    day = learn_tables[0]["day"]
    check = day >= screen.CHECK_FROM.toordinal()
    members, chosen = learned_experts(learn, check, day, base, epochs, log, timing)

    began = time.time()
    leans, theirs = leans_of(members), of_the_tree(kept, device)
    stands = leans[chosen["mixture"]["kept"]]
    sizes = usual_sizes(
        learn,
        screen.sample(learn.count, screen.SAMPLE),
        {"sized": theirs["sized"], "experts": stands},
    )
    timing["sizes"] = time.time() - began
    forecasters = {
        "new": half(theirs["sized"], stands, (sizes["sized"], sizes["experts"])),
        "sized": theirs["sized"],
        "routed": leans["routed"],
        "mean": leans["mean"],
        **{who: leans[who] for who in EXPERTS},
        "return": theirs["return"],
        "ruler": theirs["ruler"],
    }
    began = time.time()
    cut = {name: screen.cuts(judge, picked, f) for name, f in forecasters.items()}
    timing["cuts"] = time.time() - began
    began = time.time()
    sums, tenths, _ = screen.judged(
        judge, judge_tables[0]["day"], forecasters, cut, base, log
    )
    timing["karne"] = time.time() - began
    began = time.time()
    shares = shares_of(judge, picked, members)
    timing["shares"] = time.time() - began
    kept_sizes = {name: s.cpu().numpy().tolist() for name, s in sizes.items()}
    record = {
        "settings": settings(epochs),
        "rows": {
            "learning": learn.count,
            "judged": judge.count,
            "before": int((~check).sum()),
            "quarter": int(check.sum()),
        },
        "experts": chosen,
        "sizes": kept_sizes,
        "asked": {
            "levels": {name: level(sums, name) for name in forecasters},
            "margins": {f"{a} over {b}": margin(sums, a, b) for a, b in PAIRS},
        },
        "karne": screen.karne_of(sums, tenths, list(forecasters), list(PAIRS)),
        "shares": shares,
        "timing": timing,
        "gpu_peak_gb": screen.gpu_peak(device),
    }
    return record, {
        "members": members,
        "mixture": chosen["mixture"]["kept"],
        "sizes": kept_sizes,
    }


def settings(epochs: int) -> dict:
    import experts

    return {
        "learn": list(screen.LEARN_YEARS),
        "judge": screen.JUDGE_YEAR,
        "asked": list(ASKED),
        "proof": screen.PROOF,
        "floor": experts.FLOOR,
        "seeds": list(screen.SEEDS),
        "epochs": epochs,
        "patience": screen.PATIENCE,
        "ways": list(screen.WAYS),
        "check_from": screen.CHECK_FROM.isoformat(),
        "decay": screen.DECAY,
        "bands": [list(b) for b in screen.BANDS],
        "strongest": screen.STRONGEST,
        "sample": screen.SAMPLE,
    }


def answered(record: dict) -> bool:
    """Whether the one question was answered yes: the new direction ahead of `sized` at the
    horizons ASKED with a t of PROOF. A t that is not a number is a no."""
    t = record["asked"]["margins"][QUESTION]["t"]
    return t is not None and math.isfinite(t) and t >= screen.PROOF


def verdict(record: dict) -> dict:
    """The placebo's verdict on random walks: nothing may reach |t| PLACEBO_T. Asked are, for
    the new direction, `sized`, both mixtures and each expert, each day's correlation with the
    return in each band and, on the earning side, the strongest 1% after its cost; the margins
    of the new direction over `sized` and of the router over the plain mean in each band; and
    both margins as the one number. A t that is not a number has not reached."""
    f, m = record["karne"]["forecasters"], record["karne"]["margins"]
    checks = []
    for name in ("new", "sized", *MIXTURES, *EXPERTS):
        for band, found in zip(screen.BANDS, f[name]["z"]["corr_bands"], strict=True):
            checks.append(
                (
                    f"{name}, each day's correlation, {screen.label(band)}",
                    found["t"],
                    2,
                )
            )
        for band, found in zip(
            screen.BANDS, f[name]["strongest"]["bands"], strict=True
        ):
            checks.append(
                (
                    f"{name}, the strongest 1% after cost, {screen.label(band)}",
                    found["t"],
                    1,
                )
            )
    for pair in (QUESTION, ROUTER):
        for band, found in zip(screen.BANDS, m[pair]["z"]["bands"], strict=True):
            checks.append((f"{pair}, {screen.label(band)}", found["t"], 2))
        checks.append(
            (
                f"{pair}, {screen.label(ASKED)} as one number",
                record["asked"]["margins"][pair]["t"],
                2,
            )
        )
    finite = [c for c in checks if c[1] is not None and math.isfinite(c[1])]
    reached = [
        c for c in finite if (abs(c[1]) if c[2] == 2 else c[1]) >= screen.PLACEBO_T
    ]
    largest = max(
        (c for c in finite if c[2] == 2),
        key=lambda c: abs(c[1]),
        default=("none", math.nan, 2),
    )
    return {
        "passed": not reached,
        "reached": [[c[0], c[1]] for c in reached],
        "largest": [largest[0], largest[1]],
        "checked": len(checks),
    }


# --- what is kept between runs --------------------------------------------------------------


def fingerprint() -> dict:
    """The SHA-256 of each file of the screen's CODE and of this one's."""
    return screen.fingerprint() | {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in CODE
    }


def refusal(folder: Path, command: str, code: dict) -> str | None:
    """Why `command` may not run yet, or None. All wait for a screen on today's code, whose
    tree, with its `sized` head, and ruler are kept; the screen also for the experts' own
    placebo, passed on today's code beside that tree."""
    why = screen.refusal(folder, "experts", {k: code[k] for k in screen.CODE})
    if why:
        return why
    last = json.loads(screen.latest(folder, "screen").read_text())
    if "sized lean" not in last["karne"]["forecasters"]:
        return "the latest screen's tree has no sized direction; run the screen again"
    if command != "screen":
        return None
    placebo = folder / "placebo-experts.json"
    if not placebo.exists():
        return "run the experts' placebo first"
    record = json.loads(placebo.read_text())
    if not record["verdict"]["passed"]:
        return (
            "the experts' placebo failed; nothing runs on real prices until it passes"
        )
    if screen.changed(record, code):
        return (
            f"the experts' placebo ran on other code ({', '.join(screen.changed(record, code))}"
            " changed since); run it again"
        )
    if record["tree"] != last["run_utc"]:
        return "the experts' placebo ran beside another screen's tree; run it again"
    return None


def keep(folder: Path, stamp: str, learned: dict, tree_stamp: str) -> None:
    """The experts the screen learned, with what makes the new direction of them and the tree:
    the mixture that stands for them and each half's usual size at each horizon."""
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    members = [
        {k: v.detach().cpu() for k, v in params.items()}
        for params in learned["members"]
    ]
    torch.save(
        {
            "stamp": stamp,
            "tree": tree_stamp,
            "members": members,
            "mixture": learned["mixture"],
            "sizes": learned["sizes"],
        },
        folder / "experts.pt",
    )


def looks(folder: Path) -> list[str]:
    """Every run that has judged 2018 for the tree, the oldest first."""
    prefixes = ("screen", "without-qqq", "members", "experts")
    found = [p.stem for prefix in prefixes for p in folder.glob(f"{prefix}-*.json")]
    return sorted(found, key=lambda stem: stem[-15:])  # by its stamp, 2026-12-25-1648


def write(folder: Path, name: str, record: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(screen.net_harness.plain(record)))
    path = folder / "experts.html"
    path.write_text(page(folder))
    return path


# --- the smoke ------------------------------------------------------------------------------


def work_of(rows: dict, run: int, kept: int) -> dict:
    """What each step reads, when the experts learn `run` epochs on the rows before the quarter
    and keep `kept`: some rows, or rows for some epochs, or a set number of rows."""
    return {
        "load": rows["learning"] + rows["judged"],
        "choose": rows["before"] * run,
        "check": rows["quarter"] * run,
        "mixture": rows["quarter"],
        "refit": rows["learning"] * kept,
        "sizes": min(screen.SAMPLE, rows["learning"]),
        "cuts": min(screen.SAMPLE, rows["judged"]),
        "karne": rows["judged"],
        "shares": min(screen.SAMPLE, rows["judged"]),
    }


def estimates(t: dict, rows: dict, learned: dict, full: dict) -> tuple[float, float]:
    """A full run's seconds from a smaller one's steps `t` on its `rows`, its experts having
    learned and kept the epochs `learned` says: if the first epoch is kept, so that PATIENCE
    more are learned, and if all EPOCHS are learned and kept."""
    smaller = work_of(rows, learned["run"], learned["epochs"])
    first = work_of(full, min(screen.EPOCHS, 1 + screen.PATIENCE), 1)
    every = work_of(full, screen.EPOCHS, screen.EPOCHS)
    return screen.estimated(t, smaller, first), screen.estimated(t, smaller, every)


def smoke(data: Path, kept: dict, log=print) -> dict:
    """Every step on the random walks' first SMOKE_DAYS sessions of each year and of the check
    quarter, one epoch, timed; and how long a full run would take."""
    began = time.time()
    learn_tables = screen.tables(data, "random", screen.LEARN_YEARS, SMOKE_DAYS)
    judge_tables = screen.tables(data, "random", (screen.JUDGE_YEAR,), SMOKE_DAYS)
    read = time.time() - began  # the whole years are read, as in a full run
    record, _ = screened(learn_tables, judge_tables, kept, epochs=1, log=log)
    walks = screen.net_data.folder(data, "random")
    day = np.concatenate(
        [np.load(walks / f"{year}.npz")["day"] for year in screen.LEARN_YEARS]
    )
    quarter = int((day >= screen.CHECK_FROM.toordinal()).sum())
    judged = screen.net_data.manifest(data, "random")[str(screen.JUDGE_YEAR)]["rows"]
    full = {
        "learning": len(day),
        "judged": judged,
        "before": len(day) - quarter,
        "quarter": quarter,
    }
    t, rows = record["timing"], record["rows"]
    fewest, most = (read + e for e in estimates(t, rows, record["experts"], full))
    log(
        f"smoke: {rows['learning']:,} learning rows ({rows['quarter']:,} in the check "
        f"quarter) and {rows['judged']:,} judged; read {read:.0f} s, "
        + ", ".join(f"{k} {v:.1f} s" for k, v in t.items())
        + f"; a full run about {fewest / 60:.0f} min if one epoch is kept, "
        f"{most / 60:.0f} if all {screen.EPOCHS} are"
        + (
            ""
            if record["gpu_peak_gb"] is None
            else f"; GPU peak {record['gpu_peak_gb']:.1f} GB"
        )
    )
    return record | {"estimate_s": [fewest, most]}


# --- the page -------------------------------------------------------------------------------

NAMES = {
    "new": "the new direction: half sized, half the experts",
    "sized": "sized, the tree's direction",
    "routed": "the experts through the router",
    "mean": "the experts' plain mean",
    "last5": "the last 5 minutes",
    "last30": "the last 30 minutes",
    "shape": "the 120 minutes' shape",
    "qqq": "against QQQ",
    "line": "the straight line",
    "return": "the tree's return specialist",
    "ruler": "the ridge's return",
}
SHORT = {  # as the strips name them
    QUESTION: "the new direction",
    ROUTER: "the router, over the mean",
    "routed over sized": "the experts, routed",
    "mean over sized": "the experts' plain mean",
    **{f"{who} over sized": NAMES[who] for who in EXPERTS},
}


def said(record: dict) -> str:
    """The answer to the one question, in words, and what follows from it."""
    levels = record["asked"]["levels"]
    m = record["asked"]["margins"][QUESTION]
    found = (
        f"At {screen.label(ASKED)}, as one number, the new direction's correlation with the "
        f"return is {screen.signed(levels['new']['mean'], 4)} and sized's "
        f"{screen.signed(levels['sized']['mean'], 4)}: a margin of "
        f"{screen.signed(m['mean'], 4)}, t {screen.signed(m['t'], 2)}. "
    )
    if answered(record):
        return found + (
            f"That reaches the t of {screen.PROOF:g} set before the run: the new direction is "
            "the tree's from here on, and sized its ruler."
        )
    return found + (
        f"That does not reach the t of {screen.PROOF:g} set before the run: sized stays, and "
        "the next step is the initiative."
    )


def router_said(chosen: dict) -> str:
    """Whether the router earned its place on the quarter, in words."""
    m = chosen["mixture"]
    numbers = (
        f"On the learning years' last quarter the same number is "
        f"{screen.signed(m['routed']['mean'], 4)} through the router and "
        f"{screen.signed(m['mean']['mean'], 4)} for the plain mean (margin "
        f"{screen.signed(m[ROUTER]['mean'], 4)}, t {screen.signed(m[ROUTER]['t'], 1)}), so "
    )
    if m["kept"] == "routed":
        return numbers + "the router earned its place."
    return numbers + "the router is dropped and the plain mean stands for the experts."


def numbers_table(record: dict) -> str:
    """Each forecaster's correlation with the return and each pair's margin, at the horizons
    ASKED as one number and in each band."""
    k, asked = record["karne"], record["asked"]
    head = ["", screen.label(ASKED), *(screen.label(b) for b in screen.BANDS)]
    levels = [
        [
            NAMES[name],
            screen.with_t(asked["levels"][name]),
            *(screen.with_t(b) for b in k["forecasters"][name]["z"]["corr_bands"]),
        ]
        for name in NAMES
    ]
    margins = [
        [
            f"{a} over {b}",
            *screen.counted(k["margins"][f"{a} over {b}"]["z"]),
            screen.with_t(asked["margins"][f"{a} over {b}"]),
            *(screen.with_t(x) for x in k["margins"][f"{a} over {b}"]["z"]["bands"]),
        ]
        for a, b in PAIRS
    ]
    return (
        "<h3>Each day's correlation with the return</h3>"
        + screen.costs.table_html(head, levels)
        + "<h3>The margins, day by day, with the horizons each is ahead at, neither and "
        "behind</h3>"
        + screen.costs.table_html(
            ["", "ahead", "neither", "behind", *head[1:]], margins
        )
    )


def shares_table(found: dict) -> str:
    """The router's mean share of each expert, in each band and in each situation."""
    head = ["", *(NAMES[who] for who in found["experts"])]
    rows = [
        [f"every row, {screen.label(band)}", *(f"{v:.0%}" for v in shares)]
        for band, shares in zip(screen.BANDS, found["bands"], strict=True)
    ] + [
        [f"{name}, {screen.label(ASKED)}", *(f"{v:.0%}" for v in shares)]
        for name, shares in found["situations"].items()
    ]
    return screen.costs.table_html(
        head, [[c.replace("nan%", "—") for c in row] for row in rows]
    )


def screen_section(record: dict) -> list[str]:
    k, chosen = record["karne"], record["experts"]
    margins = {pair: k["margins"][pair]["z"] for pair in SHORT}
    lines = {
        screen.WAY_NAMES[way]: [
            sum(e[way][name] for name in MIXTURES) for e in chosen["check"]
        ]
        for way in screen.WAYS
    }
    return [
        f"<h2>The screen of {html.escape(record['run_utc'])} UTC</h2>",
        f"<p class=verdict>{html.escape(said(record))}</p>",
        f"<p>{html.escape(router_said(chosen))}</p>",
        (
            f"<p class=note>An ensemble of {len(chosen['seeds'])} seeds, epoch "
            f"{chosen['epochs']} of {chosen['run']} kept, judged on {k['days']} days of "
            f"{record['settings']['judge']} beside the tree of the screen of "
            f"{html.escape(record['tree'])} UTC. Only the one question decides; the rest is "
            "for information.</p>"
        ),
        numbers_table(record),
        "<h3>At each horizon: the margin over sized, and the router's over the mean</h3>",
        screen.strip_svg(margins, SHORT, "margins at each horizon", SHORT),
        "<h3>The strongest 1% of each horizon's forecasts, after their own cost</h3>",
        screen.strongest_table(k, list(NAMES)),
        "<h3>Whom the router hears: each expert's mean share</h3>",
        (
            f"<p class=note>Every expert keeps at least "
            f"{record['settings']['floor']:.0%}; equal shares are "
            f"{1 / len(EXPERTS):.0%}.</p>"
        ),
        shares_table(record["shares"]),
        "<h3>The two mixtures' loss on the last quarter, epoch by epoch</h3>",
        screen.curve_svg(
            lines,
            kept=(chosen["epochs"], screen.WAY_NAMES[chosen["way"]]),
            what="the mixtures' loss",
        ),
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
        numbers_table(record),
    ]


def page(folder: Path) -> str:
    """The page of the latest screen of the experts, their placebo, and every look at 2018."""
    sections = [
        "<h1>The direction's view experts and their router</h1>",
        (
            "<p class=note>Step 2 of the direction study. Five small experts each see a part of "
            "the same inputs, and a router shares the forecast out among them. The question, "
            f"set before the run: at {html.escape(screen.label(ASKED))} ahead, as one number, "
            "is half sized and half the experts ahead of sized alone?</p>"
        ),
    ]
    latest = screen.latest(folder, "experts")
    if latest is not None:
        sections += screen_section(json.loads(latest.read_text()))
    if (folder / "placebo-experts.json").exists():
        sections += placebo_section(
            json.loads((folder / "placebo-experts.json").read_text())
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
        "<title>KUTBIT view experts</title>"
        f"<style>{screen.costs.STYLE}\n{screen.CHART_STYLE}</style></head>"
        "<body><main>"
        + "".join(sections)
        + "</main>"
        + screen.TIP_SCRIPT
        + "</body></html>\n"
    )


# --- the commands ---------------------------------------------------------------------------


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("smoke", "placebo", "screen"):
        raise SystemExit("usage: experts_screen.py smoke|placebo|screen [DATA]")
    command = argv[0]
    data = Path(argv[1]) if len(argv) > 1 else screen.DATA
    folder = data / "kutbit" / "screen"
    code = fingerprint()  # of the code just loaded
    why = refusal(folder, command, code)
    if why:
        raise SystemExit(why)
    last = json.loads(screen.latest(folder, "screen").read_text())
    kept = screen.kept(folder, last["run_utc"], screen.net_harness.device())
    if command == "smoke":
        smoke(data, kept)
        return
    stamp, started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M"), time.time()
    source = "real" if command == "screen" else "random"
    learn = screen.tables(data, source, screen.LEARN_YEARS)
    judge = screen.tables(data, source, (screen.JUDGE_YEAR,))
    # on the walks there is no record of the tree's losses to compare
    wanted = last["judged_loss"]["tree"] if command == "screen" else None
    record, learned = screened(learn, judge, kept, wanted=wanted)
    record |= {
        "run_utc": stamp,
        "tree": last["run_utc"],
        "code": code,
        "seconds": time.time() - started,
    }
    if command == "placebo":
        record["verdict"] = verdict(record)
        path = write(folder, "placebo-experts", record)
        passed = "passes" if record["verdict"]["passed"] else "FAILS"
        print(f"placebo: {passed} ({record['seconds']:.0f} s); {path}")
        return
    keep(folder, stamp, learned, last["run_utc"])
    name = f"experts-{stamp.replace(' ', '-').replace(':', '')}"
    path = write(folder, name, record)
    print(f"screen: done ({record['seconds']:.0f} s); {path}")
    print(said(record))


if __name__ == "__main__":
    main(sys.argv[1:])
