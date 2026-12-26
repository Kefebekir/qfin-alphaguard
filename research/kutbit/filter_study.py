"""Would a filter before the direction's eye cut its noise? Efe's question of 26 December 2026,
asked with the ridge.

Of the 971 inputs, each taken alone over 2016-2017, 118 went with the move apart from QQQ 16 to
60 minutes ahead beyond a |t| of 2, and 82 of the 118 are in the window's last 30 minutes
(input_count.py). What a model learns from the others may be mostly noise. Three ridges of the
same rows ask whether choosing helps:

- `all`: on every input, as the tree's ruler sees.
- `last30`: on what the view expert of that name sees, the last 30 minutes and the scalars. A
  filter set by hand.
- `knobs`: on every input, through a filter it learns: a knob for each channel in each ten
  minutes of the window and one for each scalar, 107 in all. A knob multiplies its inputs, and
  the knobs and the weights behind them have a price, so a knob that does not earn its price
  closes, at exactly zero (`settled`).

Each has one dial, the ridge's penalty or the knobs' price. It is chosen on 2016's last quarter by
fits on the rows before it; then each learns again on all of 2016 and is judged on 2017, day by
day. Only rows with an hour left count, so that every horizon asked has the same rows.

Set before the run:
1. One question: on 2017, at 16 to 60 minutes ahead (ASKED), as one number, is `knobs` ahead of
   `all` in each day's correlation with the return, with a t of PROOF?
2. If so, the direction's experts get a filter when they are next taught: the knobs if they are
   ahead of `last30` too, the simple cut if they are not. If not, they keep every input.
3. The rest of the page is for information.

2018 is not read. 2017 is not untouched, since the count above had read it: a yes is a reason to
go on, not a proof.

One command runs the placebo, the same study on the random walks, and then the real prices, which
are not read unless no correlation and no margin on the walks reached |t| PLACEBO_T:

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/filter_study.py [DATA]

The records, placebo.json and study-<stamp>.json, and the page, filter.html, are in
DATA/kutbit/filter.
"""

import html
import json
import math
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import screen
import skill

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS, WINDOW

LEARN_YEAR, JUDGE_YEAR = 2016, 2017
CHECK_FROM = date(2016, 10, 1)  # the quarter that chooses each dial
ASKED = (16, 60)  # the horizons of the one question
HORIZONS = tuple(range(ASKED[0], ASKED[1] + 1))
BANDS = ((16, 30), (31, 60))  # for information
ARMS = ("all", "last30", "knobs")
PAIRS = (("knobs", "all"), ("knobs", "last30"), ("last30", "all"))
QUESTION = "knobs over all"
BLOCK = 10  # the minutes of the window behind one knob
HAND = 30  # the minutes `last30` keeps
# the ridge's dial, on the inputs' correlation matrix
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
# the knobs': their price as a share of the least one that closes them all on the rows they learn
# from. More rows hold less chance and so a lower closing price: a price carried over as a number
# from fewer rows could close every knob
PRICES = tuple(0.7**k for k in range(1, 13))
# the knobs' weights are settled once no sweep over them moves a pull by more than this; the
# inputs' covariances with the move are about a thousand times as large
SETTLED = 1e-6
SWEEPS = 20_000
PROOF, PLACEBO_T = screen.PROOF, screen.PLACEBO_T


# --- the filters ----------------------------------------------------------------------------


def knobs() -> dict:
    """Each knob's name and the inputs it multiplies: a channel's ten minutes, or a scalar."""
    width = len(CHANNELS)
    found = {}
    for c, channel in enumerate(CHANNELS):
        for start in range(0, WINDOW, BLOCK):
            ago = WINDOW - start - BLOCK
            found[f"{channel} {ago}-{ago + BLOCK - 1}"] = np.arange(
                start * width + c, (start + BLOCK) * width + c, width
            )
    for k, name in enumerate(SCALARS):
        found[name] = np.array([WINDOW * width + k])
    return found


def by_hand() -> np.ndarray:
    """The inputs `last30` keeps: the window's last HAND minutes and the scalars."""
    return np.arange((WINDOW - HAND) * len(CHANNELS), screen.INPUTS)


def one_scale(m: skill.Moments) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The inputs' correlation matrix; their covariances with each horizon's move, over their
    spreads, as skill.fit standardises them; and one over each spread. An input that never
    varies is zero in all three."""
    mean = m.s / m.n
    cov = m.q / m.n - np.outer(mean, mean)
    spread = np.sqrt(np.clip(np.diag(cov), 0, None))
    live = spread > 1e-9
    over = np.where(live, 1 / np.where(live, spread, 1.0), 0.0)
    cross = (m.r / m.n - np.outer(mean, m.t / m.n)) * over[:, None]
    return cov * np.outer(over, over), cross, over


def settled(corr, left, b, parts: list, reach: list, price: float) -> None:
    """The weights `b` at `price`, found in place from the ones given, with `left`, what they
    leave unexplained: `cross` less corr @ b.

    With a knob w on a group's inputs and weights A behind it, the forecast's weights are b = wA,
    and the study makes half the mean square error plus price / 2 · Σ √k (w² + |A|²) smallest, k
    the group's inputs. For a given b the cheapest split is w = |A| = √|b|, which leaves
    price · Σ √k |b|: the group lasso (Yuan and Lin 2006). It is solved a group at a time, the
    others held: `pull` is what the group would explain by itself, times `reach`, the most its
    own inputs repeat one another; a pull below the price closes the knob, and one above it
    gives weights shorter by the price (Yang and Zou 2015)."""
    for _ in range(SWEEPS):
        moved = 0.0
        for part, most in zip(parts, reach, strict=True):
            if most <= 0:
                continue  # inputs that never vary
            pull = left[part] + most * b[part]
            size = np.linalg.norm(pull)
            toll = price * math.sqrt(part.stop - part.start)
            new = pull * (1 - toll / size) / most if size > toll else 0.0 * pull
            step = new - b[part]
            if step.any():
                left -= corr[:, part] @ step
                b[part] = new
                moved = max(moved, most * float(np.abs(step).max()))
        if moved < SETTLED:
            return
    raise RuntimeError(f"the knobs did not settle in {SWEEPS} sweeps at {price:g}")


def filtered(m: skill.Moments, prices) -> list[skill.Ridge]:
    """The knobs' forecast at each of `prices`, the dearest first: each is found from the one
    before it."""
    corr, cross, over = one_scale(m)
    groups = list(knobs().values())
    order = np.concatenate(groups)  # each knob's inputs side by side
    ends = np.cumsum([len(g) for g in groups])
    parts = [slice(end - len(g), end) for g, end in zip(groups, ends, strict=True)]
    corr = corr[np.ix_(order, order)]
    reach = [float(np.linalg.eigvalsh(corr[part, part])[-1]) for part in parts]
    left, b, found = cross[order], np.zeros_like(cross), []
    for price in prices:
        settled(corr, left, b, parts, reach, price)
        beta = np.zeros_like(b)
        beta[order] = b
        beta *= over[:, None]
        found.append(skill.Ridge((m.t - m.s @ beta) / m.n, beta))
    return found


def closing_price(m: skill.Moments) -> float:
    """The least price at which every knob is closed."""
    _, cross, _ = one_scale(m)
    return max(
        float(np.linalg.norm(cross[g])) / math.sqrt(len(g)) for g in knobs().values()
    )


def openings(m: skill.Moments, ridge: skill.Ridge) -> dict:
    """How far each knob is open, √|b| on the inputs' own scale, as a share of the widest."""
    _, _, over = one_scale(m)
    b = ridge.beta * np.where(over > 0, 1 / np.where(over > 0, over, 1.0), 0.0)[:, None]
    size = {name: math.sqrt(np.linalg.norm(b[g])) for name, g in knobs().items()}
    widest = max(size.values())
    return {name: s / widest if widest > 0 else 0.0 for name, s in size.items()}


def fits(arm: str, m: skill.Moments, dials) -> list[skill.Ridge]:
    """An arm's forecast at each setting of its dial. Below a share of one, one knob at least is
    open."""
    if arm == "knobs":
        closing = closing_price(m)
        return filtered(m, [closing * share for share in dials])
    seen = np.arange(screen.INPUTS) if arm == "all" else by_hand()
    part = skill.Moments(m.n, m.s[seen], m.q[np.ix_(seen, seen)], m.r[seen], m.t)
    found = []
    for penalty in dials:
        ridge = skill.fit(part, penalty)
        beta = np.zeros_like(m.r)
        beta[seen] = ridge.beta
        found.append(skill.Ridge(ridge.intercept, beta))
    return found


# --- the rows -------------------------------------------------------------------------------


def asked_rows(feed) -> np.ndarray:
    """The rows whose session goes on for every horizon asked."""
    return np.flatnonzero(feed.left.cpu().numpy() >= HORIZONS[-1] - 1)


def moments_of(feed, rows: np.ndarray) -> skill.Moments:
    running = screen.Running(screen.INPUTS, len(HORIZONS), feed.device)
    for _, _, index in screen.positions(rows, feed.device):
        x, _ = feed.inputs.batch(index)
        running.add(x.double(), feed.targets(index, HORIZONS)["z"])
    return running.moments(slice(None))


def by_day(feed, rows: np.ndarray, day: np.ndarray, forecasts: dict) -> dict:
    """Each forecast's correlation with the return on each day at each horizon, [days,
    horizons], about the means of all the rows (screen.per_day_correlation); and the days. A
    forecast's level is left out, since a correlation does not see it."""
    import torch

    names, wide = list(forecasts), len(HORIZONS)
    beta = np.concatenate([forecasts[n].beta for n in names], axis=1)
    beta = torch.as_tensor(beta, dtype=torch.float32, device=feed.device)
    days, which = np.unique(day[rows], return_inverse=True)

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.float64, device=feed.device)

    sums = {k: zeros(len(days), len(names), wide) for k in ("f", "ff", "fy")}
    sums |= {k: zeros(len(days), wide) for k in ("y", "yy")}
    for start, part, index in screen.positions(rows, feed.device):
        mine = torch.as_tensor(which[start : start + len(part)], device=feed.device)
        x, _ = feed.inputs.batch(index)
        y = feed.targets(index, HORIZONS)["z"]
        f = (x @ beta).reshape(len(part), len(names), wide).double()
        added = {"f": f, "ff": f * f, "fy": f * y[:, None], "y": y, "yy": y * y}
        for k, values in added.items():
            sums[k].index_add_(0, mine, values)
    s = {k: v.cpu().numpy() for k, v in sums.items()}
    n = np.repeat(np.bincount(which)[:, None], wide, axis=1).astype(np.float64)
    table = {("n",): n, ("y", "z"): s["y"], ("yy", "z"): s["yy"]}
    for i, name in enumerate(names):
        table |= {(name, k, "z"): s[k][:, i] for k in ("f", "ff", "fy")}
    return {name: screen.per_day_correlation(table, name, "z") for name in names} | {
        "days": days
    }


def one_number(per_day: np.ndarray, band=ASKED) -> dict:
    """Each day's mean over the horizons of `band`, then the days' mean and its t."""
    lo, hi = band[0] - HORIZONS[0], band[1] - HORIZONS[0] + 1
    return skill.mean_and_t(screen.quiet_nan(np.nanmean, per_day[:, lo:hi], axis=1))


def quarter_of(day: int) -> str:
    d = date.fromordinal(int(day))
    return f"{d.year} Q{(d.month - 1) // 3 + 1}"


def summary(per_day: np.ndarray, days: np.ndarray) -> dict:
    """The one number, and for information each band and each quarter of the year."""
    quarters = np.array([quarter_of(d) for d in days])
    return one_number(per_day) | {
        "bands": [one_number(per_day, band) for band in BANDS],
        "quarters": {
            q: one_number(per_day[quarters == q]) for q in np.unique(quarters)
        },
    }


# --- the study ------------------------------------------------------------------------------


def best(scores: list[float]) -> int:
    """Where the highest score stands: the first of a tie, and never one that is no number."""
    return int(np.nanargmax(scores)) if np.isfinite(scores).any() else 0


def studied(learn_tables, judge_tables, log=print) -> dict:
    """The three arms, their dials chosen on the learning year's last quarter, judged on the
    year after it."""
    started = time.time()
    learn, judge = screen.feeds(learn_tables, judge_tables)
    day, rows = learn_tables[0]["day"], asked_rows(learn)
    late = day[rows] >= CHECK_FROM.toordinal()
    before, quarter = moments_of(learn, rows[~late]), moments_of(learn, rows[late])
    whole = before + quarter
    log(f"  the learning rows are read ({time.time() - started:.0f} s)")

    dials = {arm: PRICES if arm == "knobs" else PENALTIES for arm in ARMS}
    tried = {
        f"{arm} {k}": ridge
        for arm in ARMS
        for k, ridge in enumerate(fits(arm, before, dials[arm]))
    }
    found = by_day(learn, rows[late], day, tried)
    chosen, final = {}, {}
    for arm in ARMS:
        scores = [
            one_number(found[f"{arm} {k}"])["mean"] for k in range(len(dials[arm]))
        ]
        kept = best(scores)
        chosen[arm] = {"dials": list(dials[arm]), "scores": scores, "kept": kept}
        # the knobs are found from the dearest price down, as they were chosen
        final[arm] = fits(arm, whole, dials[arm][: kept + 1])[-1]
    log(
        f"  each dial is chosen on the last quarter ({time.time() - started:.0f} s): "
        + ", ".join(f"{arm} {dials[arm][chosen[arm]['kept']]:.4g}" for arm in ARMS)
    )

    judged_day, judged = judge_tables[0]["day"], asked_rows(judge)
    found = by_day(judge, judged, judged_day, final)
    days = found["days"]
    after = moments_of(judge, judged)
    shares = dials["knobs"][: chosen["knobs"]["kept"] + 1]
    record = {
        "settings": {
            "learn": LEARN_YEAR,
            "judge": JUDGE_YEAR,
            "check_from": CHECK_FROM.isoformat(),
            "asked": list(ASKED),
            "block": BLOCK,
            "by_hand": HAND,
            "bands": [list(b) for b in BANDS],
        },
        "rows": {
            "before": int((~late).sum()),
            "quarter": int(late.sum()),
            "judged": len(judged),
        },
        "chosen": chosen,
        "levels": {arm: summary(found[arm], days) for arm in ARMS},
        "margins": {
            f"{a} over {b}": summary(found[a] - found[b], days) for a, b in PAIRS
        },
        # how far each knob is open; and, for information, learned on the judged year instead
        "knobs": {
            str(LEARN_YEAR): openings(whole, final["knobs"]),
            str(JUDGE_YEAR): openings(after, fits("knobs", after, shares)[-1]),
        },
    }
    record["seconds"] = time.time() - started
    log(f"  judged on {len(days)} days ({record['seconds']:.0f} s)")
    return record


def verdict(record: dict) -> dict:
    """The placebo's: on the walks no arm's correlation and no margin may reach |t| PLACEBO_T,
    as one number or in a band."""
    checks = []
    for name, found in (*record["levels"].items(), *record["margins"].items()):
        for band, x in zip((ASKED, *BANDS), (found, *found["bands"]), strict=True):
            checks.append((f"{name}, {screen.label(band)}", x["t"]))
    finite = [c for c in checks if math.isfinite(c[1])]
    reached = [list(c) for c in finite if abs(c[1]) >= PLACEBO_T]
    largest = max(finite, key=lambda c: abs(c[1]), default=("none", math.nan))
    return {
        "passed": not reached,
        "reached": reached,
        "largest": list(largest),
        "checked": len(checks),
    }


def answered(record: dict) -> str:
    """Which filter the direction's experts get, by the rules set before the run: `knobs`,
    `last30`, or `all` for none."""
    m = record["margins"]
    t = m[QUESTION]["t"]
    if not (math.isfinite(t) and t >= PROOF):
        return "all"
    return "knobs" if m["knobs over last30"]["mean"] > 0 else "last30"


# --- the page -------------------------------------------------------------------------------

NAMES = {
    "all": "all: every input",
    "last30": f"last30: the last {HAND} minutes, by hand",
    "knobs": "knobs: the learned filter",
}
NEXT = {
    "all": "does not reach it: the direction's experts keep every input.",
    "knobs": "reaches it, and the learned filter is ahead of the one set by hand too: the "
    "direction's experts get the knobs when they are next taught.",
    "last30": "reaches it, but the filter set by hand does as well: the direction's experts "
    "get the simple cut when they are next taught.",
}


def said(record: dict) -> str:
    """The answer to the one question, in words, and what follows from it."""
    levels, m = record["levels"], record["margins"][QUESTION]
    return (
        f"On {record['settings']['judge']}, at {screen.label(ASKED)}, as one number, the "
        f"learned filter's correlation with the return is "
        f"{screen.signed(levels['knobs']['mean'], 4)} and every input's "
        f"{screen.signed(levels['all']['mean'], 4)}: a margin of "
        f"{screen.signed(m['mean'], 4)}, t {screen.signed(m['t'], 2)}. A t of {PROOF:g} was "
        f"set before the run, and this {NEXT[answered(record)]}"
    )


def numbers(record: dict) -> str:
    """Each arm's correlation with the return and each margin: the one number, each band and
    each quarter of the judged year."""
    quarters = list(record["levels"]["all"]["quarters"])
    head = ["", screen.label(ASKED), *(screen.label(b) for b in BANDS), *quarters]

    def row(name: str, found: dict) -> list[str]:
        parts = (found, *found["bands"], *(found["quarters"][q] for q in quarters))
        return [name, *(screen.with_t(x) for x in parts)]

    levels = [row(NAMES[arm], record["levels"][arm]) for arm in ARMS]
    margins = [row(name, found) for name, found in record["margins"].items()]
    return (
        "<h3>Each day's correlation with the return (its t)</h3>"
        + screen.costs.table_html(head, levels)
        + "<h3>The margins, day by day (their t)</h3>"
        + screen.costs.table_html(head, margins)
    )


def knob_map(opening: dict) -> str:
    """How far each knob is open: the channels by how long ago, then the scalars."""

    def cell(value: float) -> str:
        shade = f"background: color-mix(in srgb, var(--line) {60 * value:.0f}%, transparent)"
        text = "·" if value == 0 else f"{value:.2f}" if value >= 0.005 else "&lt;0.01"
        return f'<td class=num style="{shade}">{text}</td>'

    ago = [f"{a}-{a + BLOCK - 1}" for a in range(0, WINDOW, BLOCK)]
    top = "".join(f"<th class=num>{a}</th>" for a in ago)
    rows = "".join(
        f"<tr><td>{c}</td>" + "".join(cell(opening[f"{c} {a}"]) for a in ago) + "</tr>"
        for c in CHANNELS
    )
    scalars = "".join(f"<th class=num>{s}</th>" for s in SCALARS)
    values = "".join(cell(opening[s]) for s in SCALARS)
    return (
        f"<div class=tables><table><tr><th>minutes ago</th>{top}</tr>{rows}</table></div>"
        f"<div class=tables><table><tr>{scalars}</tr><tr>{values}</tr></table></div>"
    )


def opened(opening: dict) -> int:
    return sum(v > 0 for v in opening.values())


def dials_table(chosen: dict) -> str:
    """What each setting of each arm's dial scored on the quarter, and the one kept."""
    columns = [
        [
            f"{dial:.4g}: {screen.signed(score, 4)}{' kept' * (k == found['kept'])}"
            for k, (dial, score) in enumerate(
                zip(found["dials"], found["scores"], strict=True)
            )
        ]
        for found in chosen.values()
    ]
    most = max(len(c) for c in columns)
    rows = zip(*(c + [""] * (most - len(c)) for c in columns), strict=True)
    return screen.costs.table_html(
        ["setting", *chosen], [[str(k), *row] for k, row in enumerate(rows, start=1)]
    )


def study_section(record: dict) -> list[str]:
    learned, later = record["knobs"].values()
    first, second = record["knobs"]
    both = sum(learned[k] > 0 and later[k] > 0 for k in learned)
    return [
        f"<h2>On real prices, {html.escape(record['run_utc'])} UTC</h2>",
        f"<p class=verdict>{html.escape(said(record))}</p>",
        numbers(record),
        f"<h3>The filter learned on {first}: {opened(learned)} of {len(learned)} knobs open</h3>",
        "<p class=note>1 is the widest; a dot is a closed knob.</p>",
        knob_map(learned),
        (
            f"<h3>For information, learned on {second} instead: {opened(later)} open, "
            f"{both} of them in both years</h3>"
        ),
        knob_map(later),
        "<h3>Each dial on the last quarter of the learning year</h3>",
        (
            "<p class=note>The two ridges' dial is their penalty; the filter's is its price, as "
            "a share of the least one that closes every knob.</p>"
        ),
        dials_table(record["chosen"]),
    ]


def placebo_section(record: dict) -> list[str]:
    v = record["verdict"]
    if v["passed"]:
        found = (
            f"The placebo passed: of {v['checked']} measures on the random walks none reached "
            f"|t| {PLACEBO_T:g}. The largest: {v['largest'][0]}, "
            f"t {screen.signed(v['largest'][1], 2)}."
        )
    else:
        found = "The placebo failed, so the real prices were not read: " + "; ".join(
            f"{name} (t {screen.signed(t, 2)})" for name, t in v["reached"]
        )
    return [
        f"<h2>The placebo, on random walks, {html.escape(record['run_utc'])} UTC</h2>",
        f"<p class=verdict>{html.escape(found)}</p>",
        numbers(record),
    ]


def page(placebo: dict, study: dict | None) -> str:
    sections = [
        "<h1>A filter before the direction's eye</h1>",
        (
            "<p class=note>Three ridges of the same rows: every input, the last "
            f"{HAND} minutes set by hand, and a filter that learns which of its "
            f"{len(knobs())} knobs to open. Each learns on {LEARN_YEAR} and is judged on "
            f"{JUDGE_YEAR}; 2018 is not read.</p>"
        ),
    ]
    if study is not None:
        sections += study_section(study)
    sections += placebo_section(placebo)
    return (
        "<!doctype html>\n<html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width, initial-scale=1">'
        "<title>KUTBIT input filter</title>"
        f"<style>{screen.costs.STYLE}\n{screen.CHART_STYLE}</style></head>"
        "<body><main>" + "".join(sections) + "</main></body></html>\n"
    )


# --- the command ----------------------------------------------------------------------------


def main(argv: list[str]) -> None:
    data = Path(argv[0]) if argv else screen.DATA
    folder = data / "kutbit" / "filter"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for source, words in (("random", "the random walks"), ("real", "the real prices")):
        print(f"{words}:", flush=True)
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
        learn, judge = (
            screen.tables(data, source, (year,)) for year in (LEARN_YEAR, JUDGE_YEAR)
        )
        record = studied(learn, judge) | {"run_utc": stamp, "source": source}
        records[source] = record
        if source == "random":
            record["verdict"] = verdict(record)
        name = (
            "placebo"
            if source == "random"
            else f"study-{stamp.replace(' ', '-').replace(':', '')}"
        )
        (folder / f"{name}.json").write_text(json.dumps(record, indent=1))
        (folder / "filter.html").write_text(
            page(records["random"], records.get("real"))
        )
        if source == "random" and not record["verdict"]["passed"]:
            raise SystemExit(
                f"the placebo failed, so the real prices were not read; {folder}/filter.html"
            )
    print(said(records["real"]))
    print(f"the page: {folder / 'filter.html'}")


if __name__ == "__main__":
    main(sys.argv[1:])
