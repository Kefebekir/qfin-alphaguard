"""Which of the 971 inputs go with the direction at all? The count behind filter_study.py.

Each input alone, on 2016-2017: each day's correlation with the move apart from QQQ at each
horizon from 16 to 60 minutes ahead, about the means of all the rows as the screen takes it,
averaged over the horizons; then its t over the days. An input beyond a |t| of 2 leaves a trace.
It fits nothing, and 2018 is not read. An input that matters only together with another leaves
none here.

The random walks beside the real prices show what chance gives. Inputs repeat one another, so a
lucky one brings its neighbours: the walks' count is one draw, not the 4.6% that inputs apart
from one another would give.

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/input_count.py \\
        [DATA] > research/kutbit/results_inputs.txt
"""

import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import screen
import skill
from filter_study import HORIZONS, asked_rows

from qfin_alphaguard.kutbit.features import CHANNELS, SCALARS, WINDOW

YEARS = (2016, 2017)
TRACE = 2.0
AGES = ((0, 4), (5, 9), (10, 29), (30, 59), (60, 119))  # minutes ago
STRONGEST = 20


def daily(feed, day: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each input's correlation with the return on each day, averaged over the horizons asked,
    [days, inputs], and the days. An input that never varies has none, NaN."""
    import torch

    order = rows[np.argsort(day[rows], kind="stable")]
    parts = np.split(order, np.flatnonzero(np.diff(day[order])) + 1)
    wide, days = len(HORIZONS), len(parts)

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.float64, device=feed.device)

    s = {k: zeros(days, screen.INPUTS) for k in ("f", "ff")}
    s |= {"fy": zeros(days, screen.INPUTS, wide), "y": zeros(days, wide)}
    s["yy"] = zeros(days, wide)
    for i, part in enumerate(parts):
        for _, _, index in screen.positions(part, feed.device):
            x = feed.inputs.batch(index)[0].double()
            y = feed.targets(index, HORIZONS)["z"]
            s["f"][i] += x.sum(dim=0)
            s["ff"][i] += (x * x).sum(dim=0)
            s["fy"][i] += x.T @ y
            s["y"][i] += y.sum(dim=0)
            s["yy"][i] += (y * y).sum(dim=0)
    s = {k: v.cpu().numpy() for k, v in s.items()}
    n = np.repeat([[len(p)] for p in parts], wide, axis=1).astype(np.float64)
    found = np.empty((days, screen.INPUTS))
    for j in range(screen.INPUTS):
        table = {("n",): n, ("y", "z"): s["y"], ("yy", "z"): s["yy"]}
        table |= {(j, k, "z"): np.repeat(s[k][:, [j]], wide, 1) for k in ("f", "ff")}
        table[(j, "fy", "z")] = s["fy"][:, j]
        each = screen.per_day_correlation(table, j, "z")
        found[:, j] = screen.quiet_nan(np.nanmean, each, axis=1)
    return found, np.array([day[p[0]] for p in parts])


def ts(per_day: np.ndarray) -> np.ndarray:
    """Each input's t over the days; 0 for one that never varies, which leaves no trace."""
    found = [skill.mean_and_t(per_day[:, j])["t"] for j in range(per_day.shape[1])]
    return np.nan_to_num(np.array(found), nan=0.0)


def kept(per_day: np.ndarray, days: np.ndarray) -> float:
    """Of the first year's STRONGEST inputs, by |t|: how much of their mean correlation is
    left the year after, on the same side."""
    first = days < date(YEARS[1], 1, 1).toordinal()
    top = np.argsort(-np.abs(ts(per_day[first])))[:STRONGEST]
    before, after = (np.nanmean(per_day[w][:, top], axis=0) for w in (first, ~first))
    return float((np.sign(before) * after).sum() / np.abs(before).sum())


def counted(per_day: np.ndarray, days: np.ndarray) -> dict:
    """How many inputs leave a trace: in all, by how long ago, by channel, and the scalars."""
    t = ts(per_day)
    trace = np.abs(t) >= TRACE
    window = trace[: WINDOW * len(CHANNELS)].reshape(WINDOW, len(CHANNELS))
    ago = WINDOW - 1 - np.arange(WINDOW)
    return {
        "all": int(trace.sum()),
        "beyond 3": int((np.abs(t) >= 3).sum()),
        "ages": [int(window[(ago >= a) & (ago <= b)].sum()) for a, b in AGES],
        "channels": [int(v) for v in window.sum(axis=0)],
        "scalars": [
            name
            for name, yes in zip(SCALARS, trace[WINDOW * len(CHANNELS) :], strict=True)
            if yes
        ],
        "strongest": float(np.nanmax(np.abs(np.nanmean(per_day, axis=0)))),
        "kept": kept(per_day, days),
    }


def table(found: dict, rows: int, days: int) -> str:
    """The counts of both sources side by side."""
    real, walks = found["real"], found["random"]
    chance = screen.INPUTS * math.erfc(TRACE / math.sqrt(2))
    lines = [
        (
            f"Each input alone with the return, {HORIZONS[0]}-{HORIZONS[-1]} minutes ahead, "
            f"{YEARS[0]}-{YEARS[-1]}: {rows:,} rows, {days} days"
        ),
        "",
        f"{'inputs beyond |t| 2':34s}{'of':>6s}{'real':>7s}{'walks':>7s}",
    ]

    def line(name: str, of: int, a: int, b: int) -> str:
        return f"{name:34s}{of:6d}{a:7d}{b:7d}"

    lines.append(line("all", screen.INPUTS, real["all"], walks["all"]))
    for (lo, hi), a, b in zip(AGES, real["ages"], walks["ages"], strict=True):
        name = f"  the window, {lo}-{hi} minutes ago"
        lines.append(line(name, (hi - lo + 1) * len(CHANNELS), a, b))
    for name, a, b in zip(CHANNELS, real["channels"], walks["channels"], strict=True):
        lines.append(line(f"  {name}, all its minutes", WINDOW, a, b))
    lines.append(
        line("  the scalars", len(SCALARS), len(real["scalars"]), len(walks["scalars"]))
    )
    lines += [
        line("inputs beyond |t| 3", screen.INPUTS, real["beyond 3"], walks["beyond 3"]),
        "",
        f"Inputs apart from one another would give {chance:.0f} beyond |t| 2 by chance.",
        f"The scalars beyond it on real prices: {', '.join(real['scalars']) or 'none'}.",
        (
            f"The strongest input's correlation: {real['strongest']:.4f}; on the walks "
            f"{walks['strongest']:.4f}."
        ),
        (
            f"The {STRONGEST} strongest of {YEARS[0]} kept {real['kept']:.0%} of their size on "
            f"the same side in {YEARS[1]}; on the walks {walks['kept']:.0%}."
        ),
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    data = Path(argv[0]) if argv else screen.DATA
    found = {}
    for source in ("real", "random"):
        net, curve, cost = screen.tables(data, source, YEARS)
        # the inputs as they are: a correlation does not see their scales
        feed = screen.tree_data.TreeRows(
            net, curve, 0.0, 1.0, cost, 1.0, screen.net_harness.device()
        )
        rows = asked_rows(feed)
        per_day, days = daily(feed, net["day"], rows)
        found[source] = counted(per_day, days)
    print(table(found, len(rows), len(days)))


if __name__ == "__main__":
    main(sys.argv[1:])
