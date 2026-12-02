"""Each member of the screen's ensemble judged alone on 2018 beside the ensemble: a diagnostic.

On the third screen the ensemble of five seeds fell behind its first member alone in the
return's correlation at 31 minutes and beyond (t −2.0 to −2.1). Averaging members usually
raises a correlation, since each member's own noise cancels. It falls where one member's own
part happened to fit the judged year, or where the averaging itself loses something. This
judges each member the screen kept, alone, on the same days as the ensemble, and learns
nothing:
- if the first seed is the best of the five at the long horizons, that was luck, and the
  ensemble is the fairer picture;
- if most members beat the ensemble there, the averaging is at fault.

A member's forecasts are its own, and its chances are not scaled: the scales were chosen for
the ensemble and for the first member, not for each. So what is read is each member's
correlations, its strongest 1%, and its margin over the ensemble day by day, in each day's
correlation with the return and with the direction (screen.MARK). Its losses are in the record
but not read.

It runs after a screen on today's code, from the tree and the ruler that screen kept. It looks
at 2018 once more, so every run is kept:

    OMP_NUM_THREADS=8 PYTHONPATH=src data/llmenv/bin/python research/kutbit/members.py [DATA]

The record, members-<stamp>.json, and its page, members.html, are in DATA/kutbit/screen.
members.py is not one of the screen's CODE, so writing it leaves the screen's records valid.
"""

import hashlib
import html
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import screen

HERE = Path(__file__).parent
LONG_FROM = 31  # the long bands start here: where the ensemble fell behind


def forecasters_of(kept: dict, seeds: list, device) -> dict:
    """The ensemble with its scales, as the screen judged it, then each member alone, named by
    its seed, its chances unscaled."""
    if len(seeds) != len(kept["members"]):
        raise ValueError(f"{len(seeds)} seeds for {len(kept['members'])} members")
    base = {c: kept["arrays"][f"base_{c}"] for c in screen.CHANCES}
    calibrate = screen.calibrated(kept["scales"], base, device)
    found = {"tree": screen.tree_forecaster(kept["members"], calibrate=calibrate)}
    for seed, params in zip(seeds, kept["members"], strict=True):
        found[f"seed {seed}"] = screen.tree_forecaster(params)
    return found


def judged_members(
    learn_tables, judge_tables, kept: dict, seeds: list, log=print
) -> dict:
    """Every judged row through the ensemble and each member alone: their karne, with each
    member's margins over the ensemble. The rows are standardised on the learning rows, as the
    screen standardised them."""
    started = time.time()
    _, judge = screen.feeds(learn_tables, judge_tables)
    forecasters = forecasters_of(kept, seeds, judge.device)
    picked = screen.sample(judge.count, screen.SAMPLE)
    cut = {name: screen.cuts(judge, picked, f) for name, f in forecasters.items()}
    base = {c: kept["arrays"][f"base_{c}"] for c in screen.CHANCES}
    sums, tenths, _ = screen.judged(
        judge, judge_tables[0]["day"], forecasters, cut, base, log
    )
    names = list(forecasters)
    karne = screen.karne_of(sums, tenths, names, [(n, "tree") for n in names[1:]])
    return {"seeds": list(seeds), "karne": karne, "seconds": time.time() - started}


def counted(margins: list[dict], test) -> int:
    """How many of `margins` have a t that is a number and passes `test`."""
    return sum(
        1
        for x in margins
        if x["t"] is not None and math.isfinite(x["t"]) and test(x["t"])
    )


def ranked(values: dict) -> list:
    """The keys of `values`, the highest value first; a value that is not a number last."""
    return sorted(
        values, key=lambda k: -values[k] if math.isfinite(values[k]) else math.inf
    )


def reading(karne: dict, seeds: list) -> list[dict]:
    """In each band: the ensemble's correlation with the return and the mean of the members';
    the member whose correlation is highest; where the first seed ranks among the members, 1
    the highest; and how many members' margins over the ensemble are above zero, and how many
    reach a t of PROOF either way."""
    f, m = karne["forecasters"], karne["margins"]
    out = []
    for b, band in enumerate(screen.BANDS):
        mine = {s: f[f"seed {s}"]["z"]["corr_bands"][b]["mean"] for s in seeds}
        order = ranked(mine)
        margins = [m[f"seed {s} over tree"]["z"]["bands"][b] for s in seeds]
        out.append(
            {
                "band": list(band),
                "tree": f["tree"]["z"]["corr_bands"][b]["mean"],
                "members": float(screen.quiet_nan(np.nanmean, list(mine.values()))),
                "best": order[0],
                "first_rank": order.index(seeds[0]) + 1,
                "above": sum(1 for x in margins if x["mean"] > 0),
                "ahead": counted(margins, lambda t: t >= screen.PROOF),
                "behind": counted(margins, lambda t: t <= -screen.PROOF),
            }
        )
    return out


def said(found: list[dict], seeds: list) -> str:
    """What the long bands, from LONG_FROM minutes on, say, in a sentence."""
    long = [r for r in found if r["band"][0] >= LONG_FROM]
    ranks = ", ".join(
        f"{screen.label(r['band'])} {r['first_rank']} of {len(seeds)}" for r in long
    )
    above = ", ".join(f"{r['above']} of {len(seeds)}" for r in long)
    return (
        f"At {LONG_FROM} minutes and beyond the first seed ranked {ranks} among the members by the "
        f"return's correlation; the members above the ensemble there: {above}."
    )


# --- the page -------------------------------------------------------------------------------


def named(name: str) -> str:
    return "the ensemble" if name == "tree" else name


def page(record: dict) -> str:
    """The page of a run: the reading, each one's correlations, each member's margins over the
    ensemble, and the strongest 1%."""
    k, seeds = record["karne"], record["seeds"]
    names = ["tree", *(f"seed {s}" for s in seeds)]
    head = ["", *(screen.label(b) for b in screen.BANDS)]

    def correlations(spec: str) -> str:
        rows = [
            [
                named(n),
                *(screen.with_t(b) for b in k["forecasters"][n][spec]["corr_bands"]),
            ]
            for n in names
        ]
        return screen.costs.table_html(head, rows)

    def margins(spec: str) -> str:
        rows = []
        for s in seeds:
            m = k["margins"][f"seed {s} over tree"][spec]
            marks = [x for x in m["mark"] if x is not None]
            rows.append(
                [
                    f"seed {s}: ahead {marks.count(1)}, behind {marks.count(-1)}",
                    *(screen.with_t(b) for b in m["bands"]),
                ]
            )
        return screen.costs.table_html(head, rows)

    found = record["reading"]
    rows = [
        [
            screen.label(r["band"]),
            f"{r['tree']:.4f}",
            f"{r['members']:.4f}",
            f"seed {r['best']}",
            f"{r['first_rank']} of {len(seeds)}",
            (
                f"{r['above']} of {len(seeds)} ({r['ahead']} at t ≥ {screen.PROOF:g}, "
                f"{r['behind']} at t ≤ −{screen.PROOF:g})"
            ),
        ]
        for r in found
    ]
    reading_table = screen.costs.table_html(
        [
            "band",
            "the ensemble",
            "the members' mean",
            "the best member",
            "the first seed's rank",
            "members above the ensemble",
        ],
        rows,
    )
    sections = [
        "<h1>The ensemble's members, each alone, on 2018</h1>",
        (
            f"<p class=note>The screen of {html.escape(record['screen'])} UTC kept an ensemble "
            f"of {len(seeds)} seeds. Each member is judged alone on the same days, learning "
            "nothing; its chances are not scaled, so its correlations and its strongest 1% are "
            f"read, not its losses. Run {html.escape(record['run_utc'])} UTC.</p>"
        ),
        f"<p class=verdict>{html.escape(said(found, seeds))}</p>",
        "<h2>Each band: the return's correlation, the ensemble and its members</h2>",
        reading_table,
        "<h2>The return: each day's correlation, band by band</h2>",
        correlations("z"),
        "<h2>Each member against the ensemble: the return's correlation, day by day</h2>",
        margins("z"),
        "<h2>The direction: each day's correlation, band by band</h2>",
        correlations("up"),
        "<h2>Each member against the ensemble: the direction's correlation, day by day</h2>",
        margins("up"),
        "<h2>The strongest 1% of the return's forecasts, after their own cost</h2>",
        screen.strongest_table(k, names),
    ]
    return (
        "<!doctype html>\n<html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width, initial-scale=1">'
        "<title>KUTBIT members</title>"
        f"<style>{screen.costs.STYLE}\n{screen.CHART_STYLE}</style></head>"
        "<body><main>" + "".join(sections) + "</main></body></html>\n"
    )


def write(folder: Path, record: dict) -> Path:
    """The record, kept beside the others of its kind, and the page of it."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"members-{record['run_utc'].replace(' ', '-').replace(':', '')}"
    (folder / f"{name}.json").write_text(json.dumps(screen.net_harness.plain(record)))
    path = folder / "members.html"
    path.write_text(page(record))
    return path


def refusal(folder: Path, code: dict) -> str | None:
    """Why it may not run yet, or None: it waits as `without-qqq` does, for a placebo that
    passed and a screen on today's code, whose tree and ruler are kept; and the screen must
    have kept an ensemble."""
    why = screen.refusal(folder, "members", code)
    if why:
        return why
    last = json.loads(screen.latest(folder, "screen").read_text())
    if len(last.get("tree", {}).get("seeds", [])) < 2:
        return "the latest screen kept one tree, so there are no members to judge"
    return None


def main(argv: list[str]) -> None:
    data = Path(argv[0]) if argv else screen.DATA
    folder = data / "kutbit" / "screen"
    code = screen.fingerprint()  # of the screen's code just loaded
    why = refusal(folder, code)
    if why:
        raise SystemExit(why)
    last = json.loads(screen.latest(folder, "screen").read_text())
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    kept = screen.kept(folder, last["run_utc"], screen.net_harness.device())
    learn = screen.tables(data, "real", screen.LEARN_YEARS)
    judge = screen.tables(data, "real", (screen.JUDGE_YEAR,))
    record = judged_members(learn, judge, kept, last["tree"]["seeds"])
    mine = hashlib.sha256((HERE / "members.py").read_bytes()).hexdigest()
    record |= {
        "run_utc": stamp,
        "screen": last["run_utc"],
        "code": code | {"members.py": mine},
        "reading": reading(record["karne"], record["seeds"]),
    }
    path = write(folder, record)
    print(f"members: done ({record['seconds']:.0f} s); {path}")
    print(said(record["reading"], record["seeds"]))


if __name__ == "__main__":
    main(sys.argv[1:])
