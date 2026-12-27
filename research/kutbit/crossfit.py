"""Trees for days they never learned: the learning years in four half-years, each forecast by a
tree learned on the other three.

An arbiter that learns when to trust the tree must hear it as it will on a new day. On days the
tree has learned it sounds surer, and is right more often, than it will ever be again. The
tree the screen kept learned all of 2016-2017, so for those years other trees stand in for it
(cross-fitting, or stacking; Wolpert 1992). Both years are needed: no day of 2017 came after a
VIX of 20 or more, while 24 days of 2016 did, and 58 of 2018.

Each half-year's trees are the screen's own in everything but the days: an ensemble of a member
for each of SEEDS, learned for the epochs, and in the way, that the screen chose on the last
quarter of 2017 (screen.learned_tree's last step). The learning takes most of an hour, so it is
kept as it goes, in DATA/kutbit/screen/folds-<source>.pt: a run that was stopped goes on with
the half-years it lacks, and one that follows with the same trees learns none. The file is
used only if the code, the rows and the settings that made it are today's.
"""

import time
from datetime import date
from pathlib import Path

import numpy as np
import screen

HALVES = ("2016 H1", "2016 H2", "2017 H1", "2017 H2")


def half_of(day: np.ndarray) -> np.ndarray:
    """Which of HALVES each row's session, a date as an ordinal, is in: its place there."""
    days, where = np.unique(day, return_inverse=True)
    names = []
    for ordinal in days:
        d = date.fromordinal(int(ordinal))
        names.append(f"{d.year} H{1 if d.month <= 6 else 2}")
    if not set(names) <= set(HALVES):
        raise ValueError(f"the learning rows must all be in {', '.join(HALVES)}")
    return np.array([HALVES.index(name) for name in names])[where]


def ensemble(feed, rows: np.ndarray, epochs: int, way: str) -> list[dict]:
    """The tree's ensemble learned on `rows` for `epochs` epochs, its weights in `way`, one of
    screen.WAYS, as the screen learns its own again on all the learning rows."""
    import tree

    mine, members = screen.Subset(feed, rows), []
    for seed in screen.SEEDS:
        steps = tree.learning(mine, screen.DECAY, seed)
        next(steps)
        for _ in range(epochs):
            stood = next(steps)
        members.append(screen.copied(stood[screen.WAYS.index(way)]))
    return members


def stored(path: Path | None, key: dict) -> dict:
    """The half-years' trees kept at `path` under the same `key`, or none."""
    import torch

    if path is None or not path.exists():
        return {}
    found = torch.load(path, weights_only=True)
    return found["trees"] if found["key"] == key else {}


def store(path: Path, key: dict, trees: dict) -> None:
    """The half-years' trees so far, written beside the file and then put in its place, so that
    a run stopped while writing leaves the file as it was."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    on_cpu = {
        name: [{k: v.detach().cpu() for k, v in m.items()} for m in members]
        for name, members in trees.items()
    }
    torch.save({"key": key, "trees": on_cpu}, part)
    part.replace(path)


def trees(
    feed, half: np.ndarray, chosen: dict, path: Path | None, key: dict, log=print
) -> tuple[list[list[dict]], int]:
    """For each of HALVES, in order, the ensemble learned on every row of the other three, and
    how many of the four were learned now. `half` gives each of the feed's rows its place in
    HALVES, and `chosen` the screen's record of its tree: its `epochs` and its `way`. `path`,
    if given, is where they are kept, under `key`."""
    key = key | {
        "epochs": chosen["epochs"],
        "way": chosen["way"],
        "seeds": list(screen.SEEDS),
        "rows": feed.count,
    }
    found = stored(path, key)
    learned = 0
    for place, name in enumerate(HALVES):
        if name in found:
            log(f"  {name}: its trees are kept from an earlier run")
            continue
        began, others = time.time(), np.flatnonzero(half != place)
        found[name] = ensemble(feed, others, chosen["epochs"], chosen["way"])
        learned += 1
        if path is not None:
            store(path, key, found)
        log(
            f"  {name}: {len(screen.SEEDS)} trees learned on the {len(others):,} rows of the "
            f"other three half-years ({time.time() - began:.0f} s)"
        )
    return [
        [{k: v.to(feed.device) for k, v in m.items()} for m in found[name]]
        for name in HALVES
    ], learned
