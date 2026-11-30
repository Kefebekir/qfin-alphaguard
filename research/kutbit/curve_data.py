"""The curve's targets: for every row of the network, the move from that minute to any later one.

The KUTBIT tree (the architecture page of 30 November 2026) has a horizon KUTBIT for each
minute ahead: KUTBIT-h forecasts the move from now to minute h, for h from 1 to the session's
last bar. 389 targets a row, stored as tables, would take some hundred gigabytes. They are
reckoned when needed instead, from a few numbers stored once a row, as a window is gathered
from each minute's channels.

A row is the close of bar t of a session of n bars (labels.py). A position opened then is
filled at the open of bar t + 1 and held to the close of bar t + h, or to the session's last
bar if that comes first. For each row this module stores:
- `o` and `c`, the open and the close of bar t + 1; `qo` and `qc`, QQQ's;
- `lo` and `hi`, the low and the high of bar t + 1; `qlo` and `qhi`, QQQ's;
- `a` and `b`, the running sum of the squared usual moves up to bar t and up to bar t + 1
  (labels.targets' `squares` at t + 1 and t + 2);
- `beta`, the slope on QQQ known before the open;
- `left`, how many rows of the session follow this one.

From them, at any horizon h, exactly as labels.targets reckons it:
- the exit is the row j = r + min(h - 1, left), whose `c` is the close of the exit bar;
- `ret` = c[j] / o[r] - 1, the stock's own return, and QQQ's the same way;
- `apart` = ret - beta * QQQ's ret, the return with the market's part hedged;
- `scale` = sqrt(b[j] - a[r]), the usual size of a move over the bars held;
- `z` = apart / scale, clipped at ±5 as the skill test's;
- `cut` is true where the session ends before minute h: KUTBIT-h is asleep there.

And the path to that exit (`curve_paths`):
- `worst` and `best`, exactly as labels.labels reckons a long position's: the lowest low and
  the highest high of the bars held, over the entry, minus one; `market_worst` and
  `market_best`, QQQ's the same way;
- `hedged_worst` and `hedged_best`, the hedged position's: its lowest and highest value at the
  closes of the bars held, ret - beta * QQQ's ret at each close. A bar shows when the stock and
  QQQ each made their extremes, not both together, so this is reckoned at the closes only. At
  the last bar held it is `apart`.

At leverage the worst moment on the way, not the exit, is what closes an account.

- `build`: each year of 2016-2021, on the real prices and on the skill test's random walks with
  the same seeds, in the network's row order (net_data.py). Every row's targets at the five old
  horizons must equal the network's stored `z` and `apart` bit for bit, and some sessions of
  each year are reckoned again at every horizon by labels.py itself, targets and paths alike,
  or the build stops.
  Each year goes to DATA/kutbit/curve/<real|random>/<year>.npz, with a manifest of the code
  and the network's rows it was made from. 2022-2026 are not read.

    uv run python research/kutbit/curve_data.py build [DATA]
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import net_data
import numpy as np
import polars as pl
import skill
from labels import HORIZONS, labels, targets

DATA = Path("data")
HERE = Path(__file__).parent
FIELDS = {  # each stored array, a value a row, and its type
    "o": np.float64,  # the open of bar t + 1: the entry
    "c": np.float64,  # the close of bar t + 1
    "qo": np.float64,  # QQQ's open of bar t + 1
    "qc": np.float64,  # QQQ's close of bar t + 1
    "lo": np.float64,  # the low of bar t + 1
    "hi": np.float64,  # the high of bar t + 1
    "qlo": np.float64,  # QQQ's low of bar t + 1
    "qhi": np.float64,  # QQQ's high of bar t + 1
    "a": np.float64,  # the sum of the squared usual moves of bars 0 .. t
    "b": np.float64,  # the same of bars 0 .. t + 1
    "beta": np.float64,
    "left": np.int16,  # the rows of the session after this one
}
MOST = 389  # the longest horizon: a full session's last bar from its first
CHECKED_HORIZONS = tuple(range(1, MOST + 2))  # every horizon, and one past the longest
CHECKED_SESSIONS = 5  # sessions a year reckoned again by labels.py at those horizons
PATH_CELLS = 2_000_000  # rows times minutes gathered at once for the paths
CODE = {  # the code whose SHA-256 each year's record keeps
    "curve_data.py": HERE / "curve_data.py",
    "labels.py": HERE / "labels.py",
    "skill.py": HERE / "skill.py",
    "dataset.py": HERE / "dataset.py",
}


# --- a session's stored numbers, and the targets from them ----------------------------------


def session_fields(own, market) -> dict[str, np.ndarray]:
    """One session's stored numbers, a row for each bar but the last: `own` and `market` are
    features.Day of the same minutes."""
    if len(market.open) != len(own.open):
        raise ValueError("the market's day must cover the same minutes")
    n = len(own.open)
    t = np.arange(n - 1)
    squares = np.concatenate([[0.0], np.cumsum(np.asarray(own.swing) ** 2)])
    found = {
        "o": own.open[1:],
        "c": own.close[1:],
        "qo": market.open[1:],
        "qc": market.close[1:],
        "lo": own.low[1:],
        "hi": own.high[1:],
        "qlo": market.low[1:],
        "qhi": market.high[1:],
        "a": squares[t + 1],
        "b": squares[t + 2],
        "beta": np.full(n - 1, own.beta),
        "left": n - 2 - t,
    }
    return {k: np.ascontiguousarray(v, dtype=FIELDS[k]) for k, v in found.items()}


def curve_targets(curve: dict, rows: np.ndarray, h: int) -> dict[str, np.ndarray]:
    """The targets of `rows` at horizon h, as labels.targets reckons them: ret, apart, scale,
    z (clipped at the skill test's CLIP_TARGET) and cut."""
    if h < 1:
        raise ValueError("a horizon is at least one minute")
    left = curve["left"][rows].astype(np.int64)
    j = rows + np.minimum(h - 1, left)
    ret = curve["c"][j] / curve["o"][rows] - 1
    market = curve["qc"][j] / curve["qo"][rows] - 1
    apart = ret - curve["beta"][rows] * market
    scale = np.sqrt(curve["b"][j] - curve["a"][rows])
    return {
        "ret": ret,
        "apart": apart,
        "scale": scale,
        "z": np.clip(apart / scale, -skill.CLIP_TARGET, skill.CLIP_TARGET),
        "cut": h - 1 > left,
    }


def awake(curve: dict, rows: np.ndarray, h: int) -> np.ndarray:
    """Where KUTBIT-h has a minute h before the session ends."""
    return h - 1 <= curve["left"][rows].astype(np.int64)


PATHS = (  # each path's name, the stored field it follows, its entry and its extreme
    ("worst", "lo", "o", np.minimum),
    ("best", "hi", "o", np.maximum),
    ("market_worst", "qlo", "qo", np.minimum),
    ("market_best", "qhi", "qo", np.maximum),
)


def curve_paths(curve: dict, rows: np.ndarray, horizons) -> dict[str, np.ndarray]:
    """The worst and the best moments from the entry to each horizon's exit, [rows, horizons]:
    the stock's and QQQ's as labels.labels reckons them, the lowest low and the highest high of
    bars t + 1 .. min(t + h, n - 1) over the entry, minus one; and the hedged position's, its
    lowest and highest value at those bars' closes."""
    horizons = np.asarray(horizons, dtype=np.int64)
    if (horizons < 1).any():
        raise ValueError("a horizon is at least one minute")
    most = int(horizons.max())
    minutes = np.arange(most)
    names = [name for name, *_ in PATHS] + ["hedged_worst", "hedged_best"]
    out = {name: np.empty((len(rows), len(horizons))) for name in names}
    step = max(1, PATH_CELLS // most)
    for start in range(0, len(rows), step):
        r = rows[start : start + step]
        inside = minutes[None, :] <= curve["left"][r].astype(np.int64)[:, None]
        at = np.minimum(r[:, None] + minutes[None, :], len(curve["o"]) - 1)
        for name, field, entry, pick in PATHS:
            past = np.inf if pick is np.minimum else -np.inf
            window = np.where(inside, curve[field][at], past)
            extreme = pick.accumulate(window, axis=1)[:, horizons - 1]
            out[name][start : start + step] = extreme / curve[entry][r][:, None] - 1
        own = curve["c"][at] / curve["o"][r][:, None] - 1
        market = curve["qc"][at] / curve["qo"][r][:, None] - 1
        hedged = own - curve["beta"][r][:, None] * market
        for name, pick, past in (
            ("hedged_worst", np.minimum, np.inf),
            ("hedged_best", np.maximum, -np.inf),
        ):
            window = np.where(inside, hedged, past)
            out[name][start : start + step] = pick.accumulate(window, axis=1)[
                :, horizons - 1
            ]
    return out


# --- the sessions, in the network's order ----------------------------------------------------


def sessions(data: Path, source: str, year: int, names: list[str]):
    """Every session of `year` the skill test makes rows of, in its order, as (day, the
    instrument's number, its Day, QQQ's Day), random walks drawn from the skill test's seeds
    when `source` is "random"."""
    days, arrays = skill.load(data, [year])
    tickers = {t: i for i, t in enumerate(names)}
    market_rows = {
        r["day"]: r
        for r in days.filter(
            (pl.col("ticker") == skill.MARKET) & (pl.col("year") == year)
        ).iter_rows(named=True)
    }
    for (day,), part in skill.eligible(days, [year]).group_by(
        "day", maintain_order=True
    ):
        market = skill.day_from(market_rows[day], arrays)
        if source == "random":
            seed = [skill.SEED, market_rows[day]["day"].toordinal()]
            market = skill.random_walk(market, np.random.default_rng(seed))
        for row in part.iter_rows(named=True):
            own = skill.day_from(row, arrays)
            if source == "random":
                seed = [skill.SEED, row["day"].toordinal(), tickers[row["ticker"]] + 1]
                own = skill.random_walk(own, np.random.default_rng(seed))
            yield day, tickers[row["ticker"]], own, market


# --- the build ------------------------------------------------------------------------------


def fingerprint() -> dict[str, str]:
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in CODE.items()
    }


def folder(data: Path, source: str) -> Path:
    return data / "kutbit" / "curve" / source


def manifest(data: Path, source: str) -> dict:
    path = folder(data, source) / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def made_of(data: Path, source: str, year: int) -> dict:
    """What a year's curve is made of: this code, and the network's rows of that year."""
    return {
        "code": fingerprint(),
        "rows": net_data.manifest(data, source).get(str(year), {}).get("code"),
    }


def checked(table: dict, net: dict) -> list[str]:
    """Where the curve's targets at the five old horizons differ from the network's stored
    ones, and where its rows are not the network's."""
    found = []
    if len(table["o"]) != len(net["day"]):
        return [f"{len(table['o'])} rows against the network's {len(net['day'])}"]
    for k in ("minute", "instrument", "day"):
        if not np.array_equal(table[k], net[k]):
            found.append(f"the rows' {k} is not the network's")
    rows = np.arange(len(net["day"]))
    for i, h in enumerate(HORIZONS):
        mine = curve_targets(table, rows, h)
        for k in ("z", "apart"):
            if not np.array_equal(mine[k], net[k][:, i]):
                found.append(f"{k} at {h} minutes differs from the network's")
    return found


def build(data: Path, years=net_data.YEARS, log=print) -> Path:
    """Each year's curve for both sources, each checked against the network's rows at the old
    horizons and against labels.targets at others. A year already built from the same code
    and rows is skipped."""
    net_data.unread(years)
    names = json.loads((data / "kutbit" / "net" / "tickers.json").read_text())
    for source in net_data.SOURCES:
        folder(data, source).mkdir(parents=True, exist_ok=True)
        record = manifest(data, source)
        for year in years:
            path = folder(data, source) / f"{year}.npz"
            made = made_of(data, source, year)
            if path.exists() and record.get(str(year), {}).get("made") == made:
                log(f"{source} {year}: built from the same code and rows already")
                continue
            started = time.time()
            days = pl.read_parquet(data / "kutbit" / "days.parquet")
            picks = spread(skill.eligible(days, [year]).height)
            parts, spot = [], {}
            for i, (day, number, own, market) in enumerate(
                sessions(data, source, year, names)
            ):
                part = session_fields(own, market)
                rows_of = len(part["o"])
                part["minute"] = np.arange(rows_of, dtype=np.int16)
                part["instrument"] = np.full(rows_of, number, dtype=np.int16)
                part["day"] = np.full(rows_of, day.toordinal(), dtype=np.int32)
                parts.append(part)
                if i in picks:
                    spot[i] = (own, market)
            table = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            net = net_data.load(data, source, [year])
            wrong = checked(table, net)
            wrong += again(table, parts, spot)
            if wrong:
                raise ValueError(f"{source} {year}: " + "; ".join(wrong[:5]))
            partial = folder(data, source) / f"{year}.part.npz"
            np.savez(partial, **{k: table[k] for k in FIELDS})
            partial.replace(path)
            record[str(year)] = {"rows": len(table["o"]), "made": made}
            (folder(data, source) / "manifest.json").write_text(
                json.dumps(record, indent=1)
            )
            log(
                f"{source} {year}: {len(table['o']):,} rows ({time.time() - started:.0f} s)"
            )
    return data / "kutbit" / "curve"


def spread(count: int) -> set[int]:
    """CHECKED_SESSIONS positions spread over `count` sessions, the first and the last among
    them."""
    return set(np.linspace(0, count - 1, CHECKED_SESSIONS).round().astype(int).tolist())


def again(table: dict, parts: list[dict], spot: dict) -> list[str]:
    """The sessions in `spot`, by their position in the year, reckoned again by labels.py at
    CHECKED_HORIZONS, targets and paths alike: where the curve differs."""
    starts = np.concatenate([[0], np.cumsum([len(p["o"]) for p in parts])])
    found = []
    for i, (own, market) in spot.items():
        rows = np.arange(starts[i], starts[i + 1])
        theirs = targets(own, market, CHECKED_HORIZONS)
        prices = (market.open, market.high, market.low, market.close)
        of_market = labels(*prices, CHECKED_HORIZONS)
        paths = curve_paths(table, rows, CHECKED_HORIZONS)
        for col, h in enumerate(CHECKED_HORIZONS):
            mine = curve_targets(table, rows, h)
            want = np.clip(theirs[h]["z"][:-1], -skill.CLIP_TARGET, skill.CLIP_TARGET)
            same = [
                np.array_equal(mine["z"], want),
                np.array_equal(mine["apart"], theirs[h]["apart"][:-1]),
                np.array_equal(mine["ret"], theirs[h]["ret"][:-1]),
                np.array_equal(mine["cut"], theirs[h]["cut"][:-1]),
                np.array_equal(paths["worst"][:, col], theirs[h]["worst"][:-1]),
                np.array_equal(paths["best"][:, col], theirs[h]["best"][:-1]),
                np.array_equal(
                    paths["market_worst"][:, col], of_market[h]["worst"][:-1]
                ),
                np.array_equal(paths["market_best"][:, col], of_market[h]["best"][:-1]),
            ]
            if not all(same):
                found.append(f"session {i} at {h} minutes differs from labels.py")
    return found


def load(data: Path, source: str, years) -> dict[str, np.ndarray]:
    """The curve of `years` from `source`, oldest first, in the network's row order. Each year
    must have been built from today's code and the network's rows of today."""
    net_data.unread(years)
    record = manifest(data, source)
    stale = [
        y
        for y in years
        if record.get(str(y), {}).get("made") != made_of(data, source, y)
    ]
    if stale:
        raise ValueError(
            f"{source} {stale}: not built from today's code and rows; run curve_data.py build"
        )
    parts = []
    for year in years:
        with np.load(folder(data, source) / f"{year}.npz") as stored:
            parts.append({k: stored[k] for k in FIELDS})
    out = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
    # `left` counts rows within a session, so it holds across the years joined
    return out


def main(argv: list[str]) -> None:
    if not argv or argv[0] != "build":
        raise SystemExit("usage: curve_data.py build [DATA]")
    data = Path(argv[1]) if len(argv) > 1 else DATA
    print(f"build: {build(data)}")


if __name__ == "__main__":
    main(sys.argv[1:])
