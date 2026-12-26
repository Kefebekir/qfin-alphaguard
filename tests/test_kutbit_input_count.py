"""The count of the inputs that go with the direction (research/kutbit/input_count.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_input_count.py
"""

import importlib.util
import math
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ic = loaded("kutbit_input_count", HERE / "input_count.py")
screen, skill = ic.screen, ic.skill
DAYS = np.array(
    [
        date(y, m, d).toordinal()
        for y in (2016, 2017)
        for m in (3, 8)
        for d in range(1, 11)
    ]
)


def test_the_settings():
    assert ic.YEARS == (2016, 2017) and max(ic.YEARS) < screen.JUDGE_YEAR
    assert ic.HORIZONS == tuple(range(16, 61)) and ic.TRACE == 2.0
    ages = [m for lo, hi in ic.AGES for m in range(lo, hi + 1)]
    assert ages == list(range(120))  # every minute of the window, once


def test_each_input_s_daily_correlation_is_skill_s(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(screen, "CHUNK", 7)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(300, 971)).astype(np.float32) + 2
    x[:, 5] = 1.5  # never varies
    z = rng.normal(size=(300, 45)) + 0.2 * x[:, [3]]
    left = rng.integers(40, 90, 300)
    day = rng.permutation(np.repeat(np.arange(736000, 736006), 50))  # in no order
    feed = SimpleNamespace(
        device=torch.device("cpu"),
        left=torch.as_tensor(left),
        inputs=SimpleNamespace(batch=lambda i: (torch.as_tensor(x)[i], None)),
        targets=lambda i, hs: {"z": torch.as_tensor(z)[i]},
    )
    rows = ic.asked_rows(feed)
    assert rows.tolist() == np.flatnonzero(left >= 59).tolist()
    found, days = ic.daily(feed, day, rows)
    assert days.tolist() == list(range(736000, 736006)) and found.shape == (6, 971)
    f, y = x[rows].astype(np.float64), z[rows]
    for j in (0, 3, 512, 970):
        each = [
            skill.grouped_correlations(f[:, j], y[:, h], day[rows], about_all=True)[1]
            for h in range(45)
        ]
        np.testing.assert_allclose(found[:, j], np.mean(each, axis=0), atol=1e-9)
    assert np.isnan(found[:, 5]).all() and ic.ts(found)[5] == 0
    assert ic.ts(found)[3] > 5


def per_day_with(traces: dict, rng) -> np.ndarray:
    """Days by inputs: no trace but those named, each a mean and what the year after keeps."""
    noise = rng.normal(size=(len(DAYS), 971))
    noise -= noise[:20].mean(0) * (np.arange(40) < 20)[:, None]
    noise -= noise[20:].mean(0) * (np.arange(40) >= 20)[:, None]
    found = 1e-3 * noise  # each year's mean is zero
    for j, (first, second) in traces.items():
        found[:20, j] += first
        found[20:, j] += second
    return found


def test_the_traces_are_counted_where_they_are():
    names = [*ic.CHANNELS]

    def at(channel, ago):
        return (119 - ago) * 8 + names.index(channel)

    traces = {
        at("move", 0): (-0.05, -0.05),
        at("move", 4): (0.05, 0.05),
        at("vwap", 5): (-0.05, -0.05),
        at("apart", 29): (0.05, 0.05),
        at("apart", 30): (0.05, 0.05),
        at("volume", 119): (-0.07, -0.07),
        960 + ic.SCALARS.index("vix"): (0.05, 0.05),
        960 + ic.SCALARS.index("habit"): (0.0006, 0.0006),  # a t between 2 and 5
    }
    per_day = per_day_with(traces, np.random.default_rng(2))
    t = ic.ts(per_day)
    habit = 960 + ic.SCALARS.index("habit")
    assert 2 < t[habit] and t[habit] == pytest.approx(
        per_day[:, habit].mean() / (per_day[:, habit].std(ddof=1) / math.sqrt(40))
    )
    found = ic.counted(per_day, DAYS)
    assert found["all"] == 8 and found["ages"] == [2, 1, 1, 1, 1]
    assert dict(zip(names, found["channels"], strict=True)) == {
        "move": 2, "range": 0, "volume": 1, "vwap": 1,
        "news": 0, "market": 0, "apart": 2, "seen": 0,
    }  # fmt: skip
    assert found["scalars"] == ["vix", "habit"]
    assert found["beyond 3"] == int((np.abs(t) >= 3).sum())
    assert found["strongest"] == pytest.approx(0.07, abs=1e-6)


def test_what_the_strongest_of_the_first_year_keep(monkeypatch):
    monkeypatch.setattr(ic, "STRONGEST", 3)
    traces = {
        10: (0.05, 0.04),
        20: (-0.05, -0.01),
        30: (0.05, -0.02),  # the other side the year after
        40: (0.0001, 0.09),  # strong only then, so not among them
    }
    per_day = per_day_with(traces, np.random.default_rng(2))
    # 0.04 + 0.01 - 0.02 of 0.05 + 0.05 + 0.05
    assert ic.kept(per_day, DAYS) == pytest.approx(0.03 / 0.15, abs=1e-6)


def test_the_table_and_that_2018_is_never_read(monkeypatch, capsys):
    asked = []

    def tables(data, source, years):
        asked.append((source, years))
        return {"day": source}, "curve", "cost"

    def counts(k):
        return {
            "all": 100 + k, "beyond 3": 40 + k, "ages": [11 + k, 12, 13, 14, 15],
            "channels": [21 + k, 22, 23, 24, 25, 26, 27, 28],
            "scalars": ["gap", "etf"][: 2 - k], "strongest": 0.0138 - k / 1000,
            "kept": 0.79 - k,
        }  # fmt: skip

    monkeypatch.setattr(screen, "tables", tables)
    monkeypatch.setattr(screen.tree_data, "TreeRows", lambda *a: a)
    monkeypatch.setattr(screen.net_harness, "device", lambda: "cpu")
    monkeypatch.setattr(ic, "asked_rows", lambda feed: range(1234))
    monkeypatch.setattr(ic, "daily", lambda feed, day, rows: (day, range(482)))
    monkeypatch.setattr(
        ic, "counted", lambda per_day, days: counts(per_day == "random")
    )
    ic.main([])
    assert asked == [("real", (2016, 2017)), ("random", (2016, 2017))]
    text = capsys.readouterr().out
    lines = {
        " ".join(line.split()[:-3]): line.split()[-3:]
        for line in text.splitlines()
        if line
    }
    assert "16-60 minutes ahead, 2016-2017: 1,234 rows, 482 days" in text
    assert lines["all"] == ["971", "100", "101"]
    assert lines["the window, 0-4 minutes ago"] == ["40", "11", "12"]
    assert lines["the window, 60-119 minutes ago"] == ["480", "15", "15"]
    assert lines["move, all its minutes"] == ["120", "21", "22"]
    assert lines["the scalars"] == ["11", "2", "1"]
    assert lines["inputs beyond |t| 3"] == ["971", "40", "41"]
    assert "would give 44 beyond |t| 2 by chance" in text
    assert "on real prices: gap, etf." in text
    assert "correlation: 0.0138; on the walks 0.0128" in text
    assert "kept 79% of their size" in text and "on the walks -21%" in text


def test_the_results_kept_are_the_docstring_s():
    kept = (HERE / "results_inputs.txt").read_text()
    study = (HERE / "filter_study.py").read_text()
    counts = {
        " ".join(line.split()[:-3]): line.split()[-3:]
        for line in kept.splitlines()
        if line
    }
    recent = [
        int(counts[f"the window, {age} minutes ago"][1])
        for age in ("0-4", "5-9", "10-29")
    ]
    assert f"{counts['all'][1]} went with the move" in study
    assert f"and {sum(recent)} of the {counts['all'][1]} are in the window's" in study
