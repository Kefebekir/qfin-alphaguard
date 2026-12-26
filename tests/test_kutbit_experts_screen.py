"""The screen of the direction's view experts (research/kutbit/experts_screen.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_experts_screen.py
"""

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


es = loaded("kutbit_experts_screen", HERE / "experts_screen.py")
screen, skill = es.screen, es.skill
# the screen's test helpers, made to build their sessions with the screen experts_screen uses
helpers = loaded(
    "kutbit_screen_tests_for_experts", Path(__file__).parent / "test_kutbit_screen.py"
)
helpers.screen = screen
NAMES = tuple(es.NAMES)


def quiet(*_):
    pass


# --- the settings ---------------------------------------------------------------------------


def test_the_settings():
    assert es.ASKED == (16, 60)
    assert es.QUESTION == "new over sized" and es.ROUTER == "routed over mean"
    assert es.PAIRS[:4] == (
        ("new", "sized"),
        ("routed", "mean"),
        ("routed", "sized"),
        ("mean", "sized"),
    )
    assert es.PAIRS[4:9] == tuple((who, "sized") for who in es.EXPERTS)
    assert es.PAIRS[9:] == (("new", "return"), ("new", "ruler"))
    assert NAMES == (
        "new",
        "sized",
        "routed",
        "mean",
        "last5",
        "last30",
        "shape",
        "qqq",
        "line",
        "return",
        "ruler",
    )
    # writing them leaves the screen's records valid
    assert es.CODE == ("experts.py", "experts_screen.py")
    assert not set(es.CODE) & set(screen.CODE)
    assert set(es.fingerprint()) == {*screen.CODE, *es.CODE}


def test_the_names_are_the_experts_own():
    experts = pytest.importorskip("torch") and importlib.import_module("experts")
    assert es.EXPERTS == experts.EXPERTS and es.MIXTURES == experts.MIXTURES


# --- the one number -------------------------------------------------------------------------


def day_by_day(p: dict, name: str) -> np.ndarray:
    """Each day's correlation of `name`'s z with what came, averaged over the horizons 16 to
    60, worked pair by pair about the means of all the pairs."""
    days = np.unique(p["day"])
    found = np.full((len(days), 45), np.nan)
    for j, h in enumerate(range(16, 61)):
        awake = p["awake"][:, h - 1]
        f, y = p["forecasts"][name]["z"][:, h - 1], p["targets"]["z"][:, h - 1]
        f, y = f - f[awake].mean(), y - y[awake].mean()
        for i, d in enumerate(days):
            mine = awake & (p["day"] == d)
            top = (f[mine] * y[mine]).sum()
            found[i, j] = top / math.sqrt((f[mine] ** 2).sum() * (y[mine] ** 2).sum())
    return found.mean(axis=1)


def test_the_one_number_by_hand(monkeypatch):
    helpers.small(monkeypatch)
    p = helpers.made_up_pairs(11)
    close, noise = day_by_day(p, "close"), day_by_day(p, "noise")
    n = len(close)
    for found, wanted in (
        (es.level(p["sums"], "close"), close),
        (es.level(p["sums"], "noise"), noise),
        (es.margin(p["sums"], "close", "noise"), close - noise),
    ):
        assert found["n"] == n == 30
        assert found["mean"] == pytest.approx(wanted.mean(), rel=1e-9)
        t = wanted.mean() / (wanted.std(ddof=1) / math.sqrt(n))
        assert found["t"] == pytest.approx(t, rel=1e-9)
    assert es.margin(p["sums"], "close", "noise")["t"] > 10


@pytest.mark.parametrize(
    ("t", "yes"),
    [
        (2.0, True),
        (5.0, True),
        (1.999, False),
        (-3.0, False),
        (math.nan, False),
        (None, False),
    ],
)
def test_the_question_is_answered_yes_only_at_the_t_set_before(t, yes):
    record = {
        "asked": {
            "levels": {
                "new": {"mean": 0.0146, "t": 5.0},
                "sized": {"mean": 0.0137, "t": 4.8},
            },
            "margins": {es.QUESTION: {"mean": 0.0009, "t": t}},
        }
    }
    assert es.answered(record) is yes
    said = es.said(record)
    assert "At 16-60 min" in said and "+0.0146" in said and "+0.0137" in said
    assert ("the new direction is the tree's from here on" in said) is yes
    assert ("sized stays, and the next step is the initiative" in said) is not yes


# --- the choices before the judged year -----------------------------------------------------


def test_the_epoch_and_way_are_those_whose_two_mixtures_lose_least():
    def parts(mean, routed, expert=0.5):
        return dict.fromkeys(es.EXPERTS, expert) | {"mean": mean, "routed": routed}

    losses = [
        {"last": parts(0.50, 0.50), "average": parts(0.49, 0.50)},
        {"last": parts(0.46, 0.50), "average": parts(0.48, 0.47)},  # the least, .95
        # each expert alone does best here, and one mixture too, but not the two together
        {"last": parts(0.45, 0.52, 0.1), "average": parts(0.50, 0.46, 0.1)},
    ]
    assert es.kept_choice(losses) == (2, "average")
    tie = [losses[1], losses[1]]  # the earlier epoch
    assert es.kept_choice(tie) == (2 - 1, "average")
    same = {"last": parts(0.4, 0.5), "average": parts(0.5, 0.4)}  # the earlier way
    assert es.kept_choice([same]) == (1, "last")


# --- the placebo's verdict ------------------------------------------------------------------


def made_up_record(monkeypatch, seed: int = 21) -> dict:
    """The record of a run whose every forecaster is made up: `sized`, `return` and `ruler`
    hear a little of what comes, the rest a little more or less."""
    helpers.small(monkeypatch)
    p = helpers.made_up_pairs(seed)
    rng = np.random.default_rng(seed)
    z = p["targets"]["z"]
    heard = dict.fromkeys(NAMES, 0.1) | {"new": 0.3, "last5": 0.0}
    forecasts = {
        name: {"z": share * z + rng.normal(size=z.shape)}
        for name, share in heard.items()
    }
    cut = {
        name: {"strongest": np.quantile(np.abs(out["z"]), 0.95, axis=0), "tenths": {}}
        for name, out in forecasts.items()
    }
    base = {c: np.full(z.shape[1], 0.5) for c in screen.CHANCES}
    sums, tenths = helpers.reference_sums(
        p["day"],
        p["awake"],
        p["targets"],
        p["gross"],
        p["paid"],
        forecasts,
        cut,
        base,
    )
    way = {
        "last": dict.fromkeys((*es.EXPERTS, *es.MIXTURES), 0.4343),
        "average": dict.fromkeys((*es.EXPERTS, *es.MIXTURES), 0.4341),
    }
    return {
        "run_utc": "2026-12-27 10:00",
        "tree": "2026-12-25 16:48",
        "settings": {"judge": 2018, "floor": 0.1},
        "experts": {
            "seeds": [1, 2, 3, 4, 5],
            "epochs": 1,
            "way": "average",
            "run": 3,
            "check": [way] * 3,
            "mixture": {
                "mean": {"mean": 0.0121, "t": 2.0, "n": 63},
                "routed": {"mean": 0.0124, "t": 2.1, "n": 63},
                es.ROUTER: {"mean": 0.0003, "t": 0.4, "n": 63},
                "kept": "routed",
            },
        },
        "asked": {
            "levels": {name: es.level(sums, name) for name in NAMES},
            "margins": {f"{a} over {b}": es.margin(sums, a, b) for a, b in es.PAIRS},
        },
        "karne": screen.karne_of(sums, tenths, list(NAMES), list(es.PAIRS)),
        "shares": {
            "experts": list(es.EXPERTS),
            "bands": [[0.2, 0.3, 0.15, 0.25, 0.1]] * 3 + [[math.nan] * 5],
            "situations": {
                "every row": [0.2] * 5,
                "the first hour": [0.4, 0.1, 0.2, 0.2, 0.1],
            },
        },
    }


def with_every_t(record: dict, t: float) -> dict:
    """The record with every t the verdict may read set to `t`."""
    record = json.loads(json.dumps(record))
    k = record["karne"]
    for found in k["forecasters"].values():
        for band in found["z"]["corr_bands"] + found["strongest"]["bands"]:
            band["t"] = t
    for found in k["margins"].values():
        for band in found["z"]["bands"]:
            band["t"] = t
    for found in record["asked"]["margins"].values():
        found["t"] = t
    return record


def test_the_placebo_asks_every_measure_of_direction(monkeypatch):
    calm = with_every_t(made_up_record(monkeypatch), 1.0)
    found = es.verdict(calm)
    # nine forecasters' correlations and strongest 1% in each band; two margins in each band
    # and as the one number
    bands = len(screen.BANDS)
    assert found["checked"] == 9 * 2 * bands + 2 * (bands + 1)
    assert found["passed"] and found["reached"] == []

    def planted(change, t) -> dict:
        record = json.loads(json.dumps(calm))
        change(record, t)
        return es.verdict(record)

    asked = [n for n in NAMES if n not in ("return", "ruler")]
    for name in asked:

        def corr(record, t, name=name):
            record["karne"]["forecasters"][name]["z"]["corr_bands"][2]["t"] = t

        def strongest(record, t, name=name):
            record["karne"]["forecasters"][name]["strongest"]["bands"][1]["t"] = t

        for t in (3.0, -3.0):  # a correlation fails either way
            found = planted(corr, t)
            assert not found["passed"], name
            assert found["reached"] == [
                [f"{name}, each day's correlation, 16-30 min", t]
            ]
        assert planted(corr, 2.99)["passed"] and planted(corr, math.nan)["passed"]
        found = planted(strongest, 3.0)  # a strongest 1% fails where it earns
        assert found["reached"] == [
            [f"{name}, the strongest 1% after cost, 6-15 min", 3.0]
        ]
        assert planted(strongest, -22.0)["passed"], name  # a walk pays its costs
    for pair in (es.QUESTION, es.ROUTER):

        def band(record, t, pair=pair):
            record["karne"]["margins"][pair]["z"]["bands"][3]["t"] = t

        def number(record, t, pair=pair):
            record["asked"]["margins"][pair]["t"] = t

        for t in (3.1, -3.1):
            assert planted(band, t)["reached"] == [[f"{pair}, 31-64 min", t]]
            assert planted(number, t)["reached"] == [
                [f"{pair}, 16-60 min as one number", t]
            ]
        found = planted(number, -2.5)
        assert found["passed"]
        assert found["largest"] == [f"{pair}, 16-60 min as one number", -2.5]


# --- what is kept between runs --------------------------------------------------------------


def a_screen_kept(folder: Path, code: dict, stamp: str = "2026-12-25 16:48") -> None:
    """A placebo that passed and a screen, both on `code`, with its tree and ruler kept."""
    mine = {k: code[k] for k in screen.CODE}
    (folder / "placebo.json").write_text(
        json.dumps({"verdict": {"passed": True}, "code": mine})
    )
    karne = {"forecasters": {"sized lean": {}}}
    name = f"screen-{stamp.replace(' ', '-').replace(':', '')}.json"
    (folder / name).write_text(
        json.dumps({"run_utc": stamp, "code": mine, "karne": karne})
    )
    (folder / "tree.pt").write_bytes(b"")
    np.savez(folder / "ruler.npz", stamp=np.array(stamp))


def test_the_runs_wait_for_their_turn(tmp_path):
    code = {name: "a" for name in (*screen.CODE, *es.CODE)}
    for command in ("smoke", "placebo", "screen"):
        assert es.refusal(tmp_path, command, code) == "run the placebo first"
    a_screen_kept(tmp_path, code)
    assert es.refusal(tmp_path, "smoke", code) is None
    assert es.refusal(tmp_path, "placebo", code) is None
    assert es.refusal(tmp_path, "screen", code) == "run the experts' placebo first"
    # the screen's own code changed: its placebo first
    other = es.refusal(tmp_path, "placebo", code | {"tree.py": "b"})
    assert "tree.py changed since" in other
    # the experts' own changed: the tree kept is still the screen's
    assert es.refusal(tmp_path, "placebo", code | {"experts.py": "b"}) is None

    placebo = tmp_path / "placebo-experts.json"
    record = {
        "verdict": {"passed": False},
        "code": code,
        "tree": "2026-12-25 16:48",
    }
    placebo.write_text(json.dumps(record))
    assert "failed" in es.refusal(tmp_path, "screen", code)
    record["verdict"]["passed"] = True
    placebo.write_text(json.dumps(record))
    assert es.refusal(tmp_path, "screen", code) is None
    for name in es.CODE:  # either of the two changed since: the placebo again
        assert f"{name} changed since" in es.refusal(
            tmp_path, "screen", code | {name: "b"}
        )
    a_screen_kept(tmp_path, code, "2026-12-28 09:00")  # a newer screen, another tree
    assert "another screen's tree" in es.refusal(tmp_path, "screen", code)

    last = tmp_path / "screen-2026-12-28-0900.json"
    old = json.loads(last.read_text())
    old["karne"]["forecasters"] = {"old lean": {}}
    last.write_text(json.dumps(old))
    assert "no sized direction" in es.refusal(tmp_path, "placebo", code)


def test_every_look_at_the_judged_year_is_listed(tmp_path):
    names = [
        "experts-2026-12-27-0900",
        "screen-2026-12-25-1648",
        "members-2026-12-02-1148",
        "without-qqq-2026-12-02-0100",
    ]
    for name in [*names, "placebo-experts", "placebo"]:  # walks are not looks
        (tmp_path / f"{name}.json").write_text("{}")
    assert es.looks(tmp_path) == [
        "without-qqq-2026-12-02-0100",
        "members-2026-12-02-1148",
        "screen-2026-12-25-1648",
        "experts-2026-12-27-0900",
    ]


def test_a_full_run_s_time_from_a_smaller_one(monkeypatch):
    monkeypatch.setattr(screen, "SAMPLE", 100)
    rows = {"learning": 1_000, "judged": 200, "before": 800, "quarter": 200}
    full = {k: 10 * v for k, v in rows.items()}
    t = dict.fromkeys(es.work_of(rows, 1, 1), 1.0)
    assert list(t) == [
        "load",
        "choose",
        "check",
        "mixture",
        "refit",
        "sizes",
        "cuts",
        "karne",
        "shares",
    ]
    fewest, most = es.estimates(t, rows, {"run": 1, "epochs": 1}, full)
    # ten times the rows; three epochs learned and looked at, one kept; samples as they are
    assert fewest == pytest.approx(10 + 30 + 30 + 10 + 10 + 1 + 1 + 10 + 1)
    # all ten epochs learned, looked at and kept
    assert most == pytest.approx(10 + 100 + 100 + 10 + 100 + 1 + 1 + 10 + 1)
    half = es.estimates(t, rows, {"run": 2, "epochs": 2}, full)[0]
    assert half == pytest.approx(10 + 15 + 15 + 10 + 5 + 1 + 1 + 10 + 1)


# --- the page -------------------------------------------------------------------------------


def cells(page: str, start: str) -> list[str]:
    """The cells of the first table row whose first cell is `start`."""
    for row in re.findall(r"<tr>(.*?)</tr>", page):
        found = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row)
        if found and found[0] == start:
            return found
    raise AssertionError(f"no row {start}")


def test_the_page_shows_the_answer_the_numbers_and_the_placebo(monkeypatch, tmp_path):
    record = made_up_record(monkeypatch)
    placebo = with_every_t(record, 1.0)
    placebo |= {"verdict": es.verdict(placebo), "run_utc": "2026-12-26 09:00"}
    es.write(tmp_path, "placebo-experts", placebo)
    first = (tmp_path / "experts.html").read_text()
    assert "The placebo passed: of 82 measures" in first
    assert "The screen of" not in first and "Every run that has judged" not in first
    path = es.write(tmp_path, "experts-2026-12-27-1000", record)
    page = path.read_text()
    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    k, asked = record["karne"], record["asked"]
    assert "the new direction is the tree&#x27;s from here on" in page  # planted ahead
    assert "the router earned its place" in page
    row = cells(page, "the new direction: half sized, half the experts")
    assert row[1] == screen.with_t(asked["levels"]["new"])
    assert row[2:] == [
        screen.with_t(b) for b in k["forecasters"]["new"]["z"]["corr_bands"]
    ]
    row = cells(page, es.QUESTION)
    assert row[1:4] == screen.counted(k["margins"][es.QUESTION]["z"])
    assert row[4] == screen.with_t(asked["margins"][es.QUESTION])
    assert row[5:] == [
        screen.with_t(b) for b in k["margins"][es.QUESTION]["z"]["bands"]
    ]
    assert cells(page, "the first hour, 16-60 min")[1:] == [
        "40%",
        "10%",
        "20%",
        "20%",
        "10%",
    ]
    assert cells(page, "every row, 31-64 min")[1:] == ["—"] * 5
    assert page.count("<rect class=cell") == len(es.SHORT) * screen.MOST
    assert "Every run that has judged 2018: 1" in page
    # a run whose router was dropped and whose answer was no
    record["experts"]["mixture"]["kept"] = "mean"
    record["asked"]["margins"][es.QUESTION]["t"] = 1.2
    es.write(tmp_path, "experts-2026-12-28-1000", record)
    page = path.read_text()
    assert "the router is dropped and the plain mean stands" in page
    assert "sized stays, and the next step is the initiative" in page
    assert "Every run that has judged 2018: 2" in page
    placebo["verdict"] = es.verdict(with_every_t(record, 4.0))
    es.write(tmp_path, "placebo-experts", placebo)
    assert "The placebo failed, so the harness is wrong" in path.read_text()


# --- with PyTorch ---------------------------------------------------------------------------


def tiny(monkeypatch) -> None:
    """A small screen, tree and experts, on the CPU, so that the tests run in seconds."""
    torch = pytest.importorskip("torch")
    experts = importlib.import_module("experts")
    helpers.small(monkeypatch)
    helpers.tiny_tree(monkeypatch)
    helpers.two_seeds(monkeypatch)
    widths = {"EYE": 8, "STATE": 6, "IDENTITY": 4, "SPECIAL": 4, "LINE": 4, "ROUTER": 4}
    for name, value in widths.items():
        monkeypatch.setattr(experts, name, value)
    monkeypatch.setattr(experts.tree, "RATE", 0.01)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))


@pytest.fixture(scope="module")
def small_screen(tmp_path_factory):
    """A small screen run once: its tables, its record and what it kept, in a folder laid out
    as DATA is, with a placebo that passed."""
    pytest.importorskip("torch")
    data = tmp_path_factory.mktemp("data")
    folder = data / "kutbit" / "screen"
    with pytest.MonkeyPatch.context() as mp:
        tiny(mp)
        learn, judge = helpers.learning_tables(), helpers.judged_tables()
        record, learned = screen.screened(learn, judge, epochs=1, log=quiet)
        stamp = "2026-12-25 16:48"
        screen.keep(folder, stamp, learned)
        record |= {"run_utc": stamp, "code": screen.fingerprint()}
        name = "screen-2026-12-25-1648.json"
        (folder / name).write_text(json.dumps(screen.net_harness.plain(record)))
        (folder / "placebo.json").write_text(
            json.dumps({"verdict": {"passed": True}, "code": screen.fingerprint()})
        )
    return {
        "data": data,
        "folder": folder,
        "learn": learn,
        "judge": judge,
        "record": record,
        "stamp": stamp,
    }


def kept_of(small_screen):
    import torch

    return screen.kept(
        small_screen["folder"], small_screen["stamp"], torch.device("cpu")
    )


def drawn_members(seeds=(1, 2), size: float = 0.3) -> list[dict]:
    """Experts moved away from where they start, a member for each seed."""
    import experts
    import torch

    found = []
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        params = experts.init(g, "cpu")
        found.append(
            {
                k: p.detach() + size * torch.randn(p.shape, generator=g)
                for k, p in params.items()
            }
        )
    return found


def test_a_part_is_its_rows_of_the_feed(monkeypatch, small_screen):
    tiny(monkeypatch)
    import torch

    feed, _ = screen.feeds(small_screen["learn"], small_screen["judge"])
    rows = np.arange(100, 220, 3)
    part = es.Part(feed, rows)
    assert part.count == 40 and part.device == feed.device
    index = torch.tensor([0, 7, 39])
    theirs = torch.as_tensor(rows)[index]
    assert torch.equal(part.inputs.batch(index)[0], feed.inputs.batch(theirs)[0])
    mine, wanted = part.targets(index, [1, 30]), feed.targets(theirs, [1, 30])
    assert all(torch.equal(mine[k], wanted[k]) for k in wanted)
    assert torch.equal(part.cost[index], feed.cost[theirs])
    assert torch.equal(part.left[index], feed.left[theirs])
    x, _, cost = part.batch(index, [1, 30])  # and as Subset gives them
    assert torch.equal(x, feed.batch(theirs, [1, 30])[0])
    assert torch.equal(cost, feed.cost[theirs])


def test_the_leans_of_the_experts_from_one_forecast_a_chunk(monkeypatch):
    tiny(monkeypatch)
    import experts
    import torch

    members = drawn_members()
    x = torch.randn(9, 971)
    leans = es.leans_of(members)
    assert list(leans) == [*es.MIXTURES, *es.EXPERTS]
    calls, real = [], experts.forecast
    monkeypatch.setattr(experts, "forecast", lambda *a: calls.append(1) or real(*a))
    each = [experts.forward(m, x, range(1, 65)) for m in members]
    for name, forecaster in leans.items():
        logit = (each[0][name] + each[1][name]) / 2  # the members' mean
        wanted = 2 / (1 + torch.exp(-logit)) - 1
        found = forecaster(x)
        assert set(found) == {"z"} and found["z"].shape == (9, 64)
        assert torch.allclose(found["z"], wanted, atol=1e-6), name
    assert len(calls) == 1
    leans["mean"](torch.randn(9, 971))
    assert len(calls) == 2  # other rows are asked afresh


def test_the_tree_s_forecasts_are_the_screen_s_own_views(monkeypatch, small_screen):
    tiny(monkeypatch)
    import torch
    import tree

    kept = kept_of(small_screen)
    x, hs = torch.randn(7, 971), range(1, 65)
    found = es.of_the_tree(kept, torch.device("cpu"))
    outs = [tree.forward(m, x, hs) for m in kept["members"]]
    sized = torch.sigmoid((outs[0]["sized"] + outs[1]["sized"]) / 2)
    assert torch.allclose(found["sized"](x)["z"], 2 * sized - 1, atol=1e-6)
    z = (outs[0]["z"] + outs[1]["z"]) / 2
    assert torch.allclose(found["return"](x)["z"], z, atol=1e-6)
    a = kept["arrays"]
    ridge = x.double().numpy() @ a["stock_beta"][:, :, 0] + a["stock_intercept"][:, 0]
    np.testing.assert_allclose(found["ruler"](x)["z"].numpy(), ridge, atol=1e-4)
    assert all(set(f(x)) == {"z"} for f in found.values())


def test_each_half_is_divided_by_its_usual_size(monkeypatch, small_screen):
    tiny(monkeypatch)
    import torch

    feed, _ = screen.feeds(small_screen["learn"], small_screen["judge"])
    rows = np.arange(5, feed.count, 4)
    hs = torch.arange(1, 65)

    def quiet_one(x, cost=None):  # from the window's last minute, which every row has
        return {"z": 0.01 * x[:, 952:953] * torch.sqrt(hs) + 0.5}

    def loud_one(x, cost=None):
        return {"z": 3.0 * x[:, 953:954] + 0.1 * x[:, 954:955] * hs}

    def silent(x, cost=None):
        return {"z": torch.full((len(x), 64), 0.25)}

    forecasters = {"quiet": quiet_one, "loud": loud_one, "silent": silent}
    sizes = es.usual_sizes(feed, rows, forecasters)
    x, _ = feed.inputs.batch(torch.as_tensor(rows))
    left = feed.left[torch.as_tensor(rows)].numpy()
    for name, f in forecasters.items():
        values = f(x)["z"].double().numpy()
        for h in range(1, 65):
            awake = left >= h - 1
            if name == "silent" or not awake.any():
                assert sizes[name][h - 1] == 1, (name, h)
            else:
                assert sizes[name][h - 1].item() == pytest.approx(
                    values[awake, h - 1].std(), rel=1e-6
                ), (name, h)
    assert (left < 60).all()  # so 61 to 64 are asleep everywhere
    both = es.half(quiet_one, loud_one, (sizes["quiet"], sizes["loud"]))
    found = both(x)["z"].numpy()
    a, b = quiet_one(x)["z"].double().numpy(), loud_one(x)["z"].double().numpy()
    wanted = (a / sizes["quiet"].numpy() + b / sizes["loud"].numpy()) / 2
    np.testing.assert_allclose(found, wanted, rtol=1e-12)
    # so speaking a hundred times louder changes nothing
    shout = lambda x, cost=None: {"z": 100 * loud_one(x)["z"]}
    again = es.usual_sizes(feed, rows, {"shout": shout})["shout"]
    other = es.half(quiet_one, shout, (sizes["quiet"], again))
    held = [h - 1 for h in range(1, 65) if (left >= h - 1).any()]
    assert len(held) == 59
    np.testing.assert_allclose(
        other(x)["z"].numpy()[:, held], found[:, held], rtol=1e-4
    )


def test_the_tree_kept_must_give_the_screen_s_losses_again(monkeypatch, small_screen):
    tiny(monkeypatch)
    _, judge = screen.feeds(small_screen["learn"], small_screen["judge"])
    picked = screen.sample(judge.count, screen.SAMPLE)
    members = kept_of(small_screen)["members"]
    wanted = small_screen["record"]["judged_loss"]["tree"]
    es.same_tree(judge, picked, members, wanted)
    for part in ("z", "sized"):
        off = wanted | {part: wanted[part] * 1.0001}
        with pytest.raises(SystemExit, match=f"its {part} loss"):
            es.same_tree(judge, picked, members, off)
    other = [m | {"kutbit.sized.out": m["kutbit.sized.out"] + 0.01} for m in members]
    with pytest.raises(SystemExit, match="is not the screen's"):
        es.same_tree(judge, picked, other, wanted)
    # and the run itself stops there, before it learns anything
    monkeypatch.setattr(es, "learned_experts", lambda *_: pytest.fail("it learned"))
    with pytest.raises(SystemExit, match="is not the screen's"):
        es.screened(
            small_screen["learn"],
            small_screen["judge"],
            kept_of(small_screen) | {"members": other},
            1,
            wanted,
            quiet,
        )


def test_the_quarter_s_losses_are_each_pair_s_own(monkeypatch, small_screen):
    tiny(monkeypatch)
    import experts
    import torch

    feed, _ = screen.feeds(small_screen["learn"], small_screen["judge"])
    rows = np.arange(360, 480, 2)  # over many chunks of seven rows
    ways = {"last": drawn_members((1, 2)), "average": drawn_members((3, 4))}
    found = es.quarter_losses(feed, rows, ways)
    x, targets, _ = feed.batch(torch.as_tensor(rows), range(1, 65))
    awake = targets["awake"].numpy()
    z, up = targets["z"].double().numpy(), targets["up"].double().numpy()
    for way, members in ways.items():
        out = experts.forecast(members, x, range(1, 65))
        assert set(found[way]) == {*es.EXPERTS, *es.MIXTURES}
        for name, value in found[way].items():
            p = 1 / (1 + np.exp(-out[name].double().numpy()))
            lost = -np.abs(z) * (up * np.log(p) + (1 - up) * np.log(1 - p))
            assert value == pytest.approx(lost[awake].mean(), rel=1e-5), (way, name)


@pytest.mark.parametrize(
    ("better", "kept"), [("routed", "routed"), ("mean", "mean"), (None, "mean")]
)
def test_the_router_must_beat_the_plain_mean_on_the_quarter(
    monkeypatch, small_screen, better, kept
):
    tiny(monkeypatch)
    import torch

    learn = small_screen["learn"]
    feed, _ = screen.feeds(learn, small_screen["judge"])
    quarter = np.flatnonzero(learn[0]["day"] >= screen.CHECK_FROM.toordinal())
    part = es.Part(feed, quarter)
    assert part.count == 120  # two sessions of 60 rows
    came = part.targets(torch.arange(120), range(1, 65))["z"]
    noise = torch.randn(120, 64, generator=torch.Generator().manual_seed(1))
    every, _ = part.inputs.batch(torch.arange(120))

    def hears(share):
        def forecast(x, cost=None):  # finds its rows by their inputs
            at = [int((every == row).all(dim=1).nonzero()[0]) for row in x]
            return {"z": share * came[at] + noise[at]}

        return forecast

    shares = {name: 1.0 if name == better else 0.2 for name in es.MIXTURES}
    leans = {name: hears(share) for name, share in shares.items()}
    monkeypatch.setattr(es, "leans_of", lambda members: leans)
    base = {c: np.full(64, 0.5) for c in screen.CHANCES}
    found = es.chosen_mixture(part, learn[0]["day"][quarter], [], base, quiet)
    assert found["kept"] == kept
    gap = found["routed"]["mean"] - found["mean"]["mean"]
    assert found[es.ROUTER]["mean"] == pytest.approx(gap)
    assert (gap > 0.2) if better == "routed" else (gap <= 0)


@pytest.mark.parametrize("told", [None, (1, "last")])
def test_the_experts_are_chosen_on_the_quarter_then_learn_on_all_the_rows(
    monkeypatch, small_screen, told
):
    tiny(monkeypatch)
    import experts
    import torch

    learn = small_screen["learn"]
    feed, _ = screen.feeds(learn, small_screen["judge"])
    day = learn[0]["day"]
    check = day >= screen.CHECK_FROM.toordinal()
    before, quarter = np.flatnonzero(~check), np.flatnonzero(check)
    base = {c: np.full(64, 0.5) for c in screen.CHANCES}
    if (
        told is not None
    ):  # an early epoch, its weights as they stood, whatever the losses
        monkeypatch.setattr(es, "kept_choice", lambda losses: told)
    clock = {}
    members, found = es.learned_experts(feed, check, day, base, 4, quiet, clock)

    def stood(rows_feed, epochs):  # each epoch's ways, as experts.learning gives them
        steps = [
            experts.learning(rows_feed, screen.DECAY, seed) for seed in screen.SEEDS
        ]
        for s in steps:
            next(s)
        for _ in range(epochs):
            each = [next(s) for s in steps]
            yield {
                way: [{k: v.clone() for k, v in e[i].items()} for e in each]
                for i, way in enumerate(("last", "average"))
            }

    states = list(stood(screen.Subset(feed, before), found["run"]))
    losses = [es.quarter_losses(feed, quarter, s) for s in states]
    assert found["check"] == losses
    epoch, way = es.kept_choice(losses)
    assert (found["epochs"], found["way"]) == (epoch, way)
    # it stopped after PATIENCE epochs without a new least, or at the most it may learn
    totals = [min(e[w]["mean"] + e[w]["routed"] for w in e) for e in losses]
    best = int(np.argmin(totals)) + 1
    assert found["run"] == min(best + screen.PATIENCE, 4)
    assert found["run"] > epoch or told is None
    # the mixture was chosen by experts that had not seen the quarter, as they stood then
    wanted = es.chosen_mixture(
        es.Part(feed, quarter), day[quarter], states[epoch - 1][way], base, quiet
    )
    assert found["mixture"] == wanted
    # and what it gives has learned on all the rows, for the epochs and way kept
    again = list(stood(feed, epoch))[-1][way]
    for mine, theirs in zip(members, again, strict=True):
        assert all(torch.equal(mine[k], theirs[k]) for k in theirs)
    assert found["seeds"] == [1, 2]
    assert set(clock) == {"choose", "check", "mixture", "refit"}
    with pytest.raises(ValueError, match="days before 2017-10-01 and after"):
        es.learned_experts(feed, np.zeros_like(check), day, base, 1, quiet)


def test_whom_the_router_hears_by_band_and_by_situation(monkeypatch, small_screen):
    tiny(monkeypatch)
    import experts
    import torch

    long = helpers.made_up(9, 2018, 3, length=150)  # sessions of two hours and a half
    _, judge = screen.feeds(small_screen["learn"], long)
    members = drawn_members(size=1.0)
    rows = np.arange(judge.count)
    found = es.shares_of(judge, rows, members)
    assert found["experts"] == list(es.EXPERTS)
    index = torch.as_tensor(rows)
    x, _ = judge.inputs.batch(index)
    share = experts.forecast(members, x, range(1, 65))["share"].double().numpy()
    left = judge.left[index].numpy()
    minute = long[0]["minute"]
    assert minute.max() == left.max() == 148
    awake = np.arange(64)[None, :] <= left[:, None]
    vix = x[:, 966].numpy()
    assert es.SCALARS[966 - 960] == "vix"

    def mean(inside, lo, hi):
        mask = (awake & inside[:, None])[:, lo - 1 : hi]
        return share[:, lo - 1 : hi][mask].mean(axis=0)

    every = np.ones(len(rows), dtype=bool)
    for (lo, hi), shares in zip(screen.BANDS, found["bands"], strict=True):
        np.testing.assert_allclose(shares, mean(every, lo, hi), rtol=1e-6)
        assert sum(shares) == pytest.approx(1.0)
    situations = {
        "every row": every,
        "the first hour": minute < 60,
        "the last hour": left < 60,
        "the VIX above its usual": vix > 0,
        "the VIX below its usual": vix <= 0,
    }
    assert set(found["situations"]) == set(situations)
    for name, inside in situations.items():
        np.testing.assert_allclose(
            found["situations"][name], mean(inside, 16, 60), rtol=1e-6
        )


def test_the_screen_judges_the_experts_beside_the_tree_kept(monkeypatch, small_screen):
    tiny(monkeypatch)
    learn, judge = small_screen["learn"], small_screen["judge"]
    kept, theirs = kept_of(small_screen), small_screen["record"]
    record, learned = es.screened(
        learn, judge, kept, 1, theirs["judged_loss"]["tree"], quiet
    )
    f = record["karne"]["forecasters"]
    assert tuple(f) == NAMES
    # the tree and the ruler are judged as the screen judged them, pair for pair
    views = {"sized": "sized lean", "return": "tree", "ruler": "ruler"}
    for mine, name in views.items():
        for measure in ("mean", "t"):
            np.testing.assert_allclose(
                np.array(f[mine]["z"]["corr"][measure], dtype=float),
                np.array(
                    theirs["karne"]["forecasters"][name]["z"]["corr"][measure],
                    dtype=float,
                ),
                rtol=1e-6,
            )
    # the new direction is half the tree's and half the experts', by the mixture kept
    mixture = record["experts"]["mixture"]["kept"]
    assert learned["mixture"] == mixture and len(learned["members"]) == 2
    import torch

    device = torch.device("cpu")
    feed, judge_feed = screen.feeds(learn, judge)
    leans, tree_ = es.leans_of(learned["members"]), es.of_the_tree(kept, device)
    halves = {"sized": tree_["sized"], "experts": leans[mixture]}
    rows = screen.sample(feed.count, screen.SAMPLE)
    sizes = es.usual_sizes(feed, rows, halves)
    for name, values in sizes.items():
        assert learned["sizes"][name] == record["sizes"][name] == values.tolist()
    x, _ = judge_feed.inputs.batch(torch.arange(judge_feed.count))
    new = es.half(*halves.values(), tuple(sizes.values()))(x)["z"].numpy()
    target = judge_feed.targets(torch.arange(judge_feed.count), range(1, 65))
    awake, z = target["awake"].numpy() > 0, target["z"].numpy()
    day = judge[0]["day"]
    for h in (1, 20, 50):
        a, b = new[:, h - 1], z[:, h - 1]
        mine = awake[:, h - 1]
        a, b = a - a[mine].mean(), b - b[mine].mean()
        each = [
            (a[mine & (day == d)] * b[mine & (day == d)]).sum()
            / math.sqrt(
                (a[mine & (day == d)] ** 2).sum() * (b[mine & (day == d)] ** 2).sum()
            )
            for d in np.unique(day)
        ]
        assert f["new"]["z"]["corr"]["mean"][h - 1] == pytest.approx(
            np.mean(each), abs=1e-6
        ), h
    levels, margins = record["asked"]["levels"], record["asked"]["margins"]
    assert set(levels) == set(NAMES)
    assert list(margins) == [f"{a} over {b}" for a, b in es.PAIRS]
    for a, b in es.PAIRS:
        gap = levels[a]["mean"] - levels[b]["mean"]
        assert margins[f"{a} over {b}"]["mean"] == pytest.approx(gap, abs=1e-12)
    assert set(record["timing"]) == set(es.work_of(record["rows"], 1, 1))
    assert record["rows"] == theirs["rows"]


def test_the_commands_run_the_placebo_and_then_the_screen(
    monkeypatch, small_screen, capsys
):
    tiny(monkeypatch)
    import torch

    folder, asked = small_screen["folder"], []
    walk = np.random.default_rng(5)

    def tables(data, source, years, days=None):
        asked.append((source, years))
        net, curve, cost = small_screen["learn" if len(years) == 2 else "judge"]
        if source == "random":  # other inputs, so the tree kept has never seen them
            net = net | {
                k: walk.normal(size=net[k].shape).astype(np.float32)
                for k in ("channels", "scalars")
            }
        return net, curve, cost

    monkeypatch.setattr(screen, "tables", tables)
    monkeypatch.setattr(es, "PAIRS", es.PAIRS)
    monkeypatch.setattr(screen, "EPOCHS", 1)
    monkeypatch.setattr(es.screened, "__defaults__", (1, None, quiet))
    run = [str(small_screen["data"])]
    with pytest.raises(SystemExit, match="usage"):
        es.main(["watch"])
    with pytest.raises(SystemExit, match="run the experts' placebo first"):
        es.main(["screen", *run])
    es.main(["placebo", *run])
    assert asked == [("random", (2016, 2017)), ("random", (2018,))]
    placebo = json.loads((folder / "placebo-experts.json").read_text())
    assert placebo["tree"] == small_screen["stamp"]
    assert placebo["code"] == es.fingerprint()
    assert not list(folder.glob("experts-*.json"))
    assert not (folder / "experts.pt").exists()  # only a screen keeps its experts
    placebo["verdict"]["passed"] = True  # four days of noise may reach three by luck
    (folder / "placebo-experts.json").write_text(json.dumps(placebo))
    capsys.readouterr()

    last = folder / "screen-2026-12-25-1648.json"
    record = json.loads(last.read_text())
    record["judged_loss"]["tree"]["sized"] *= 1.01  # another tree's loss
    held = last.read_text()
    last.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="the tree kept is not the screen's"):
        es.main(["screen", *run])
    last.write_text(held)
    asked.clear()
    es.main(["screen", *run])
    assert asked == [("real", (2016, 2017)), ("real", (2018,))]
    (path,) = folder.glob("experts-*.json")
    record = json.loads(path.read_text())
    out = capsys.readouterr().out
    assert "the tree kept gives" not in out  # the log is quiet here
    assert "screen: done" in out and es.said(record) in out
    stored = torch.load(folder / "experts.pt", weights_only=True)
    assert stored["stamp"] == record["run_utc"]
    assert stored["tree"] == record["tree"] == small_screen["stamp"]
    assert stored["mixture"] == record["experts"]["mixture"]["kept"]
    assert stored["sizes"] == record["sizes"] and len(stored["members"]) == 2
    assert "The screen of" in (folder / "experts.html").read_text()
    # the screen's own records are untouched and still valid
    assert screen.refusal(folder, "without-qqq", screen.fingerprint()) is None
