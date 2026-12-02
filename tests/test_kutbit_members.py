"""Each member of the screen's ensemble judged alone beside it (research/kutbit/members.py).

The test that needs PyTorch runs in data/llmenv and is skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_members.py
"""

import importlib.util
import json
import math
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


members = loaded("kutbit_members", HERE / "members.py")
screen = members.screen
# the screen's test helpers, made to build their sessions with the screen members.py uses
helpers = loaded(
    "kutbit_screen_tests_for_members", Path(__file__).parent / "test_kutbit_screen.py"
)
helpers.screen = screen


def quiet(*_):
    pass


def made_up_karne(correlations: dict, margins: dict) -> dict:
    """A karne holding only the return's correlations, `correlations` giving six band means
    for each forecaster, and each member's margins over the tree, `margins` giving six (mean,
    t) for each seed."""
    return {
        "forecasters": {
            name: {"z": {"corr_bands": [{"mean": v, "t": 1.0} for v in means]}}
            for name, means in correlations.items()
        },
        "margins": {
            f"seed {seed} over tree": {
                "z": {"bands": [{"mean": a, "t": b} for a, b in pairs]}
            }
            for seed, pairs in margins.items()
        },
    }


def test_the_reading_names_the_best_member_and_where_the_first_seed_ranks():
    nan = math.nan
    karne = made_up_karne(
        {
            "tree": [0.010] * 6,
            "seed 1": [0.02, 0.01, 0.01, 0.03, 0.03, 0.03],
            "seed 2": [0.01, 0.02, 0.015, 0.01, 0.02, nan],
            "seed 3": [0.00, 0.00, 0.02, 0.02, 0.01, 0.00],
        },
        {
            1: [(0.01, 2.5)] * 6,
            # a t with no day-to-day spread, infinite, is not counted either way
            2: [(-0.001, -0.5)] * 4 + [(-0.001, math.inf), (nan, nan)],
            3: [
                (0.001, 1.5),  # above the ensemble, but not at a t of 2
                (-0.01, -2.1),
                (0.0, 0.0),
                (0.002, 2.0),
                (0.0, nan),
                (-0.002, -3.0),
            ],
        },
    )
    found = members.reading(karne, [1, 2, 3])
    assert [r["band"] for r in found] == [list(b) for b in screen.BANDS]
    assert [r["best"] for r in found] == [1, 2, 3, 1, 1, 1]
    # 1-5: first; 6-15: second to seed 2; 16-30: last of three
    assert [r["first_rank"] for r in found] == [1, 2, 3, 1, 1, 1]
    assert [r["above"] for r in found] == [2, 1, 1, 2, 1, 1]
    assert [r["ahead"] for r in found] == [1, 1, 1, 2, 1, 1]
    assert [r["behind"] for r in found] == [0, 1, 0, 0, 0, 1]
    assert found[0]["tree"] == 0.010 and found[0]["members"] == pytest.approx(0.01)
    assert found[5]["members"] == pytest.approx(
        0.015
    )  # a member with no number left out
    said = members.said(found, [1, 2, 3])
    assert "31-60 min 1 of 3, 61-120 min 1 of 3, 121-389 min 1 of 3" in said
    assert "2 of 3, 1 of 3, 1 of 3" in said


def test_it_waits_for_a_screen_that_kept_an_ensemble(tmp_path):
    code = {name: "a" for name in screen.CODE}
    assert members.refusal(tmp_path, code) == "run the placebo first"
    (tmp_path / "placebo.json").write_text(
        json.dumps({"verdict": {"passed": True}, "code": code})
    )
    one = {"run_utc": "2026-12-01 23:14", "code": code, "tree": {"epochs": 1}}
    (tmp_path / "screen-2026-12-01-2314.json").write_text(json.dumps(one))
    (tmp_path / "tree.pt").write_bytes(b"")
    np.savez(tmp_path / "ruler.npz", stamp=np.array("2026-12-01 23:14"))
    assert "one tree" in members.refusal(tmp_path, code)
    alone = one | {
        "tree": {"epochs": 1, "seeds": [1]}
    }  # an ensemble of one is one tree
    (tmp_path / "screen-2026-12-01-2314.json").write_text(json.dumps(alone))
    assert "one tree" in members.refusal(tmp_path, code)
    five = one | {"tree": {"epochs": 1, "seeds": [1, 2, 3, 4, 5]}}
    (tmp_path / "screen-2026-12-01-2314.json").write_text(json.dumps(five))
    assert members.refusal(tmp_path, code) is None
    # the screen's own waits come first: a screen on other code is run again
    assert "run the placebo again" in members.refusal(tmp_path, code | {"tree.py": "b"})
    assert (
        "members.py" not in screen.CODE
    )  # writing it leaves the screen's records valid


def test_each_member_is_judged_alone_beside_the_ensemble(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    helpers.small(monkeypatch)
    helpers.tiny_tree(monkeypatch)
    helpers.two_seeds(monkeypatch)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    learn, judge = helpers.learning_tables(), helpers.judged_tables()
    record, learned = screen.screened(learn, judge, epochs=1, log=quiet)
    kept = {k: learned[k] for k in ("members", "arrays", "scales")}
    seeds = record["tree"]["seeds"]
    found = members.judged_members(learn, judge, kept, seeds, log=quiet)
    k, theirs = found["karne"], record["karne"]["forecasters"]
    assert found["seeds"] == [1, 2]
    assert set(k["forecasters"]) == {"tree", "seed 1", "seed 2"}
    assert set(k["margins"]) == {"seed 1 over tree", "seed 2 over tree"}
    assert k["margins"]["seed 1 over tree"]["z"]["measure"] == "corr"
    # the ensemble as the screen judged it, with its scales; the first seed alone as the
    # screen's one tree, whose values were not scaled
    for spec in ("z", "size", "worst", "best"):
        mine, wanted = k["forecasters"], theirs
        np.testing.assert_array_equal(
            mine["tree"][spec]["corr"]["mean"], wanted["tree"][spec]["corr"]["mean"]
        )
        np.testing.assert_array_equal(
            mine["seed 1"][spec]["corr"]["mean"],
            wanted["one tree"][spec]["corr"]["mean"],
        )
    np.testing.assert_array_equal(
        k["forecasters"]["tree"]["up"]["loss"], theirs["tree"]["up"]["loss"]
    )
    # a member's chances are its own, not the scaled ones the screen gave one tree
    assert not np.array_equal(
        k["forecasters"]["seed 1"]["up"]["loss"],
        theirs["one tree"]["up"]["loss"],
        equal_nan=True,
    )
    assert not np.array_equal(
        k["forecasters"]["seed 2"]["z"]["corr"]["mean"],
        k["forecasters"]["seed 1"]["z"]["corr"]["mean"],
        equal_nan=True,
    )
    # each member's Brier score is its own chances', as tree.forecast gives them, pair by pair
    import tree

    _, judge_feed = screen.feeds(learn, judge)
    every = torch.arange(judge_feed.count)
    x, _ = judge_feed.inputs.batch(every)
    target = judge_feed.targets(every, range(1, 65))
    awake = target["awake"] > 0
    for seed, params in zip(seeds, kept["members"], strict=True):
        p = tree.forecast(params, x, range(1, 65))["up"].double()
        missed = torch.where(awake, (p - target["up"]) ** 2, 0.0).sum(dim=0)
        np.testing.assert_allclose(
            k["forecasters"][f"seed {seed}"]["up"]["loss"][:60],
            (missed / awake.sum(dim=0)).numpy()[:60],
            rtol=1e-5,
        )
    with pytest.raises(ValueError, match="3 seeds for 2 members"):
        members.forecasters_of(kept, [1, 2, 3], torch.device("cpu"))
    # the record and its page
    record = found | {
        "run_utc": "2026-12-02 10:00",
        "screen": "2026-12-01 23:14",
        "reading": members.reading(k, seeds),
    }
    path = members.write(tmp_path, record)
    page = path.read_text()
    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    assert (
        "The ensemble&#x27;s members, each alone, on 2018" not in page
    )  # a heading, unescaped
    assert "The ensemble's members, each alone, on 2018" in page
    assert "the first seed ranked 31-64 min" in page
    assert page.count("seed 1: ahead") == 2 and page.count("seed 2: ahead") == 2
    assert ">the ensemble<" in page and ">seed 2<" in page
    back = json.loads((tmp_path / "members-2026-12-02-1000.json").read_text())
    assert back["seeds"] == [1, 2] and back["screen"] == "2026-12-01 23:14"
