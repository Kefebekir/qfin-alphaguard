"""Trees for days they never learned (research/kutbit/crossfit.py).

The tests that need PyTorch run in data/llmenv and are skipped elsewhere:

    PYTHONPATH=src data/llmenv/bin/python -m pytest tests/test_kutbit_crossfit.py
"""

import importlib.util
import sys
from datetime import date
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


cf = loaded("kutbit_crossfit", HERE / "crossfit.py")
screen = cf.screen
helpers = loaded(
    "kutbit_screen_tests_for_crossfit", Path(__file__).parent / "test_kutbit_screen.py"
)
helpers.screen = screen
CHOSEN = {"epochs": 2, "way": "average"}
KEY = {"source": "random", "code": {"tree.py": "a"}}


def quiet(*_):
    pass


def ordinals(*days) -> np.ndarray:
    return np.array([date(*d).toordinal() for d in days])


def test_a_session_is_in_the_half_year_of_its_date():
    day = ordinals(
        (2016, 1, 4), (2016, 6, 30), (2016, 7, 1), (2016, 12, 30), (2017, 6, 30)
    )
    assert cf.half_of(day).tolist() == [0, 0, 1, 1, 2]
    # rows in any order, a day's rows together or not
    assert cf.half_of(day[[4, 0, 2, 0]]).tolist() == [2, 0, 1, 0]
    assert cf.HALVES[cf.half_of(ordinals((2017, 7, 3)))[0]] == "2017 H2"
    with pytest.raises(ValueError, match="2016 H1, 2016 H2, 2017 H1, 2017 H2"):
        cf.half_of(ordinals((2017, 7, 3), (2018, 1, 2)))


# --- with PyTorch ---------------------------------------------------------------------------


def four_halves():
    """Two sessions of each half-year."""
    starts = [(1, 2016, 4), (7, 2016, 5), (1, 2017, 4), (7, 2017, 5)]
    return helpers.joined(
        *(
            helpers.made_up(i, year, 2, start=date(year, month, dom))
            for i, (month, year, dom) in enumerate(starts, start=1)
        )
    )


@pytest.fixture
def feed(monkeypatch):
    torch = pytest.importorskip("torch")
    helpers.small(monkeypatch)
    helpers.tiny_tree(monkeypatch)
    helpers.two_seeds(monkeypatch)
    monkeypatch.setattr(screen.net_harness, "device", lambda: torch.device("cpu"))
    learn, _ = screen.feeds(four_halves(), helpers.judged_tables())
    return learn


def halves_of_the_rows() -> np.ndarray:
    return cf.half_of(four_halves()[0]["day"])


def same(a: list[dict], b: list[dict]) -> bool:
    import torch

    return len(a) == len(b) and all(
        list(x) == list(y) and all(torch.equal(x[k], y[k]) for k in x)
        for x, y in zip(a, b, strict=True)
    )


@pytest.mark.parametrize(("way", "place"), [("last", 0), ("average", 1)])
def test_an_ensemble_learns_as_the_screen_s_own(feed, way, place):
    import tree

    rows = np.arange(30, 330)
    found = cf.ensemble(feed, rows, 2, way)
    for seed, member in zip(screen.SEEDS, found, strict=True):
        steps = tree.learning(screen.Subset(feed, rows), screen.DECAY, seed)
        for _ in range(3):  # the weights as they start, then two epochs
            stood = next(steps)
        assert same([member], [stood[place]])
    assert not same(found[:1], found[1:])  # another seed, another tree


def test_each_half_year_s_trees_never_saw_it(monkeypatch, feed):
    half, told = halves_of_the_rows(), []

    def ensemble(its_feed, rows, epochs, way):
        told.append((its_feed is feed, rows, epochs, way))
        return [{"w": feed.left[:1] + len(told)}]

    monkeypatch.setattr(cf, "ensemble", ensemble)
    found, learned = cf.trees(feed, half, CHOSEN, None, KEY, quiet)
    assert learned == 4 and len(told) == 4
    for place, (its_own, rows, epochs, way) in enumerate(told):
        assert its_own and (epochs, way) == (2, "average")
        assert rows.tolist() == np.flatnonzero(half != place).tolist()
        assert not np.isin(np.flatnonzero(half == place), rows).any()
    # in the half-years' order
    first = [int(members[0]["w"][0]) - int(feed.left[0]) for members in found]
    assert first == [1, 2, 3, 4]


def test_a_run_that_was_stopped_goes_on_with_the_half_years_it_lacks(
    monkeypatch, feed, tmp_path
):
    half, path = halves_of_the_rows(), tmp_path / "deep" / "folds.pt"
    whole, learned = cf.trees(feed, half, CHOSEN, None, KEY, quiet)
    assert learned == 4
    ensemble, calls = cf.ensemble, []

    def stopping(*args):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(args)
        return ensemble(*args)

    monkeypatch.setattr(cf, "ensemble", stopping)
    with pytest.raises(KeyboardInterrupt):
        cf.trees(feed, half, CHOSEN, path, KEY, quiet)
    assert path.exists()
    monkeypatch.setattr(cf, "ensemble", ensemble)
    said = []
    found, learned = cf.trees(feed, half, CHOSEN, path, KEY, said.append)
    assert learned == 2
    assert [line.split(":")[0].strip() for line in said] == list(cf.HALVES)
    assert ["kept" in line for line in said] == [True, True, False, False]
    # the same trees as a run that was never stopped, and none left to learn
    assert all(same(a, b) for a, b in zip(found, whole, strict=True))
    again, learned = cf.trees(feed, half, CHOSEN, path, KEY, quiet)
    assert learned == 0
    assert all(same(a, b) for a, b in zip(again, whole, strict=True))


@pytest.mark.parametrize(
    "change",
    [
        lambda mp, feed: (CHOSEN | {"epochs": 1}, KEY),
        lambda mp, feed: (CHOSEN | {"way": "last"}, KEY),
        lambda mp, feed: (CHOSEN, KEY | {"source": "real"}),
        lambda mp, feed: (CHOSEN, KEY | {"code": {"tree.py": "b"}}),
        lambda mp, feed: mp.setattr(screen, "SEEDS", (1, 3)) or (CHOSEN, KEY),
        lambda mp, feed: mp.setattr(feed, "count", feed.count - 1) or (CHOSEN, KEY),
    ],
)
def test_trees_kept_under_another_key_are_learned_again(
    monkeypatch, feed, tmp_path, change
):
    path = tmp_path / "folds.pt"
    monkeypatch.setattr(cf, "ensemble", lambda *_: [{"w": feed.left[:1]}])
    half = halves_of_the_rows()
    assert cf.trees(feed, half, CHOSEN, path, KEY, quiet)[1] == 4
    assert cf.trees(feed, half, CHOSEN, path, KEY, quiet)[1] == 0
    chosen, key = change(monkeypatch, feed)
    assert cf.trees(feed, half, chosen, path, key, quiet)[1] == 4
    assert cf.trees(feed, half, chosen, path, key, quiet)[1] == 0


def test_a_run_stopped_while_writing_leaves_the_trees_kept_as_they_were(
    monkeypatch, feed, tmp_path
):
    import torch

    path, trees = tmp_path / "folds.pt", {"2016 H1": [{"w": torch.ones(3)}]}
    cf.store(path, KEY, trees)

    def broken(what, to):
        Path(to).write_bytes(b"half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(torch, "save", broken)
        with pytest.raises(KeyboardInterrupt):
            cf.store(path, KEY, trees | {"2016 H2": [{"w": torch.zeros(3)}]})
    assert same(cf.stored(path, KEY)["2016 H1"], trees["2016 H1"])
    assert list(cf.stored(path, KEY)) == ["2016 H1"]
    assert cf.stored(path, KEY | {"source": "real"}) == {}
    assert cf.stored(None, KEY) == cf.stored(tmp_path / "none.pt", KEY) == {}
