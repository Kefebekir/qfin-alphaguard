"""The curve's targets (research/kutbit/curve_data.py): every row's move to any later minute,
reckoned from a few numbers stored once a row, exactly as labels.targets reckons it."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from qfin_alphaguard.kutbit.features import Day

HERE = Path(__file__).parents[1] / "research" / "kutbit"
sys.path.insert(0, str(HERE))


def loaded(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cd = loaded("kutbit_curve_data", HERE / "curve_data.py")
made = loaded(
    "kutbit_net_data_tests_for_curve", Path(__file__).parent / "test_kutbit_net_data.py"
)
import net_data
import skill
from labels import HORIZONS, labels, targets


def quiet(*_):
    pass


def session(rng, n: int, beta: float = 0.8) -> Day:
    """A made-up session of n minutes whose prices wander and whose usual moves differ by the
    minute."""
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-3, n)))
    open_ = np.concatenate([[100.0], close[:-1] * np.exp(rng.normal(0, 3e-4, n - 1))])
    return Day(
        open=open_,
        high=np.maximum(open_, close) * 1.001,
        low=np.minimum(open_, close) * 0.999,
        close=close,
        volume=rng.uniform(100, 1000, n),
        seen=np.ones(n, dtype=bool),
        profile=np.full(n, 500.0),
        news=np.zeros(n),
        swing=rng.uniform(5e-4, 3e-3, n),
        habit=np.zeros(n),
        minutes=n,
        prev_close=100.0,
        vol=0.02,
        vix=20.0,
        news_before=0,
        etf=False,
        beta=beta,
    )


@pytest.mark.parametrize("n", [390, 210, 2])
def test_every_horizon_is_labels_targets_bit_for_bit(n):
    rng = np.random.default_rng(n)
    own, market = session(rng, n, beta=1.3), session(rng, n, beta=0.0)
    curve = cd.session_fields(own, market)
    rows = np.arange(n - 1)
    horizons = tuple(range(1, n + 3))  # past the close too
    theirs = targets(own, market, horizons)
    for h in horizons:
        mine = cd.curve_targets(curve, rows, h)
        want = theirs[h]
        assert np.array_equal(mine["ret"], want["ret"][:-1])
        assert np.array_equal(mine["apart"], want["apart"][:-1])
        assert np.array_equal(mine["scale"], want["scale"][:-1])
        assert np.array_equal(
            mine["z"], np.clip(want["z"][:-1], -skill.CLIP_TARGET, skill.CLIP_TARGET)
        )
        assert np.array_equal(mine["cut"], want["cut"][:-1])
    paths = cd.curve_paths(curve, rows, horizons)
    prices = (market.open, market.high, market.low, market.close)
    of_market = labels(*prices, horizons)
    for col, h in enumerate(horizons):
        assert np.array_equal(paths["worst"][:, col], theirs[h]["worst"][:-1])
        assert np.array_equal(paths["best"][:, col], theirs[h]["best"][:-1])
        assert np.array_equal(paths["market_worst"][:, col], of_market[h]["worst"][:-1])
        assert np.array_equal(paths["market_best"][:, col], of_market[h]["best"][:-1])


def test_a_session_s_stored_numbers():
    rng = np.random.default_rng(1)
    own, market = session(rng, 6, beta=0.7), session(rng, 6)
    f = cd.session_fields(own, market)
    assert np.array_equal(f["o"], own.open[1:]) and np.array_equal(
        f["c"], own.close[1:]
    )
    assert np.array_equal(f["qo"], market.open[1:])
    assert np.array_equal(f["qc"], market.close[1:])
    assert np.array_equal(f["lo"], own.low[1:]) and np.array_equal(
        f["hi"], own.high[1:]
    )
    assert np.array_equal(f["qlo"], market.low[1:])
    assert np.array_equal(f["qhi"], market.high[1:])
    squares = np.cumsum(own.swing**2)
    assert np.array_equal(f["a"], squares[:5])  # bars 0 .. t
    assert np.array_equal(f["b"], squares[1:])  # bars 0 .. t + 1
    assert f["beta"].tolist() == [0.7] * 5 and f["left"].tolist() == [4, 3, 2, 1, 0]
    assert {k: v.dtype for k, v in f.items()} == {
        k: np.dtype(t) for k, t in cd.FIELDS.items()
    }
    with pytest.raises(ValueError, match="same minutes"):
        cd.session_fields(own, session(rng, 5))


def test_a_kutbit_sleeps_once_its_minute_is_past_the_close():
    rng = np.random.default_rng(2)
    curve = cd.session_fields(session(rng, 10), session(rng, 10))
    rows = np.arange(9)
    assert cd.awake(curve, rows, 1).all()
    assert cd.awake(curve, rows, 9).tolist() == [True] + [False] * 8
    assert cd.awake(curve, rows, 4).tolist() == [True] * 6 + [False] * 3
    for h in (1, 4, 9, 12):
        assert np.array_equal(
            cd.awake(curve, rows, h), ~cd.curve_targets(curve, rows, h)["cut"]
        )
    # past the close, a horizon holds to the last bar: the same as the longest awake one
    assert np.array_equal(
        cd.curve_targets(curve, rows, 12)["apart"][3],
        cd.curve_targets(curve, rows, 6)["apart"][3],
    )
    with pytest.raises(ValueError, match="at least one minute"):
        cd.curve_targets(curve, rows, 0)
    with pytest.raises(ValueError, match="at least one minute"):
        cd.curve_paths(curve, rows, (0, 3))


def test_the_checked_sessions_spread_over_the_year():
    assert cd.spread(1000) == {0, 250, 500, 749, 999}
    assert cd.spread(3) == {0, 1, 2}


# --- the build ------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    """The made-up rows of the data tests, built by net_data."""
    data = made.store(tmp_path)
    for source in net_data.SOURCES:
        net_data.build(data, source, log=quiet)
    return data


def test_the_build_gives_the_network_s_targets_at_the_old_horizons(store):
    said = []
    cd.build(store, log=said.append)
    assert len([s for s in said if " rows (" in s]) == 2 * len(net_data.YEARS)
    for source in net_data.SOURCES:
        net = net_data.load(store, source, (2020, 2021))
        curve = cd.load(store, source, (2020, 2021))
        rows = np.arange(len(net["day"]))
        assert len(curve["o"]) == len(rows)
        for i, h in enumerate(HORIZONS):
            mine = cd.curve_targets(curve, rows, h)
            assert np.array_equal(mine["z"], net["z"][:, i])
            assert np.array_equal(mine["apart"], net["apart"][:, i])
    walks = cd.load(store, "random", (2016,))["c"]
    assert not np.array_equal(walks, cd.load(store, "real", (2016,))["c"])


def test_a_curve_that_is_not_the_network_s_stops_the_build(store, monkeypatch):
    honest = cd.session_fields

    def planted(own, market):
        found = honest(own, market)
        found["c"] = found["c"].copy()
        found["c"][3] *= 1.0001
        return found

    monkeypatch.setattr(cd, "session_fields", planted)
    with pytest.raises(ValueError, match="differs from the network's"):
        cd.build(store, log=quiet)


def test_a_curve_wrong_only_at_long_horizons_is_caught_by_labels_targets(
    store, monkeypatch
):
    honest = cd.curve_targets

    def planted(curve, rows, h):
        found = honest(curve, rows, h)
        if h > max(HORIZONS):
            found["apart"] = found["apart"] + 1e-12
        return found

    monkeypatch.setattr(cd, "curve_targets", planted)
    with pytest.raises(ValueError, match="differs from labels.py"):
        cd.build(store, log=quiet)


def test_rows_out_of_the_network_s_order_stop_the_build(store, monkeypatch):
    honest = cd.sessions

    def swapped(data, source, year, names):
        found = list(honest(data, source, year, names))
        found[0], found[1] = found[1], found[0]
        yield from found

    monkeypatch.setattr(cd, "sessions", swapped)
    with pytest.raises(ValueError, match="not the network's|differs"):
        cd.build(store, log=quiet)


def test_a_year_built_already_is_skipped_and_one_of_other_rows_is_built_again(store):
    cd.build(store, log=quiet)
    said = []
    cd.build(store, log=said.append)
    assert sum("already" in s for s in said) == 2 * len(net_data.YEARS)
    record = net_data.folder(store, "random") / "manifest.json"
    rows = json.loads(record.read_text())
    rows["2019"]["code"] = {"net_data.py": "another"}
    record.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="random \\[2019\\]: not built from today's"):
        cd.load(store, "random", (2019,))
    cd.load(store, "real", (2019,))


def test_load_refuses_other_code_and_years_after_2021(store, monkeypatch):
    cd.build(store, log=quiet)
    cd.load(store, "real", (2016,))
    with pytest.raises(ValueError, match="2022-2026"):
        cd.load(store, "real", (2022,))
    with pytest.raises(ValueError, match="2022-2026"):
        cd.build(store, years=(2021, 2022), log=quiet)
    monkeypatch.setattr(cd, "fingerprint", lambda: {"curve_data.py": "another"})
    with pytest.raises(ValueError, match="not built from today's"):
        cd.load(store, "real", (2016,))


def test_rows_of_another_instrument_stop_the_build_even_with_the_same_targets(
    store, monkeypatch
):
    honest = cd.sessions

    def renumbered(data, source, year, names):
        for day, number, own, market in honest(data, source, year, names):
            yield day, number + 1, own, market

    monkeypatch.setattr(cd, "sessions", renumbered)
    with pytest.raises(ValueError, match="the rows' instrument is not the network's"):
        cd.build(store, log=quiet)


def test_each_old_horizon_and_each_target_is_checked(store, monkeypatch):
    honest = cd.curve_targets
    for h_wrong, key in ((15, "z"), (60, "apart")):

        def planted(curve, rows, h, h_wrong=h_wrong, key=key):
            found = honest(curve, rows, h)
            if h == h_wrong:
                found[key] = found[key] + 1e-12
            return found

        monkeypatch.setattr(cd, "curve_targets", planted)
        with pytest.raises(ValueError, match=f"{key} at {h_wrong} minutes differs"):
            cd.build(store, log=quiet)


def test_a_year_whose_record_changed_is_built_again(store):
    cd.build(store, log=quiet)
    record = cd.folder(store, "random") / "manifest.json"
    made = json.loads(record.read_text())
    made["2020"]["made"]["code"] = {"curve_data.py": "another"}
    record.write_text(json.dumps(made))
    said = []
    cd.build(store, log=said.append)
    again = [s for s in said if not s.endswith("already")]
    assert len(again) == 1 and again[0].startswith("random 2020: ")
    cd.load(store, "random", (2020,))


def test_the_paths_are_the_same_gathered_in_any_chunks(monkeypatch):
    rng = np.random.default_rng(4)
    curves = [cd.session_fields(session(rng, n), session(rng, n)) for n in (40, 7, 25)]
    curve = {k: np.concatenate([c[k] for c in curves]) for k in cd.FIELDS}
    rows = np.arange(len(curve["o"]))
    horizons = (1, 3, 9, 30, 41)
    whole = cd.curve_paths(curve, rows, horizons)
    monkeypatch.setattr(cd, "PATH_CELLS", 50)
    chunked = cd.curve_paths(curve, rows, horizons)
    for name in whole:
        assert np.array_equal(whole[name], chunked[name])
    one = cd.curve_paths(curve, rows[::3], (9,))
    assert np.array_equal(one["worst"][:, 0], whole["worst"][::3, 2])


@pytest.mark.parametrize("field", ["lo", "hi", "qlo", "qhi"])
def test_a_wrong_low_or_high_is_caught_by_labels(store, monkeypatch, field):
    honest = cd.session_fields

    def planted(own, market):
        found = honest(own, market)
        found[field] = found[field] * (0.999 if field.endswith("lo") else 1.001)
        return found

    monkeypatch.setattr(cd, "session_fields", planted)
    with pytest.raises(ValueError, match="differs from labels.py"):
        cd.build(store, log=quiet)


def test_the_hedged_path_is_the_hedged_value_at_each_close():
    rng = np.random.default_rng(5)
    n = 30
    own, market = session(rng, n, beta=1.4), session(rng, n, beta=0.0)
    curve = cd.session_fields(own, market)
    rows = np.arange(n - 1)
    horizons = (1, 2, 5, 17, 29, 35)
    paths = cd.curve_paths(curve, rows, horizons)
    for col, h in enumerate(horizons):
        for t in rows:
            k = np.arange(min(h - 1, n - 2 - t) + 1)
            entry, q_entry = own.open[t + 1], market.open[t + 1]
            value = (own.close[t + 1 + k] / entry - 1) - 1.4 * (
                market.close[t + 1 + k] / q_entry - 1
            )
            assert paths["hedged_worst"][t, col] == value.min()
            assert paths["hedged_best"][t, col] == value.max()
        apart = cd.curve_targets(curve, rows, h)["apart"]
        assert (paths["hedged_worst"][:, col] <= apart).all()
        assert (apart <= paths["hedged_best"][:, col]).all()
    first = cd.curve_targets(curve, rows, 1)["apart"]
    assert np.array_equal(paths["hedged_worst"][:, 0], first)
    assert np.array_equal(paths["hedged_best"][:, 0], first)
