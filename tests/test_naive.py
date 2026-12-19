"""The naive before/after baseline (caz.naive), on simulated data."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from caz import naive as nv
from caz import zone_panel as zp

START = 400  # week index of the simulated charging start
EFFECT = -2.0
TREND = -1.5  # µg/m³ per year, everywhere


def simulate(rng: np.random.Generator, effect: float = EFFECT) -> tuple[dict, dict, pd.Series]:
    """Inside monitors and control sites sharing a national trend and seasonality, the zone's
    monitors with a step `effect` from START; 'observed' adds a common weather term."""
    weeks = zp.calendar()
    t = np.arange(len(weeks))
    common = 35 + TREND * t / 52 + 4 * np.cos(2 * np.pi * t / 52)
    weather = rng.normal(0, 2, len(weeks))  # the same weather everywhere

    def site(level: float, step: float) -> np.ndarray:
        return common + level + step * (t >= START) + rng.normal(0, 0.5, len(weeks))

    inside = {"normalised": pd.DataFrame({"m0": site(5, effect), "m1": site(3, effect)},
                                         index=weeks)}  # fmt: skip
    names = [f"c{i}" for i in range(12)]
    controls = {"normalised": pd.DataFrame({n: site(rng.normal(0, 3), 0) for n in names},
                                           index=weeks)}  # fmt: skip
    for d in (inside, controls):
        d["observed"] = d["normalised"].add(weather, axis=0)
    cities = pd.Series([f"city{i // 2}" for i in range(12)], index=names)
    return inside, controls, cities


@pytest.fixture(scope="module")
def data():
    inside, controls, cities = simulate(np.random.default_rng(3))
    start_date = zp.calendar()[START].date()
    return nv.panels("bristol", start_date, inside, controls, cities), controls


def test_welch_change_matches_known_values() -> None:
    before, after = np.array([1.0, 2.0, 3.0, np.nan]), np.array([4.0, 5.0, 6.0, 7.0])
    c = nv.welch_change(before, after)
    assert c.change == pytest.approx(3.5) and (c.n_before, c.n_after) == (3, 4)
    assert c.lower_95 < 3.5 < c.upper_95
    expected = stats.ttest_ind([4.0, 5.0, 6.0, 7.0], [1.0, 2.0, 3.0], equal_var=False)
    assert c.p_value == pytest.approx(expected.pvalue)
    assert c.percent == pytest.approx(175.0)
    with pytest.raises(ValueError):
        nv.welch_change(np.array([1.0]), after)


def test_windows_match_the_causal_design(data) -> None:
    panels, _ = data
    w = nv.windows(panels["normalised"])
    before, after = w["year1"]
    assert (before.stop - before.start, after.start, after.stop) == (52, START, START + 52)
    assert set(w) == {"year1", "year2", "all"}


def test_naive_is_biased_by_the_trend_and_the_2x2_removes_it(data) -> None:
    """Simulation test: the before/after includes the national fall (about one year of
    trend between the window centres); the 2x2 difference-in-differences recovers the effect."""
    panels, _ = data
    rows = pd.DataFrame(nv.zone_rows(panels["observed"], panels["normalised"]))
    year1 = rows[rows["window_name"] == "year1"].set_index("step")
    assert year1.loc["normalised", "change"] == pytest.approx(EFFECT + TREND, abs=0.4)
    assert year1.loc["did", "change"] == pytest.approx(EFFECT, abs=0.4)
    assert year1.loc["did", "lower_95"] < EFFECT < year1.loc["did", "upper_95"]
    assert abs(year1.loc["raw", "change"] - year1.loc["normalised", "change"]) < 1.0


def test_placebos_show_the_trend_where_there_is_no_zone(data) -> None:
    panels, controls = data
    rows = pd.DataFrame(nv.placebo_rows(panels["observed"], panels["normalised"], controls))
    year1 = rows[rows["window_name"] == "year1"]
    assert set(year1["site"]) == set(panels["normalised"].donors.columns)
    norm = year1[year1["step"] == "normalised"]
    assert norm["change"].mean() == pytest.approx(TREND, abs=0.4)
    assert (norm["p_value"] < 0.05).mean() > 0.8  # the naive test flags sites with no zone
    did = year1[year1["step"] == "did"]
    assert did["change"].abs().mean() < 0.5


def test_start_week_between_periods() -> None:
    """A start date that is not a Monday: its week is in neither period."""
    inside, controls, cities = simulate(np.random.default_rng(4))
    start_date = zp.calendar()[START].date() - dt.timedelta(days=3)
    p = nv.panels("bristol", start_date, inside, controls, cities)["normalised"]
    before, after = nv.windows(p)["year1"]
    assert before.stop == START - 1 and after.start == START
