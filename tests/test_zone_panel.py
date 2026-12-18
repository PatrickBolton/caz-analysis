"""Design rules for a zone's weekly panel (no database)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from caz import zone_panel as zp

WEEKS = zp.calendar()


def test_calendar_is_monday_weeks_2016_to_2025() -> None:
    assert WEEKS[0].date() == dt.date(2016, 1, 4) and WEEKS[-1].date() == dt.date(2025, 12, 22)
    assert (WEEKS.day_of_week == 0).all()


def test_a_thursday_start_leaves_its_week_out_of_both_periods() -> None:
    pre_first, pre_end, start = zp.design_weeks(dt.date(2023, 6, 1), WEEKS)  # Glasgow
    assert WEEKS[start].date() == dt.date(2023, 6, 5)  # first full week
    assert WEEKS[pre_end - 1].date() == dt.date(2023, 5, 22)  # last pre week ends 28 May
    assert start - pre_end == 1  # the week of 29 May is in neither period
    assert start - pre_first == zp.MAX_PRE_WEEKS


def test_a_monday_start_has_no_gap() -> None:
    pre_first, pre_end, start = zp.design_weeks(dt.date(2021, 11, 29), WEEKS)  # Portsmouth
    assert pre_end == start and start - pre_first == zp.MAX_PRE_WEEKS


def test_the_pre_period_stops_at_2016() -> None:
    pre_first, pre_end, start = zp.design_weeks(dt.date(2020, 6, 1), WEEKS)
    assert pre_first == 0 and start - pre_first < zp.MAX_PRE_WEEKS  # data begin in 2016


def test_a_pre_period_under_three_years_is_refused() -> None:
    with pytest.raises(ValueError, match="fewer than 156"):
        zp.design_weeks(dt.date(2018, 11, 21), WEEKS)  # Sheffield's decision date


def test_common_level_average_needs_every_monitor() -> None:
    weeks = pd.RangeIndex(6)
    monitors = pd.DataFrame({"high": [50.0, 52, 50, 50, np.nan, 50],
                             "low": [30.0, 30, 30, 30, 30, 30]}, index=weeks)  # fmt: skip
    avg = zp.common_level_average(monitors, slice(0, 4))
    # a plain mean would drop to 30 in week 4; a mean of what is there would mix in
    # the low monitor's smaller swings, so week 4 is missing
    assert np.isnan(avg[4])
    assert avg[[0, 1, 2, 3, 5]] == pytest.approx([40.0, 41.0, 40.0, 40.0, 40.0])


def test_covid_mask_marks_the_lockdown_weeks() -> None:
    mask = zp.covid_mask(zp.calendar())
    weeks = zp.calendar()[mask]
    assert weeks[0] == pd.Timestamp("2020-03-23") and weeks[-1] == pd.Timestamp("2021-08-02")


def seasonal_donors(n: int = 156, j: int = 6, seed: int = 0) -> pd.DataFrame:
    """Weekly series sharing a seasonal cycle and a shock, at different levels."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    common = 8 * np.cos(2 * np.pi * t / 52) + np.where((t > 60) & (t < 70), -10, 0)
    return pd.DataFrame({f"d{k}": 20 + 5 * k + common + rng.normal(0, 0.5, n)
                         for k in range(j)})  # fmt: skip


def test_gaps_are_filled_from_the_other_donors_movements() -> None:
    truth = seasonal_donors()
    gappy = truth.copy()
    gappy.loc[55:67, "d2"] = np.nan  # 13 weeks across the shock and the season's turn
    filled, n = zp.fill_from_other_donors(gappy)
    error = (filled.loc[55:67, "d2"] - truth.loc[55:67, "d2"]).abs().max()
    linear = gappy["d2"].interpolate().loc[55:67]
    assert n["d2"] == 13 and n["d0"] == 0
    assert error < 1.5  # noise is 0.5 per series
    assert (linear - truth.loc[55:67, "d2"]).abs().max() > 5  # a straight line misses the shock


def test_donors_need_90_percent_of_weeks_and_no_gap_over_13_weeks() -> None:
    controls = seasonal_donors(n=260, j=6)  # 208 weeks before, 52 after
    controls.loc[100:113, "d1"] = np.nan  # 14 weeks (93% of pre weeks remain): too long
    controls.loc[10:12, "d2"] = np.nan  # 3 weeks: filled
    controls.loc[220:235, "d3"] = np.nan  # post share 69%: excluded by the share rule
    donors, dropped, n_filled = zp.eligible_donors(
        controls, slice(0, 208), slice(208, 260), slice(0, None)
    )
    assert list(donors.columns) == ["d0", "d2", "d4", "d5"]
    assert dropped["d1"].startswith("a gap longer") and dropped["d3"].startswith("valid weeks")
    assert not donors.isna().any().any()
    assert n_filled["d2"] == 3
