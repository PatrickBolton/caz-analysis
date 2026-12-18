"""The all-zone run (caz.zone_run), on simulated data."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from caz import simulate as sim
from caz import zone_panel as zp
from caz import zone_run as zr

START = 400  # week index of the simulated charging start


@pytest.fixture(scope="module")
def data():
    model = sim.NoiseModel.from_json()
    rng = np.random.default_rng(5)
    monitors, controls, cities = sim.simulate_series(model, rng, -2.0, START, n_inside=2)
    weeks = zp.calendar()
    zone = zr.ZoneInput("edinburgh", weeks[START].date(), dt.date(2018, 6, 1), monitors)
    return zone, controls, cities


def test_jobs_cover_specifications_and_monitors(data) -> None:
    zone, _, _ = data
    other = zr.ZoneInput("tyneside", zone.charging_start, zone.decision_date, zone.monitors)
    names = [(j.zone.zone_id, j.spec.name, j.unit) for j in zr.jobs([zone, other])]
    assert ("edinburgh", "main", "m0") in names and ("edinburgh", "main", "m1") in names
    assert ("edinburgh", "plain", "m0") not in names  # per monitor: main only
    assert ("edinburgh", "without_EDNS", "zone") in names
    assert ("tyneside", "without_EDNS", "zone") not in names
    assert len(names) == 2 * (len(zr.SPECIFICATIONS) - 1 + 2) + 1


def test_main_fit_gives_complete_tables(data) -> None:
    zone, controls, cities = data
    thresholds = {"year1": 0.0, "year2": 1e9}  # no threshold for "all"
    result = zr.fit_job(zr.Job(zone, zr.SPECIFICATIONS[0], "zone"), controls, cities,
                        thresholds)  # fmt: skip
    zr.validate(result)
    fit = result.fit
    assert fit["status"] == "done" and fit["method"] == "augmented"
    assert fit["n_pre_weeks"] == zp.MAX_PRE_WEEKS and fit["n_donors"] == len(result.weights)
    assert result.weights["weight"].sum() == pytest.approx(1)
    assert len(result.weeks) == fit["n_pre_weeks"] + fit["n_post_weeks"]  # a Monday start
    gap = result.weeks["treated"] - result.weeks["synthetic"]
    assert np.allclose(gap.dropna(), result.weeks["gap"].dropna())
    assert [e["window_name"] for e in result.estimates] == ["year1", "year2", "all"]
    assert all(
        len(p) == e["n_placebos"] for p, e in zip(result.placebos, result.estimates, strict=True)
    )
    year1, year2, all_weeks = result.estimates
    assert year1["lower_95"] <= year1["effect"] <= year1["upper_95"]
    # method disagreement: augmented against plain SCM on the same panel
    assert year1["method_gap"] == pytest.approx(year1["effect"] - year1["plain_effect"])
    assert year1["method_disagrees"] is True and year2["method_disagrees"] is False
    assert all_weeks["method_disagrees"] is None and all_weeks["plain_effect"] is not None


def test_plain_and_log_fits_have_no_method_comparison(data) -> None:
    zone, controls, cities = data
    for name in ("plain", "log"):
        spec = next(s for s in zr.SPECIFICATIONS if s.name == name)
        assert not (spec.method == "augmented" and not spec.log)
    # fit_job compares only augmented fits in ug/m3; checked on the cheap plain fit
    result = zr.fit_job(zr.Job(zone, zr.SPECIFICATIONS[1], "zone"), controls, cities,
                        {"year1": 0.0})  # fmt: skip
    assert all("method_disagrees" not in e for e in result.estimates)


def test_a_too_early_decision_date_is_recorded_as_skipped(data) -> None:
    zone, controls, cities = data
    spec = next(s for s in zr.SPECIFICATIONS if s.name == "anticipation")
    result = zr.fit_job(zr.Job(zone, spec, "zone"), controls, cities)
    zr.validate(result)
    assert result.fit["status"] == "skipped" and "fewer than 156" in result.fit["detail"]
    assert result.estimates == []


def test_inputs_drop_covid_weeks_take_logs_and_drop_monitors(data) -> None:
    zone, controls, _ = data
    spec = zr.Specification("x", log=True, drop_covid=True, drop_monitors=("m1",))
    weeks, monitors, ctrl = zr._inputs(zr.Job(zone, spec, "zone"), controls)
    assert not ((weeks >= pd.Timestamp("2020-03-23")) & (weeks <= pd.Timestamp("2021-08-08"))).any()
    assert list(monitors.columns) == ["m0"]
    assert np.allclose(np.exp(ctrl.loc[weeks[0]]), controls.loc[weeks[0]], equal_nan=True)


def test_validation_refuses_an_effect_outside_its_interval(data) -> None:
    zone, controls, cities = data
    result = zr.fit_job(zr.Job(zone, zr.SPECIFICATIONS[1], "zone"), controls, cities)
    result.estimates[0]["effect"] = result.estimates[0]["upper_95"] + 1
    with pytest.raises(Exception, match="outside its interval"):
        zr.validate(result)


def test_ring_monitors_are_main_jobs_with_their_location(data) -> None:
    zone, _, _ = data
    ringed = zr.ZoneInput("glasgow", zone.charging_start, zone.decision_date, zone.monitors,
                          {"edge": zone.monitors[["m0"]], "outside": zone.monitors})  # fmt: skip
    rings = [(j.spec.name, j.unit, j.location) for j in zr.jobs([ringed])
             if j.location != "inside"]  # fmt: skip
    assert rings == [("main", "m0", "edge"), ("main", "m0", "outside"), ("main", "m1", "outside")]


def test_a_ring_monitor_is_fitted_or_skipped_by_its_pre_period_data(data) -> None:
    zone, controls, cities = data
    gappy = zone.monitors[["m1"]].copy()
    start = zone.monitors.index.get_loc(pd.Timestamp(zone.charging_start))
    gappy.iloc[start - 150 : start - 50] = np.nan  # 100 of 260 pre weeks missing
    ringed = zr.ZoneInput("glasgow", zone.charging_start, zone.decision_date, zone.monitors,
                          {"edge": zone.monitors[["m0"]], "outside": gappy})  # fmt: skip
    main = zr.SPECIFICATIONS[0]
    done = zr.fit_job(zr.Job(ringed, main, "m0", "edge"), controls, cities)
    skipped = zr.fit_job(zr.Job(ringed, main, "m1", "outside"), controls, cities)
    assert done.fit["status"] == "done" and done.fit["location"] == "edge"
    assert done.fit["n_monitors"] == 1 and len(done.estimates) == 3
    assert skipped.fit["status"] == "skipped" and "fewer than 75%" in skipped.fit["detail"]
