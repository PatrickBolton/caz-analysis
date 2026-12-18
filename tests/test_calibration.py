"""Real-data calibration helpers (caz.calibration), tested on simulated controls."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from caz import calibration as cal
from caz import simulate as sim
from caz import zone_panel as zp

START = dt.date(2022, 11, 28)


@pytest.fixture(scope="module")
def data():
    model = sim.NoiseModel.from_json()
    _, controls, cities = sim.simulate_series(model, np.random.default_rng(3), 0.0, 400)
    return controls, cities, zp.calendar()


def test_a_fake_zone_takes_no_donor_from_its_own_city(data) -> None:
    controls, cities, weeks = data
    site = controls.columns[0]
    panel = cal.fake_zone_panel(site, START, controls, cities, weeks)
    assert cities[site] not in panel.donor_cities
    assert site not in panel.donors.columns
    assert np.allclose(panel.treated[panel.span], controls[site].iloc[panel.span], equal_nan=True)


def test_fake_zones_need_enough_pre_period_data(data) -> None:
    controls, _, weeks = data
    gappy = controls.copy()
    pre_first, pre_end, _ = zp.design_weeks(START, weeks)
    gappy.iloc[pre_first : pre_first + 100, 0] = np.nan  # 100 of 260 pre weeks missing
    pairs = cal.fake_zones(gappy, [START], weeks)
    assert (controls.columns[0], START) not in pairs
    assert len(pairs) >= 20


def test_calibrating_one_fake_zone_gives_every_window(data) -> None:
    controls, cities, weeks = data
    site = next(s for s, _ in cal.fake_zones(controls, [START], weeks))
    rows = cal.calibrate_one(site, START, controls, cities, weeks)
    assert [r["window"] for r in rows] == ["year1", "year2", "all"]
    for r in rows:
        assert r["estimated"] and r["lower"] <= r["effect"] <= r["upper"]
        assert 0 < r["p"] <= 1


def test_summary_counts_coverage_of_zero_and_p_values() -> None:
    results = pd.DataFrame({
        "site": ["a", "a", "b", "c"], "method": "scm", "window": "year1", "estimated": True,
        "effect": [0.5, 1.0, -3.0, 0.0], "lower": [-1.0, -0.5, -4.0, -1.0],
        "upper": [2.0, 2.5, -2.0, 1.0], "p": [0.5, 0.4, 0.02, 0.9],
    })  # fmt: skip
    row = cal.summarise(results).iloc[0]
    assert row["coverage"] == 0.75 and row["p_below_0.05"] == 0.25
    assert row["sites"] == 3 and row["fake_zones"] == 4
    assert row["coverage_low"] <= 0.75 <= row["coverage_high"]
    assert row["p_deciles"].split()[0] == "0.25"


def test_augmentation_rule_needs_more_than_a_third() -> None:
    three_of_nine = pd.DataFrame({"poor_fit": [True] * 3 + [False] * 6})
    four_of_nine = pd.DataFrame({"poor_fit": [True] * 4 + [False] * 5})
    assert not cal.augmentation_needed(three_of_nine)
    assert cal.augmentation_needed(four_of_nine)


def test_pre_fit_check_flags_a_badly_fitting_unit(data) -> None:
    controls, cities, weeks = data
    site = cal.fake_zones(controls, [START], weeks)[1][0]
    panel = cal.fake_zone_panel(site, START, controls, cities, weeks)
    good = cal.pre_fit_check(panel)
    rng = np.random.default_rng(0)
    panel.treated = panel.treated + rng.normal(0, 5, len(panel.treated))  # much noisier
    bad = cal.pre_fit_check(panel)
    assert bad["poor_fit"] and bad["percentile"] == 1.0 > good["percentile"]
    assert "effect" not in bad


def test_method_gap_thresholds_use_paired_fake_zones() -> None:
    gaps = np.arange(1, 21) / 10  # |augmented - scm| = 0.1 ... 2.0 at 20 fake zones
    rows = []
    for k, gap in enumerate(gaps):
        rows += [{"site": f"s{k}", "start_date": "2023-01-30", "window": "year1",
                  "method": "scm", "estimated": True, "effect": 1.0},
                 {"site": f"s{k}", "start_date": "2023-01-30", "window": "year1",
                  "method": "augmented", "estimated": True, "effect": 1.0 - gap}]  # fmt: skip
    lone = {"site": "lone", "start_date": "2023-01-30", "window": "year1", "method": "scm",
            "estimated": True, "effect": 50.0}  # fmt: skip
    rows.append(lone)  # no augmented partner: ignored
    thresholds = cal.method_gap_thresholds(pd.DataFrame(rows))
    assert thresholds == {"year1": pytest.approx(np.quantile(gaps, 0.95))}
