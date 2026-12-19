"""The bundle reader (caz.app), on a made-up bundle with known draws (conftest.py)."""

import numpy as np
import pandas as pd
import pytest
from conftest import LOG, MAIN
from scipy import stats

from caz import app as ca


@pytest.fixture(scope="module")
def b(fake_bundle_dir) -> ca.Bundle:
    return ca.Bundle(fake_bundle_dir)


def test_headline_keeps_only_main_estimates_in_window_order_with_flags(b) -> None:
    h = b.headline()
    assert h["zone_id"].tolist() == ["a", "a", "b", "b"]
    assert h["window_name"].tolist() == ["year1", "all", "year1", "year2"]
    assert h["effect"].tolist() == [-1.0, -0.5, -2.0, -2.5]  # not the plain or monitor rows
    assert h["flags"].tolist() == [["S"], [], [], ["M"]]
    assert (h["lower_95"] < h["effect"]).all() and (h["upper_95"] > h["effect"]).all()


def test_zone_lookups_and_unknown_ids(b) -> None:
    assert len(b.zone_estimates("b")) == 4  # every stored row, other specs included
    assert b.zone_weeks("a")["treated"].isna().sum() == 1
    assert b.zone("b")["charges_cars"]
    for call in (b.headline, b.zone_weeks, b.zone_estimates):
        with pytest.raises(KeyError):
            call("nowhere")
    with pytest.raises(KeyError):
        b.pooled("nope")
    with pytest.raises(KeyError):
        b.spillover("main", "nope")


def test_class_question_reads_the_six_stored_quantities(b) -> None:
    q = b.class_question()
    assert q["quantity"].tolist() == list(ca.CLASS_QUANTITIES)
    assert {"mean", "lower_95", "upper_95", "p_reduction"} <= set(q.columns)
    assert b.pooled_versions() == ["log", "main"]


def test_change_by_class_recovers_the_known_predictive_distributions(b) -> None:
    """Simulation test: summaries and P(cut > t) against the exact Normal values."""
    c = b.change_by_class(np.array([0.0, 1.0, 2.0])).set_index("zone_class")
    for cls, quantity in [("commercial", "tau_new"), ("cars", "tau_new_cars")]:
        m, s = MAIN[quantity]
        assert c.loc[cls, "mean"] == pytest.approx(m, abs=0.03)
        assert c.loc[cls, "lower_95"] == pytest.approx(m - 1.96 * s, abs=0.05)
        got = [p["p_cut_larger"] for p in c.loc[cls, "curve"]]
        assert got == pytest.approx(stats.norm.cdf((-np.array([0, 1, 2]) - m) / s), abs=0.006)


def test_city_outlook_applies_the_percentage_change_to_each_monitor(b) -> None:
    """Simulation test. Cars zone: log change ~ N(log 0.9, 0.05), a lognormal factor with
    mean 0.9 exp(0.05^2 / 2); a 50 µg/m³ monitor ends below 40 with
    P = Phi((log 0.8 - log 0.9) / 0.05)."""
    out = b.city_outlook("x", "cars", 40.0)
    m = out["monitors"].set_index("monitor")
    m_log, s_log = LOG["tau_new_cars"]
    factor = np.exp(m_log + s_log**2 / 2)
    assert out["percent_change"]["mean"] == pytest.approx(100 * (factor - 1), abs=0.03)
    assert m.loc["AURN X1", "expected"] == pytest.approx(50 * factor, abs=0.02)
    assert m.loc["AURN X1", "upper_95"] == pytest.approx(
        50 * np.exp(m_log + 1.96 * s_log), abs=0.03)  # fmt: skip
    p = stats.norm.cdf((np.log(0.8) - m_log) / s_log)
    assert m.loc["AURN X1", "p_below_target"] == pytest.approx(p, abs=0.005)
    assert m.loc["AURN X2", "p_below_target"] == 1.0
    assert out["target_name"].startswith("UK legal limit") and out["level_year"] == 2025
    low = b.city_outlook("x", "commercial", 30.0)["monitors"].set_index("monitor")
    assert low.loc["AURN X2", "p_below_target"] == pytest.approx(
        stats.norm.cdf(-LOG["tau_new"][0] / LOG["tau_new"][1]), abs=0.005)  # fmt: skip


def test_city_without_monitors_and_unknown_inputs(b) -> None:
    assert b.city_outlook("y")["monitors"].empty
    assert b.cities().set_index("city_id")["n_monitors"].to_dict() == {"x": 2, "y": 0}
    with pytest.raises(KeyError):
        b.city_outlook("nowhere")
    with pytest.raises(KeyError):
        b.city_outlook("x", "lorries")


def test_records_turn_nan_into_none() -> None:
    rows = ca.records(pd.DataFrame({"a": [1.0, np.nan]}))
    assert rows == [{"a": 1.0}, {"a": None}]


def test_missing_bundle_file_says_how_to_make_it(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="export_bundle"):
        ca.Bundle(tmp_path).zones()


@pytest.mark.skipif(not (ca.BUNDLE_DIR / "manifest.json").exists(), reason="no bundle")
def test_committed_bundle_draws_match_its_stored_summaries() -> None:
    """The committed bundle is self-consistent: draws reproduce the pooled summaries."""
    real = ca.Bundle()
    q = real.class_question().set_index("quantity")
    for quantity in ("tau_new", "tau_new_cars"):
        draws = real.draws("main", quantity)
        assert draws.mean() == pytest.approx(q.loc[quantity, "mean"], abs=0.1 * draws.std())
    assert len(real.zones()) == len(real.headline()["zone_id"].unique())
