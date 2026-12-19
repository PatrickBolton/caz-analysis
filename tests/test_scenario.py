"""Scenario calculations (caz.scenario)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from caz import scenario as sc


@pytest.fixture(scope="module")
def draws() -> np.ndarray:
    """A known predictive distribution: Normal(-1, 1.5)."""
    return np.random.default_rng(0).normal(-1.0, 1.5, 200_000)


def test_summary_matches_the_known_distribution(draws) -> None:
    s = sc.summarise_change(draws)
    assert s["mean"] == pytest.approx(-1.0, abs=0.02)
    assert s["lower_95"] == pytest.approx(-1.0 - 1.96 * 1.5, abs=0.03)
    assert s["p_reduction"] == pytest.approx(stats.norm.cdf(1 / 1.5), abs=0.005)


def test_probability_of_a_cut_larger_than_a_threshold(draws) -> None:
    """Simulation test: P(change < -t) against the exact Normal probability."""
    t = np.array([0.0, 1.0, 2.0])
    expected = stats.norm.cdf((-t + 1.0) / 1.5)
    assert sc.p_cut_larger_than(draws, t) == pytest.approx(expected, abs=0.005)
    assert np.all(np.diff(sc.p_cut_larger_than(draws, np.linspace(0, 5, 11))) <= 0)


def test_percent_from_log() -> None:
    assert sc.percent_from_log(np.array([0.0, np.log(0.9)])) == pytest.approx([0.0, -10.0])


def test_monitor_outlook_scales_each_monitor_by_the_same_percentage() -> None:
    levels = pd.DataFrame({"monitor": ["a", "b", "c"], "level": [50.0, 41.0, 30.0]})
    percent = np.random.default_rng(1).normal(-5.0, 2.0, 100_000)
    out = sc.monitor_outlook(levels, percent).set_index("monitor")
    assert out.loc["a", "expected"] == pytest.approx(47.5, abs=0.05)
    assert out["above_target_now"].tolist() == [True, True, False]
    # b ends below 40 if the cut exceeds 1/41 = 2.44%: P = Phi((5 - 2.44) / 2)
    assert out.loc["b", "p_below_target"] == pytest.approx(stats.norm.cdf((5 - 100 / 41) / 2),
                                                          abs=0.01)  # fmt: skip
    assert out.loc["a", "p_below_target"] < 0.01 and out.loc["c", "p_below_target"] == 1.0
    # the expected change and its interval are the level's, shifted by the current level
    assert out.loc["a", "change"] == pytest.approx(-2.5, abs=0.05)
    assert out.loc["a", "change_lower_95"] == pytest.approx(50 * (-5 - 1.96 * 2) / 100, abs=0.05)
    # a lower target: c (30) ends below 30 if there is any cut, P = Phi(5 / 2)
    low = sc.monitor_outlook(levels, percent, target=30.0).set_index("monitor")
    assert low.loc["c", "p_below_target"] == pytest.approx(stats.norm.cdf(2.5), abs=0.005)
    assert not low.loc["c", "above_target_now"]
    with pytest.raises(ValueError):
        sc.monitor_outlook(pd.DataFrame({"level": [0.0]}), percent)
    with pytest.raises(ValueError):
        sc.monitor_outlook(levels, percent, target=0.0)


def test_targets_are_the_legal_limit_and_the_who_levels() -> None:
    assert sorted(sc.TARGETS) == [10.0, 20.0, 30.0, 40.0] and sc.LEGAL_LIMIT in sc.TARGETS
