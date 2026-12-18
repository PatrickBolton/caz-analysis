"""The project's design: de-meaned synthetic control, placebos and donor dependence.

Small known-answer checks. The harder simulation (realistic noise, coverage) is
separate (step B in docs/PLAN.md).
"""

import numpy as np
import pytest

from caz import inference as inf
from caz.synth import demean, fit_demeaned

T, T0, J = 260, 156, 12  # five years of weeks, three before the start


def panel(effect: float = 0.0, level: float = 25.0, seed: int = 0, noise: float = 0.3):
    """Donors on two shared factors; the treated unit is an exact mix of donors' changes
    plus a level far above every donor (outside their range: only de-meaning copes)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    factors = np.vstack([np.cos(2 * np.pi * t / 52), t / T])
    loadings = rng.uniform(0.5, 1.5, (J, 2))
    y0 = 20 + loadings @ factors * 5 + rng.normal(0, noise, (J, T))
    w = np.zeros(J)
    w[:3] = [0.5, 0.3, 0.2]
    y1 = level + w @ (y0 - y0[:, :T0].mean(axis=1, keepdims=True)) + 20
    y1 = y1 + rng.normal(0, noise / 3, T)
    y1[T0:] += effect
    return y1, y0, w


POST = np.arange(T) >= T0


def test_demean_removes_each_series_pre_period_mean() -> None:
    y = np.array([[1.0, 3.0, 10.0], [np.nan, 4.0, 0.0]])
    expected = np.array([[-1.0, 1.0, 8.0], [np.nan, 0.0, -4.0]])
    np.testing.assert_allclose(demean(y, 2), expected)


def test_demeaned_scm_recovers_the_effect_despite_a_level_outside_the_donors() -> None:
    y1, y0, w = panel(effect=-3.0, level=60.0)  # treated far above every donor
    fit = fit_demeaned(y1, y0, T0)
    assert fit.weights.min() >= 0 and fit.weights.sum() == pytest.approx(1)
    assert fit.weights[:3] == pytest.approx(w[:3], abs=0.1)
    assert fit.effect(POST) == pytest.approx(-3.0, abs=0.2)
    assert fit.rmspe_pre < 0.3


def test_did_uses_equal_weights_and_augmented_chooses_a_penalty() -> None:
    y1, y0, _ = panel(effect=-3.0)
    did = fit_demeaned(y1, y0, T0, "did")
    assert did.weights == pytest.approx(np.full(J, 1 / J))
    aug = fit_demeaned(y1, y0, T0, "augmented", n_cv=10)
    assert aug.lam is not None and aug.lam > 0
    assert aug.effect(POST) == pytest.approx(-3.0, abs=0.3)


def test_missing_treated_weeks_are_left_out_and_donor_gaps_refused() -> None:
    y1, y0, _ = panel(effect=-3.0)
    y1[[10, 50, 200]] = np.nan
    fit = fit_demeaned(y1, y0, T0)
    assert np.isnan(fit.gap[[10, 50, 200]]).all()
    assert fit.effect(POST) == pytest.approx(-3.0, abs=0.2)
    y0[2, 5] = np.nan
    with pytest.raises(ValueError, match="donor"):
        fit_demeaned(y1, y0, T0)


def test_p_value_and_interval_from_the_scaled_placebo_effects() -> None:
    sizes = np.arange(1, 40) / 10  # 39 placebos, |s| = 0.1 .. 3.9
    placebos = [inf.Placebo("space", str(k), effect=(-1) ** k * v, rmspe_pre=1.0)
                for k, v in enumerate(sizes)]  # fmt: skip
    out = inf.placebo_inference(effect=3.0, rmspe_pre=2.0, placebos=placebos)
    assert out.p == pytest.approx((1 + 25) / 40)  # |s| = 1.5: 25 placebos (1.5-3.9) as large
    # k = ceil(40 * 0.95) = 38: the 38th smallest |s| is 3.8, times RMSPE 2
    assert (out.lower, out.upper) == pytest.approx((3 - 7.6, 3 + 7.6))
    assert out.n_placebos == 39


def test_a_poorly_fitting_placebo_counts_by_its_scaled_effect() -> None:
    placebos = [inf.Placebo("space", str(k), effect=k / 10, rmspe_pre=1.0) for k in range(39)]
    base = inf.placebo_inference(5.0, 1.0, placebos)
    noisy = [*placebos[:-1], inf.Placebo("space", "noisy", effect=40.0, rmspe_pre=20.0)]
    assert inf.placebo_inference(5.0, 1.0, noisy).p == base.p == pytest.approx(1 / 40)


def test_too_few_placebos_give_an_infinite_interval() -> None:
    placebos = [inf.Placebo("space", str(k), effect=k, rmspe_pre=1.0) for k in range(5)]
    out = inf.placebo_inference(3.0, 1.0, placebos)
    assert np.isinf(out.lower) and np.isinf(out.upper)


def test_placebos_in_space_use_every_donor_once() -> None:
    _, y0, _ = panel()
    labels = [f"d{j}" for j in range(J)]
    out = inf.placebos_in_space(y0, T0, POST, labels)
    assert [p.label for p in out] == labels and all(p.kind == "space" for p in out)
    assert np.mean([abs(p.scaled) for p in out]) < 3  # no effect anywhere: modest values


def test_placebos_in_time_end_before_the_real_start() -> None:
    y1, y0, _ = panel(effect=-3.0)
    out = inf.placebos_in_time(y1, y0, start=T0, window=(0, 25), min_pre=52, max_pre=104)
    starts = [int(p.label) for p in out]
    assert starts[0] == T0 - 26 and all(s >= 52 for s in starts)
    assert all(a - b == inf.TIME_PLACEBO_STEP for a, b in zip(starts[:-1], starts[1:], strict=True))
    assert max(abs(p.effect) for p in out) < 1  # the real effect never leaks in


def test_one_dominant_donor_is_flagged_fragile() -> None:
    y1, y0, _ = panel(effect=-3.0)
    y1 = y0[0] - y0[0, :T0].mean() + 50  # copies donor 0 only
    y1[T0:] -= 3.0
    labels = [f"d{j}" for j in range(J)]
    cities = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"]
    dep = inf.donor_dependence(y1, y0, T0, POST, labels, cities, interval_width=1.0)
    assert dep.max_weight_donor == "d0" and dep.max_weight > 0.9
    assert dep.j_eff < 1.5 and dep.fragile
    assert set(dep.loo_city) == {"a", "b", "c", "d", "e", "f"}


def test_equal_weights_are_not_fragile() -> None:
    y1, y0, _ = panel(effect=-3.0)
    labels = [f"d{j}" for j in range(J)]
    cities = [f"c{j}" for j in range(J)]
    dep = inf.donor_dependence(y1, y0, T0, POST, labels, cities, 5.0, method="did")
    assert dep.j_eff == pytest.approx(J) and len(dep.loo_site) == J and not dep.fragile


def test_pre_gap_shift_finds_a_lasting_step() -> None:
    rng = np.random.default_rng(0)
    gap = rng.normal(0, 0.3, 300)
    gap[120:260] -= 4.0  # a lasting step in the pre-period (t0 = 260)
    gap[260:] += 9.0  # post-period values are ignored
    size, at = inf.pre_gap_shift(gap, 260)
    assert size == pytest.approx(-4.0, abs=0.2)
    assert at == 120


def test_pre_gap_shift_skips_gaps_and_needs_a_long_pre_period() -> None:
    gap = np.r_[np.zeros(100), np.full(100, 2.0)]
    gap[10:40] = np.nan
    assert inf.pre_gap_shift(gap, 200)[0] == pytest.approx(2.0)
    assert inf.pre_gap_shift(gap, 90) == (0.0, 0)  # under 2 x 52 periods


def test_level_shift_is_flagged_against_the_space_placebos() -> None:
    gap = np.r_[np.zeros(100), np.full(100, -3.0)]
    sizes = np.linspace(-1, 1, 20)
    placebos = [inf.Placebo("space", str(k), 0.0, 1.0, s) for k, s in enumerate(sizes)]
    placebos.append(inf.Placebo("time", "5", 0.0, 1.0))  # time placebos have no shift
    shift = inf.level_shift(gap, 200, placebos)
    assert shift.flagged and shift.n_placebos == 20
    assert shift.threshold == pytest.approx(np.quantile(np.abs(sizes), 0.95))
    assert not inf.level_shift(np.zeros(200), 200, placebos).flagged


def test_time_placebos_overlapping_excluded_periods_are_left_out() -> None:
    y1, y0, _ = panel(effect=-3.0)
    exclude = np.zeros(y1.shape[0], dtype=bool)
    exclude[T0 - 40 : T0 - 35] = True
    out = inf.placebos_in_time(y1, y0, start=T0, window=(0, 25), min_pre=52, max_pre=104,
                               exclude=exclude)  # fmt: skip
    every = inf.placebos_in_time(y1, y0, start=T0, window=(0, 25), min_pre=52, max_pre=104)
    starts = {int(p.label) for p in out}
    assert len(out) < len(every)
    assert all(not exclude[s : s + 26].any() for s in starts)


def test_augmented_fragility_ignores_negative_weight_concentration() -> None:
    y1, y0, _ = panel(effect=-3.0)
    window = np.zeros(y1.shape[0], dtype=bool)
    window[T0:] = True
    labels = [f"d{j}" for j in range(len(y0))]
    cities = [f"c{j % 4}" for j in range(len(y0))]
    aug = inf.donor_dependence(y1, y0, T0, window, labels, cities, 1e9, "augmented")
    scm = inf.donor_dependence(y1, y0, T0, window, labels, cities, 1e9, "scm")
    assert aug.j_eff == pytest.approx(scm.j_eff)  # from the plain SCM weights
    assert not aug.fragile  # a huge interval: no leave-one-out shift counts
    assert scm.fragile == (scm.j_eff < inf.FRAGILE_J_EFF)
