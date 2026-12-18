"""The pooling model (caz.pooling): inputs, recovery of known values, shrinkage."""

import numpy as np
import pandas as pd
import pytest

from caz import pooling as pl

QUICK = pl.Sampling(draws=500, tune=500, chains=2, seed=1)
# 300 precisely measured zones mix more slowly in the non-centred form, which is chosen
# for the real case (9 noisy zones); more draws keep r-hat honest rather than relaxed
LONGER = pl.Sampling(draws=1000, tune=1000, chains=4, seed=1)


def test_noise_scales_match_the_interval_and_the_placebo_sd() -> None:
    half = 2 * pl.Z95  # s = 2
    estimates = pd.DataFrame({"estimate_id": [1, 2], "effect": [-1.0, 0.5],
                              "lower_95": [-1.0 - half, -1.0], "upper_95": [-1.0 + half, 2.0],
                              "rmspe_pre": [0.5, 2.0]})  # fmt: skip
    placebos = pd.DataFrame({"estimate_id": [1, 1, 1, 2, 2],
                             "scaled": [-1.0, 0.0, 1.0, 2.0, 4.0]})  # fmt: skip
    out = pl.noise_scales(estimates, placebos)
    assert out["s_interval"].tolist() == pytest.approx([2.0, 1.5 / pl.Z95])
    assert out["s_sd"].tolist() == pytest.approx([0.5 * 1.0, 2.0 * np.sqrt(2)])


def test_model_checks_its_inputs() -> None:
    with pytest.raises(ValueError):
        pl.build_model([1.0, 2.0], [1.0, 0.0], [False, True])  # s must be positive
    with pytest.raises(ValueError):
        pl.build_model([1.0], [1.0], [False], likelihood="t", rho=0.2)
    no_cars = pl.build_model([1.0, 2.0], [1.0, 1.0], [False, False])
    assert "delta" not in no_cars.named_vars and "mu_cars" not in no_cars.named_vars
    assert {"delta", "tau_new_cars"} <= set(pl.build_model([1.0, 2.0], [1.0, 1.0],
                                                           [False, True]).named_vars)  # fmt: skip


def test_model_recovers_known_mean_contrast_and_spread() -> None:
    """Simulation test: 300 zones with known mu, delta and sigma_tau."""
    rng = np.random.default_rng(0)
    k, mu, delta, sigma_tau = 300, -2.0, -1.5, 1.0
    cars = np.arange(k) % 2 == 1
    s = rng.uniform(0.5, 1.5, k)
    tau = mu + delta * cars + sigma_tau * rng.normal(size=k)
    effect = tau + s * rng.normal(size=k)
    inputs = pd.DataFrame({"zone_id": [f"z{i}" for i in range(k)], "effect": effect,
                           "s_interval": s, "cars": cars})  # fmt: skip
    result = pl.fit(inputs, sampling=LONGER)
    assert result.diagnostics["divergences"] == 0 and result.diagnostics["max_rhat"] < 1.02
    summary = pl.summarise(result).set_index("quantity")
    for name, true in (("mu", mu), ("delta", delta), ("sigma_tau", sigma_tau),
                       ("mu_cars", mu + delta)):  # fmt: skip
        assert summary.loc[name, "lower"] < true < summary.loc[name, "upper"], name
        assert abs(summary.loc[name, "mean"] - true) < 0.4, name
    # the predictive effect for a new zone is wider than the mean by sigma_tau
    assert summary.loc["tau_new", "sd"] > summary.loc["mu", "sd"] + 0.5


def test_noisy_zones_are_pulled_further_towards_the_mean() -> None:
    effect = np.array([-1.0, -1.0, -1.0, -1.0, -6.0, -6.0])
    s = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 5.0])  # same estimate, precise against noisy
    inputs = pd.DataFrame({"zone_id": list("abcdef"), "effect": effect, "s_interval": s,
                           "cars": False})  # fmt: skip
    summary = pl.summarise(pl.fit(inputs, sampling=QUICK)).set_index("quantity")
    precise, noisy = summary.loc["tau[e]", "mean"], summary.loc["tau[f]", "mean"]
    assert -6.0 < precise < noisy < summary.loc["mu", "mean"] + 0.5


def test_t_and_correlated_versions_run() -> None:
    inputs = pd.DataFrame({"zone_id": list("abcd"), "effect": [-2.0, -1.0, 0.5, -3.0],
                           "s_interval": [1.0, 2.0, 1.5, 1.0],
                           "cars": [False, True, False, True]})  # fmt: skip
    for kwargs in ({"likelihood": "t"}, {"rho": pl.RHO_SENSITIVITY}):
        result = pl.fit(inputs, sampling=QUICK, **kwargs)
        summary = pl.summarise(result)
        assert np.isfinite(summary["mean"]).all() and len(summary) == 6 + 4
