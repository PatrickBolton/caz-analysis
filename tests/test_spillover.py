"""The monitor-level spillover model (caz.spillover)."""

import numpy as np
import pandas as pd
import pytest

from caz import pooling as pl
from caz import spillover as sp


def test_error_correlation_links_monitors_of_one_zone_only() -> None:
    r = sp.error_correlation(np.array(["a", "a", "b"]), 0.3)
    assert np.allclose(r, [[1, 0.3, 0], [0.3, 1, 0], [0, 0, 1]])


def test_model_checks_its_inputs() -> None:
    with pytest.raises(ValueError):  # no inside monitor: no contrasts
        sp.build_model([1.0, 2.0], [1.0, 1.0], ["a", "b"], ["edge", "outside"], 0.1)
    with pytest.raises(ValueError):
        sp.build_model([1.0], [1.0], ["a"], ["inside"], 1.0)
    model = sp.build_model([1.0, 2.0], [1.0, 1.0], ["a", "a"], ["inside", "outside"], 0.1)
    assert "outside_minus_inside" in model.named_vars and "mu_edge" not in model.named_vars


def test_model_recovers_known_ring_means_and_spreads() -> None:
    """Simulation test: 80 zones with 2 monitors per ring, correlated errors."""
    rng = np.random.default_rng(0)
    truth = {"inside": -1.5, "edge": 0.5, "outside": -0.5}
    sigma_zone, sigma_monitor, rho = 1.0, 0.5, 0.1
    zones = np.repeat([f"z{k}" for k in range(80)], 6)
    rings = np.tile(["inside", "inside", "edge", "edge", "outside", "outside"], 80)
    zone_effect = dict(zip(np.unique(zones), sigma_zone * rng.normal(size=80), strict=True))
    tau = (np.array([truth[r] for r in rings]) + np.array([zone_effect[z] for z in zones])
           + sigma_monitor * rng.normal(size=len(zones)))  # fmt: skip
    s = rng.uniform(0.5, 1.5, len(zones))
    cov = np.outer(s, s) * sp.error_correlation(zones, rho)
    effect = rng.multivariate_normal(tau, cov)
    inputs = pd.DataFrame({"zone_id": zones, "monitor": [f"m{k}" for k in range(len(zones))],
                           "ring": rings, "effect": effect, "s_interval": s})  # fmt: skip
    result = sp.fit(inputs, rho, sampling=pl.Sampling(draws=1000, tune=1000, chains=4, seed=1))
    assert result.diagnostics["divergences"] == 0 and result.diagnostics["max_rhat"] < 1.02
    summary = sp.summarise(result).set_index("quantity")
    expected = {f"mu_{r}": v for r, v in truth.items()} | {
        "edge_minus_inside": 2.0,
        "outside_minus_inside": 1.0,
        "sigma_zone": sigma_zone,
    }
    for name, true in expected.items():
        assert summary.loc[name, "lower"] < true < summary.loc[name, "upper"], name
        assert abs(summary.loc[name, "mean"] - true) < 0.4, name
    assert summary.loc["edge_minus_inside", "p_positive"] > 0.99
