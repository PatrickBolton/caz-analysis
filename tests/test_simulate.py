"""The validation simulation (caz.simulate): its noise model and a small run in CI.

The full run (1,000 per case) is scripts/simulate_validation.py; results in
docs/METHODS.md "Validation".
"""

import numpy as np
import pandas as pd
import pytest

from caz import simulate as sim
from caz import zone_panel as zp


def test_noise_model_recovers_a_known_factor_and_persistence() -> None:
    rng = np.random.default_rng(1)
    weeks = zp.calendar()
    t = len(weeks)
    factor = 6 * np.cos(2 * np.pi * np.arange(t) / 52) + np.linspace(0, -8, t)
    loadings = rng.uniform(0.6, 1.4, 25)
    noise = sim.ar1(np.full(25, 0.9), np.full(25, 0.3), t, rng)
    y = 30 + loadings[:, None] * factor + noise
    controls = pd.DataFrame(y.T, index=weeks)
    model = sim.estimate_noise_model(controls, k=1)
    fitted = model.factors[:, 0] * model.loadings[:, 0].mean()
    assert abs(np.corrcoef(fitted, factor)[0, 1]) > 0.99
    assert np.median(model.rho) == pytest.approx(0.9, abs=0.05)
    sd = model.sigma / np.sqrt(1 - model.rho**2)
    assert np.median(sd) == pytest.approx(0.3 / np.sqrt(1 - 0.81), rel=0.15)
    # no drift was put in; from 9 yearly blocks the estimate is noisy, so only check it
    # stays well below the stress scenario's drift
    assert model.drift_sd < sim.STRESS_DRIFT_SD / 2


def test_the_committed_noise_model_matches_the_calendar(tmp_path) -> None:
    model = sim.NoiseModel.from_json()
    assert model.factors.shape == (len(zp.calendar()), sim.K_FACTORS)
    assert model.missing.shape[1] == len(zp.calendar())
    model.to_json(tmp_path / "noise.json")
    again = sim.NoiseModel.from_json(tmp_path / "noise.json")
    assert np.allclose(again.factors, model.factors) and (again.missing == model.missing).all()


def test_a_small_simulation_recovers_the_effect_with_honest_intervals() -> None:
    """40 runs: a loose check that the pipeline works end to end (the full run is
    the evidence)."""
    model = sim.NoiseModel.from_json()
    runs = pd.DataFrame([sim.run_once(model, "realistic", -2.0, seed) for seed in range(40)])
    summary = sim.summarise(runs).iloc[0]
    assert abs(summary["bias"]) < 0.5
    assert summary["coverage"] >= 0.85
    assert summary["donors"] >= 15 and summary["placebos"] >= 25
