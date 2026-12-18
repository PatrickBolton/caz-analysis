"""Estimate the simulation's noise model from the real weather-normalised control series.

Run from the project root, after scripts/deweather_sites.py:
    uv run --env-file .env python scripts/simulation_parameters.py

Writes data/reference/simulation_noise.json (committed, so the simulation tests in
CI need no database): common factors, site loadings and levels, AR(1) noise, drift,
and the control sites' gap patterns (caz.simulate.estimate_noise_model).
"""

import numpy as np

from caz.db import get_engine
from caz.simulate import NOISE_FILE, estimate_noise_model
from caz.zone_panel import control_series


def main() -> None:
    controls, _ = control_series(get_engine())
    model = estimate_noise_model(controls)
    model.to_json(NOISE_FILE)
    print(f"{controls.shape[1]} control sites; {len(model.levels)} complete enough for the fit")
    print(f"factors: {model.factors.shape[1]}, weeks: {model.factors.shape[0]}")
    print(f"levels: {model.levels.min():.1f}-{model.levels.max():.1f} ug/m3")
    rho = model.rho
    print(f"AR(1) rho: median {np.median(rho):.2f} ({rho.min():.2f}-{rho.max():.2f})")
    sd = model.sigma / np.sqrt(1 - model.rho**2)
    print(f"site noise sd: median {np.median(sd):.2f} ug/m3")
    print(f"drift beyond AR(1): {model.drift_sd:.4f} ug/m3 per week")
    print(f"written to {NOISE_FILE}")


if __name__ == "__main__":
    main()
