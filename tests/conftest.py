"""Shared fixtures: a small made-up results bundle with known draws (for caz.app and caz.api)."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from caz import bundle

N_DRAWS = 100_000
# Known predictive distributions: main version in µg/m³, log version on the log scale
MAIN = {"tau_new": (-1.0, 1.5), "tau_new_cars": (-2.0, 1.0)}
LOG = {"tau_new": (np.log(0.98), 0.02), "tau_new_cars": (np.log(0.9), 0.05)}
HEAD = {"unit": "zone", "location": "inside", "specification": "main",
        "method": "augmented", "start_kind": "charging_start", "status": "done",
        "detail": None, "fragile": False, "shift_flagged": False,
        "method_disagrees": False}  # fmt: skip


def _draws(rng: np.random.Generator, version: str, spec: dict) -> pd.DataFrame:
    shape = (2, N_DRAWS // 2)
    data = {q: (("chain", "draw"), rng.normal(m, s, shape)) for q, (m, s) in spec.items()}
    for q in ("mu", "mu_cars", "delta", "sigma_tau"):
        data[q] = (("chain", "draw"), rng.normal(0.0, 1.0, shape))
    return bundle.draws_frame(xr.Dataset(data), version)


def _summaries(draws: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for version, g in draws.groupby("version"):
        for q in bundle.DRAW_QUANTITIES:
            x = g[q].to_numpy()
            lo, hi = np.quantile(x, [0.025, 0.975])
            rows.append({"version": version, "quantity": q, "label": q, "mean": x.mean(),
                         "sd": x.std(), "lower_95": lo, "upper_95": hi,
                         "p_negative": (x < 0).mean()})  # fmt: skip
    rows.append(rows[0] | {"quantity": "tau[a]", "label": "a, shrunken effect"})
    return pd.DataFrame(rows)


def _estimate(zone_id: str, window: str, effect: float, **kw) -> dict:
    return HEAD | {"zone_id": zone_id, "window_name": window, "effect": effect,
                   "lower_95": effect - 3, "upper_95": effect + 3, "p_value": 0.4,
                   "n_placebos": 20, "rmspe_pre": 0.8, "n_donors": 20,
                   "plain_effect": effect, "n_pre_weeks": 200, "n_post_weeks": 52} | kw  # fmt: skip


def make_tables() -> dict:
    square = {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]}
    zones = pd.DataFrame({
        "zone_id": ["a", "b"], "city": ["Ayton", "Beeton"], "country": "England",
        "class": ["C", "D"], "charging_start": [dt.date(2022, 1, 3), dt.date(2023, 1, 2)],
        "decision_date": [dt.date(2021, 1, 4), None], "charges_cars": [False, True],
        "lat": [52.0, 53.0], "lon": [-1.0, -2.0],
    })  # fmt: skip
    estimates = pd.DataFrame([
        _estimate("a", "all", -0.5), _estimate("a", "year1", -1.0, shift_flagged=True),
        _estimate("b", "year1", -2.0), _estimate("b", "year2", -2.5, method_disagrees=True),
        _estimate("b", "year1", -9.0, specification="plain", method="scm"),
        _estimate("b", "year1", -9.0, unit="AURN B1", location="edge"),
        _estimate("a", "year2", np.nan, status="skipped", detail="no year 2 yet"),
    ])  # fmt: skip
    weeks = pd.DataFrame({"zone_id": "a", "week_start": [dt.date(2021, 1, 4),
                          dt.date(2021, 1, 11)], "treated": [30.0, np.nan],
                          "synthetic": [29.0, 29.5], "gap": [1.0, np.nan]})  # fmt: skip
    spill = pd.DataFrame({"model": ["main", "main", "site_class"], "version": "main",
                          "quantity": ["mu_inside", "edge_minus_inside",
                                       "background_minus_roadside"],
                          "label": "x", "mean": [-0.8, 0.1, 0.5], "sd": 0.5,
                          "lower_95": [-1.8, -1.1, -0.5], "upper_95": [0.2, 1.4, 1.4],
                          "p_negative": [0.9, 0.4, 0.2],
                          "p_positive": [0.1, 0.6, 0.8]})  # fmt: skip
    cities = pd.DataFrame({"city_id": ["x", "y"], "city": ["Exton", "Wyton"],
                           "country": "England", "role": ["never_charged", "control"],
                           "lat": [51.0, 54.0], "lon": [-0.5, -1.5]})  # fmt: skip
    levels = pd.DataFrame({"city_id": "x", "monitor": ["AURN X1", "AURN X2"],
                           "site_name": ["Exton Road", "Exton Park"],
                           "site_class": ["roadside", "background"], "lat": 51.0,
                           "lon": -0.5, "valid_days": [350, 300],
                           "level": [50.0, 30.0]})  # fmt: skip
    monitors = pd.DataFrame({"area_id": ["a", "x"], "area_type": ["zone", "control"],
                             "location": ["inside", "control"],
                             "site_class": ["roadside", "roadside"], "distance_m": [0, 0],
                             "monitor": ["AURN A1", "AURN X1"], "site_name": ["A", "X"],
                             "lat": [52.0, 51.0], "lon": [-1.0, -0.5]})  # fmt: skip
    return {
        "zones": zones, "cities": cities, "monitors": monitors,
        "boundaries": pd.DataFrame({"zone_id": ["a"], "geometry": [json.dumps(square)],
                                    "source": ["council"], "licence": ["OGL"]}),
        "zone_estimates": estimates, "zone_weeks": weeks,
        "spillover_estimates": spill, "city_levels": levels,
    }  # fmt: skip


@pytest.fixture(scope="session")
def fake_bundle_dir(tmp_path_factory):
    """A made-up bundle written with caz.bundle.write (so this also tests the round trip)."""
    rng = np.random.default_rng(20261219)
    draws = pd.concat([_draws(rng, "main", MAIN), _draws(rng, "log", LOG)], ignore_index=True)
    tables = make_tables() | {"pooled_estimates": _summaries(draws)}
    bundle.check_draws(draws, tables["pooled_estimates"])
    out = tmp_path_factory.mktemp("bundle")
    bundle.write(tables, draws, out, {"git_commit": "test"})
    return out
