"""The results bundle (caz.bundle), without a database."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from caz import bundle


def posterior(rng: np.random.Generator) -> xr.Dataset:
    shape = (2, 500)
    return xr.Dataset({
        "mu": (("chain", "draw"), rng.normal(-0.3, 1.0, shape)),
        "tau_new": (("chain", "draw"), rng.normal(-0.3, 1.5, shape)),
        "z": (("chain", "draw"), rng.normal(size=shape)),  # not exported
    })  # fmt: skip


def test_draws_frame_stacks_chains_and_keeps_known_quantities() -> None:
    frame = bundle.draws_frame(posterior(np.random.default_rng(0)), "main")
    assert list(frame.columns) == ["version", "draw", "mu", "tau_new"]
    assert len(frame) == 1000 and frame["draw"].is_unique


def test_check_draws_accepts_matching_and_rejects_drifting_summaries() -> None:
    frame = bundle.draws_frame(posterior(np.random.default_rng(1)), "main")
    stored = pd.DataFrame({"version": "main", "quantity": ["mu", "tau_new"],
                           "mean": [frame["mu"].mean(), frame["tau_new"].mean()],
                           "sd": [1.0, 1.5]})  # fmt: skip
    assert bundle.check_draws(frame, stored)["diff_in_sd"].abs().max() < 1e-12
    with pytest.raises(ValueError):
        bundle.check_draws(frame, stored.assign(mean=stored["mean"] + 0.5))
    with pytest.raises(ValueError):  # a quantity without a stored summary
        bundle.check_draws(frame, stored.iloc[:1])


def test_write_creates_every_file_and_a_manifest(tmp_path) -> None:
    square = {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]}
    tables = {
        "zones": pd.DataFrame({"zone_id": ["a"], "charges_cars": [True]}),
        "boundaries": pd.DataFrame({"zone_id": ["a"], "geometry": [json.dumps(square)],
                                    "source": ["council"], "licence": ["OGL"]}),
        "city_levels": pd.DataFrame({"city_id": ["x"], "level": [35.0]}),
    }  # fmt: skip
    draws = bundle.draws_frame(posterior(np.random.default_rng(2)), "main")
    manifest = bundle.write(tables, draws, tmp_path, {"git_commit": "abc"})
    assert manifest["rows"] == {"zones": 1, "city_levels": 1, "pooled_draws": 1000,
                                "boundaries": 1}  # fmt: skip
    assert pd.read_parquet(tmp_path / "zones.parquet")["charges_cars"].tolist() == [True]
    geo = json.loads((tmp_path / "boundaries.geojson").read_text())
    assert geo["features"][0]["properties"]["zone_id"] == "a"
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["git_commit"] == "abc" and saved["level_year"] == bundle.LEVEL_YEAR
