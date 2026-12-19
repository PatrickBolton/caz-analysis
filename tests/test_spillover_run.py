"""The spillover-fit versions (caz.spillover_run)."""

import pandas as pd
import pytest

from caz import pooling as pl
from caz import spillover as sp
from caz import spillover_run as sr

INPUTS = pd.DataFrame({
    "zone_id": ["a", "a", "a", "b", "b"], "monitor": ["m1", "m2", "m3", "m4", "m5"],
    "ring": pd.Categorical(["inside", "edge", "outside", "inside", "outside"], sp.RINGS),
    "effect": [-1.0, -0.5, 0.2, -2.0, -0.3], "s_interval": [1.0, 1.2, 0.9, 2.0, 1.1],
    "s_sd": [0.6, 0.7, 0.5, 1.2, 0.6], "site_class": ["roadside"] * 4 + [None],
    "distance_m": [0, 300, 2500, 0, None], "method_disagrees": [False, True, None, False, False],
    "shift_flagged": False,
})  # fmt: skip


def test_versions_and_their_correlations() -> None:
    by_name = {v.name: v for v in sr.VERSIONS}
    assert list(by_name)[0] == "main" and by_name["main"].rho_city == 0.1
    assert (by_name["all_weeks"].window, by_name["all_weeks"].rho_city) == ("all", 0.15)
    assert by_name["rho_high"].rho_city == 0.3


def test_without_flagged_drops_only_flagged_monitors() -> None:
    version = next(v for v in sr.VERSIONS if v.name == "without_flagged")
    assert sr.select(INPUTS, version)["monitor"].tolist() == ["m1", "m3", "m4", "m5"]
    assert len(sr.select(INPUTS, sr.VERSIONS[0])) == 5


def test_fit_version_gives_database_rows() -> None:
    out = sr.fit_version(INPUTS, sr.VERSIONS[0], pl.Sampling(draws=300, tune=300, chains=2))
    assert out["fit"]["n_monitors"] == 5 and out["fit"]["n_zones"] == 2
    assert out["inputs"][4]["site_class"] is None and out["inputs"][4]["distance_m"] is None
    quantities = {r["quantity"] for r in out["estimates"]}
    assert {"mu_edge", "edge_minus_inside", "outside_minus_inside", "tau[m5]"} <= quantities


def test_site_class_versions_and_their_selection() -> None:
    by_name = {v.name: v for v in sr.SITE_VERSIONS}
    assert all(v.site_term for v in sr.SITE_VERSIONS) and list(by_name)[0] == "main"
    assert sr.MODELS["rings"] is sr.VERSIONS
    inputs = INPUTS.assign(site_class=["roadside", "background", "industrial", "roadside",
                                       "background"])  # fmt: skip
    assert sr.select(inputs, by_name["without_industrial"])["monitor"].tolist() == [
        "m1", "m2", "m4", "m5"]  # fmt: skip
    percent = by_name["percent"].priors
    assert percent.mu_sd == pytest.approx(5 * 100 / 29)
    assert by_name["main"].priors == sp.Priors()


def test_to_percent_scales_effect_and_noise() -> None:
    out = sr.to_percent(INPUTS, pd.Series([20.0, 25.0, 40.0, 50.0, 10.0]))
    assert out["effect"].tolist() == pytest.approx([-5.0, -2.0, 0.5, -4.0, -3.0])
    assert out["s_interval"].iloc[0] == pytest.approx(5.0)
    assert out["pre_level"].iloc[4] == 10.0


def test_fit_version_with_the_site_term() -> None:
    inputs = INPUTS.assign(site_class=["roadside", "background", "roadside", "roadside",
                                       "background"])  # fmt: skip
    out = sr.fit_version(inputs, sr.SITE_VERSIONS[0], pl.Sampling(draws=300, tune=300, chains=2))
    assert "background_minus_roadside" in {r["quantity"] for r in out["estimates"]}
