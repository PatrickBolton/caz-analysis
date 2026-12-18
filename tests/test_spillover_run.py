"""The spillover-fit versions (caz.spillover_run)."""

import pandas as pd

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
