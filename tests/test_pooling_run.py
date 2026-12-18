"""The pooled-fit versions (caz.pooling_run)."""

import pandas as pd

from caz import pooling as pl
from caz import pooling_run as pr

INPUTS = pd.DataFrame({
    "zone_id": ["bristol", "tyneside", "glasgow", "sheffield"], "effect": [-2.0, -4.0, -1.0, 0.5],
    "s_interval": [2.0, 4.0, 1.8, 1.7], "s_sd": [1.2, 2.4, 1.1, 1.0],
    "cars": [True, False, True, False], "scottish": [False, False, True, False],
})  # fmt: skip


def test_versions_are_unique_and_main_is_first() -> None:
    names = [v.name for v in pr.VERSIONS]
    assert names[0] == "main" and len(set(names)) == len(names)
    main = pr.VERSIONS[0]
    expected = ("year1", "normal", "s_interval", 0.0)
    assert (main.window, main.likelihood, main.s_column, main.rho) == expected


def test_versions_select_their_zones() -> None:
    by_name = {v.name: v for v in pr.VERSIONS}
    assert len(pr.select(INPUTS, by_name["main"])) == 4
    assert "tyneside" not in pr.select(INPUTS, by_name["without_tyneside"])["zone_id"].tolist()
    english = pr.select(INPUTS, by_name["without_scottish"])
    assert english["zone_id"].tolist() == ["bristol", "tyneside", "sheffield"]


def test_log_priors_are_the_ug_priors_over_a_typical_level() -> None:
    log = next(v for v in pr.VERSIONS if v.name == "log").priors
    default = pl.Priors()
    assert log.mu_sd * pr.LOG_LEVEL == default.mu_sd
    assert log.sigma_tau_sd * pr.LOG_LEVEL == default.sigma_tau_sd


def test_fit_version_gives_database_rows() -> None:
    version = next(v for v in pr.VERSIONS if v.name == "student_t")
    out = pr.fit_version(INPUTS, version, pl.Sampling(draws=300, tune=300, chains=2, seed=1))
    assert out["fit"]["n_cars"] == 2 and out["fit"]["zones"] == INPUTS["zone_id"].tolist()
    assert [r["s"] for r in out["inputs"]] == INPUTS["s_sd"].tolist()  # the version's s
    quantities = {r["quantity"] for r in out["estimates"]}
    assert {"mu", "delta", "sigma_tau", "tau_new_cars", "tau[bristol]"} <= quantities
