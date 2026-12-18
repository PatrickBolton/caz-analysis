"""The real pooled fit: the main version and its sensitivities, stored in the database.

Versions (DECISIONS.md 2026-12-18; all agreed before any pooled result was seen):
- main: year 1, main specification (augmented SCM), s_k = 95% half-width / 1.96,
  Normal likelihood, independent errors, priors mu, delta ~ N(0, 5^2), sigma_tau ~
  HalfNormal(3);
- all_weeks: all post weeks instead of year 1 (does the effect persist?);
- student_t: the placebo sd as s_k with a Student-t likelihood (heavy tails);
- correlated: a common error correlation of 0.2 between zones;
- plain: plain SCM estimates (Tyneside's augmented estimate depends on the weighting);
- without_tyneside: the zone flagged for method disagreement left out;
- log: log-NO2 estimates (about a proportional change); priors divided by a typical
  level of 30 ug/m3 (median pre-period zone average 29) so they are as weak as in ug/m3;
- without_scottish: English zones only ("charges cars" is then Bristol alone);
- priors_tight, priors_wide: prior sensitivity.

Two stages, as for the zone run: scripts/pool_zones.py fits and stores everything and
shows inputs and sampler diagnostics only; scripts/report_pooling.py shows the results.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from psycopg.types.json import Jsonb
from sqlalchemy import Engine, text

from caz import pooling as pl
from caz.zone_run import _insert

LOG_LEVEL = 30.0  # ug/m3; converts the priors to log units for the log version
SAMPLING = pl.Sampling(draws=4000, tune=2000, chains=4, target_accept=0.99, seed=20261218)


@dataclass(frozen=True)
class Version:
    name: str
    specification: str = "main"
    window: str = "year1"
    likelihood: str = "normal"
    s_column: str = "s_interval"
    rho: float = 0.0
    priors: pl.Priors = pl.Priors()
    drop_zones: tuple[str, ...] = ()
    drop_scottish: bool = False


VERSIONS = (
    Version("main"),
    Version("all_weeks", window="all"),
    Version("student_t", likelihood="t", s_column="s_sd"),
    Version("correlated", rho=pl.RHO_SENSITIVITY),
    Version("plain", specification="plain"),
    Version("without_tyneside", drop_zones=("tyneside",)),
    Version("log", specification="log",
            priors=pl.Priors(5.0 / LOG_LEVEL, 5.0 / LOG_LEVEL, 3.0 / LOG_LEVEL)),
    Version("without_scottish", drop_scottish=True),
    Version("priors_tight", priors=pl.Priors(2.0, 2.0, 1.0)),
    Version("priors_wide", priors=pl.Priors(10.0, 10.0, 6.0)),
)  # fmt: skip


def select(inputs: pd.DataFrame, version: Version) -> pd.DataFrame:
    """The zones a version pools."""
    keep = ~inputs["zone_id"].isin(version.drop_zones)
    if version.drop_scottish:
        keep &= ~inputs["scottish"]
    return inputs[keep].reset_index(drop=True)


def version_inputs(engine: Engine, version: Version, zone_label: str = "main") -> pd.DataFrame:
    inputs = pl.pooling_inputs(engine, zone_label, version.specification, version.window)
    return select(inputs, version)


def fit_version(inputs: pd.DataFrame, version: Version,
                sampling: pl.Sampling = SAMPLING) -> dict:  # fmt: skip
    """Fit one version; returns plain rows for the database."""
    result = pl.fit(inputs, version.s_column, version.likelihood, version.rho,
                    version.priors, sampling)  # fmt: skip
    fit = {
        "version": version.name, "specification": version.specification,
        "window_name": version.window, "likelihood": version.likelihood,
        "s_column": version.s_column, "rho": version.rho,
        "priors": Jsonb(asdict(version.priors)), "zones": inputs["zone_id"].tolist(),
        "n_cars": int(inputs["cars"].sum()), **result.diagnostics,
    }  # fmt: skip
    used = inputs.rename(columns={version.s_column: "s"})
    rows = used[["zone_id", "effect", "s", "cars", "scottish"]].to_dict("records")
    estimates = pl.summarise(result).rename(columns={"lower": "lower_95", "upper": "upper_95"})
    return {"fit": fit, "inputs": rows, "estimates": estimates.to_dict("records")}


# ---- storage ---------------------------------------------------------------------------

TABLES_SQL = Path(__file__).resolve().parents[2] / "sql" / "schema" / "06_pooled_estimates.sql"
DELETE_RUN = text("DELETE FROM model.pooled_runs WHERE label = :label")
INSERT_RUN = text("""INSERT INTO model.pooled_runs (label, zone_label, settings, git_commit)
                     VALUES (:label, :zone_label, CAST(:settings AS jsonb), :git_commit)
                     RETURNING run_id""")  # fmt: skip


def ensure_tables(engine: Engine) -> None:
    """Create the pooled tables if missing (also done by every database build)."""
    with engine.begin() as conn:
        conn.connection.cursor().execute(TABLES_SQL.read_text())


def settings() -> dict:
    return {
        "versions": [asdict(v) for v in VERSIONS], "sampling": asdict(SAMPLING),
        "nu_t": pl.NU_T, "log_level": LOG_LEVEL,
        "s_interval": "95% placebo half-width / 1.96",
        "s_sd": "RMSPE_pre x sd of the placebos' scaled effects",
    }  # fmt: skip


def store_run(engine: Engine, label: str, zone_label: str, results: list[dict],
              git_commit: str | None) -> int:  # fmt: skip
    """Store a pooled run in one transaction, replacing any earlier run of `label`."""
    with engine.begin() as conn:
        conn.execute(DELETE_RUN, {"label": label})
        run_id = conn.execute(INSERT_RUN, {
            "label": label, "zone_label": zone_label, "git_commit": git_commit,
            "settings": json.dumps(settings(), default=str),
        }).scalar_one()  # fmt: skip
        for r in results:
            fit = r["fit"] | {"run_id": run_id}
            sql = text(f"""INSERT INTO model.pooled_fits ({", ".join(fit)})
                           VALUES ({", ".join(":" + c for c in fit)}) RETURNING fit_id""")
            fit_id = conn.execute(sql, fit).scalar_one()
            _insert(conn, "pooled_inputs", [row | {"fit_id": fit_id} for row in r["inputs"]])
            _insert(conn, "pooled_estimates",
                    [row | {"fit_id": fit_id} for row in r["estimates"]])  # fmt: skip
    return run_id
