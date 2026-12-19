"""The real spillover fit: the main version and its sensitivities, stored in the database.

Versions (DECISIONS.md 2026-12-18; agreed before any pooled spillover result was seen):
- main: year 1, per-monitor main estimates, s = 95% half-width / 1.96, same-city error
  correlation 0.1;
- all_weeks: all post weeks, correlation 0.15;
- rho_high: year 1 with correlation 0.3;
- without_flagged: year 1 without the monitors flagged for method disagreement (their
  result depends on the weighting), as "without Tyneside" in the zone pooling.

Roadside against background (DECISIONS.md 2026-12-19; label "site_class"): the same model
with the site-type term, in versions main, all_weeks, without_flagged, without_industrial
(drops the two industrial monitors, which otherwise count as not roadside) and percent (each
monitor's effect and s as a percentage of its own pre-period level, so a cut that is the same
in percent at a busier roadside monitor does not show up as a site-type difference; priors
scaled by 100 / 29, the median pre-period zone level, as the log version of the pooling).

Two stages, as for the zone run and the pooling: scripts/spillover_fit.py fits and
stores everything and shows inputs and sampler diagnostics only;
scripts/report_spillover.py shows the results.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from psycopg.types.json import Jsonb
from sqlalchemy import Engine, text

from caz import pooling as pl
from caz import spillover as sp
from caz.zone_run import _insert

SAMPLING = pl.Sampling(draws=4000, tune=2000, chains=4, target_accept=0.99, seed=20261218)
PERCENT_SCALE = 100 / 29  # µg/m³ priors to % of a typical 29 µg/m³ pre-period level


@dataclass(frozen=True)
class Version:
    name: str
    window: str = "year1"
    rho_city: float = sp.RHO_CITY["year1"]
    drop_flagged: bool = False
    site_term: bool = False
    drop_industrial: bool = False
    percent: bool = False

    @property
    def priors(self) -> sp.Priors:
        base = sp.Priors()
        if not self.percent:
            return base
        return sp.Priors(*(PERCENT_SCALE * v for v in asdict(base).values()))


VERSIONS = (
    Version("main"),
    Version("all_weeks", window="all", rho_city=sp.RHO_CITY["all"]),
    Version("rho_high", rho_city=sp.RHO_CITY_SENSITIVITY),
    Version("without_flagged", drop_flagged=True),
)
SITE_VERSIONS = (
    Version("main", site_term=True),
    Version("all_weeks", window="all", rho_city=sp.RHO_CITY["all"], site_term=True),
    Version("without_flagged", drop_flagged=True, site_term=True),
    Version("without_industrial", drop_industrial=True, site_term=True),
    Version("percent", site_term=True, percent=True),
)
MODELS = {"rings": VERSIONS, "site_class": SITE_VERSIONS}  # versions by model


def select(inputs: pd.DataFrame, version: Version) -> pd.DataFrame:
    """The monitors a version pools."""
    keep = pd.Series(True, index=inputs.index)
    if version.drop_flagged:
        keep &= inputs["method_disagrees"].ne(True)
    if version.drop_industrial:
        keep &= inputs["site_class"].ne("industrial")
    return inputs[keep].reset_index(drop=True)


def to_percent(inputs: pd.DataFrame, levels: pd.Series) -> pd.DataFrame:
    """Effect and noise scales as a percentage of each monitor's pre-period level."""
    out = inputs.copy()
    for col in ("effect", "s_interval", "s_sd"):
        if col in out:
            out[col] = 100 * out[col] / levels
    return out.assign(pre_level=levels)


def version_inputs(engine: Engine, version: Version, zone_label: str = "main") -> pd.DataFrame:
    inputs = select(sp.monitor_inputs(engine, zone_label, version.window), version)
    if version.percent:
        inputs = to_percent(inputs, sp.pre_levels(engine, inputs))
    return inputs


def fit_version(inputs: pd.DataFrame, version: Version,
                sampling: pl.Sampling = SAMPLING) -> dict:  # fmt: skip
    """Fit one version; returns plain rows for the database."""
    result = sp.fit(inputs, version.rho_city, priors=version.priors, sampling=sampling,
                    site_term=version.site_term)  # fmt: skip
    fit = {
        "version": version.name, "window_name": version.window, "rho_city": version.rho_city,
        "priors": Jsonb(asdict(version.priors)), "n_monitors": len(inputs),
        "n_zones": int(inputs["zone_id"].nunique()), **result.diagnostics,
    }  # fmt: skip
    used = inputs.rename(columns={"s_interval": "s"}).assign(ring=inputs["ring"].astype(str))
    used["distance_m"] = used["distance_m"].astype("Int64")
    rows = used[["zone_id", "monitor", "ring", "effect", "s", "site_class",
                 "distance_m"]].to_dict("records")  # fmt: skip
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in rows]
    estimates = sp.summarise(result).rename(columns={"lower": "lower_95", "upper": "upper_95"})
    return {"fit": fit, "inputs": rows, "estimates": estimates.to_dict("records")}


# ---- storage ---------------------------------------------------------------------------

TABLES_SQL = Path(__file__).resolve().parents[2] / "sql" / "schema" / "07_spillover_estimates.sql"
DELETE_RUN = text("DELETE FROM model.spillover_runs WHERE label = :label")
INSERT_RUN = text("""INSERT INTO model.spillover_runs (label, zone_label, settings, git_commit)
                     VALUES (:label, :zone_label, :settings, :git_commit) RETURNING run_id""")


def ensure_tables(engine: Engine) -> None:
    """Create the spillover tables if missing (also done by every database build)."""
    with engine.begin() as conn:
        conn.connection.cursor().execute(TABLES_SQL.read_text())


def settings(versions: tuple[Version, ...] = VERSIONS) -> dict:
    return {
        "versions": [asdict(v) for v in versions], "sampling": asdict(SAMPLING),
        "priors": asdict(sp.Priors()), "s": "95% placebo half-width / 1.96",
        "rho_city": "error correlation between monitors of the same zone (calibration)",
        "site_term": "beta * (not roadside); background and industrial count as not roadside",
        "percent": "effect and s as % of the monitor's own pre-period level",
    }  # fmt: skip


def store_run(engine: Engine, label: str, zone_label: str, results: list[dict],
              git_commit: str | None, versions: tuple[Version, ...] = VERSIONS) -> int:  # fmt: skip
    """Store a spillover run in one transaction, replacing any earlier run of `label`."""
    with engine.begin() as conn:
        conn.execute(DELETE_RUN, {"label": label})
        run_id = conn.execute(INSERT_RUN, {"label": label, "zone_label": zone_label,
                                           "settings": Jsonb(settings(versions)),
                                           "git_commit": git_commit}).scalar_one()  # fmt: skip
        for r in results:
            fit = r["fit"] | {"run_id": run_id}
            sql = text(f"""INSERT INTO model.spillover_fits ({", ".join(fit)})
                           VALUES ({", ".join(":" + c for c in fit)}) RETURNING fit_id""")
            fit_id = conn.execute(sql, fit).scalar_one()
            _insert(conn, "spillover_inputs", [row | {"fit_id": fit_id} for row in r["inputs"]])
            _insert(conn, "spillover_estimates",
                    [row | {"fit_id": fit_id} for row in r["estimates"]])  # fmt: skip
    return run_id
