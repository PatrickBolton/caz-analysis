"""The results bundle: small Parquet files exported from the database for the public app
(Phase 4; DECISIONS.md, the hosting decision
and 2026-12-19).

The app (caz.app, FastAPI, Streamlit) reads only these files, never the database, so it
can run anywhere without the 10-million-row hourly data. Contents:
- zones, monitors (for the map), boundaries (GeoJSON);
- zone_estimates: every stored estimate of the zone run (all specifications, windows,
  monitors and rings, with flags); zone_weeks: each zone's weekly treated and synthetic
  series (main specification, zone average);
- pooled_estimates and spillover_estimates: every stored pooled summary;
- pooled_draws: predictive draws for a new zone of each class (tau_new, tau_new_cars) from
  the pooling model's main and log versions, refitted with the stored seed and checked
  against the stored summaries (`check_draws`), for the scenario tool;
- city_levels: each monitor's 2025 annual mean NO2 in the control cities (the cities
  without a charging zone), for the scenario tool's city outlook;
- manifest.json: when, from which runs and commit, with row counts.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

LEVEL_YEAR = 2025
MIN_VALID_DAYS = 274  # 75% of the year's days, each with >= 18 hours (panel.site_daily)
DRAW_VERSIONS = ("main", "log")
DRAW_QUANTITIES = ("mu", "mu_cars", "delta", "sigma_tau", "tau_new", "tau_new_cars")
STORED_QUANTITIES = ("tau_new", "tau_new_cars")  # the predictive draws, by class
DRAW_TOLERANCE = 0.1  # allowed |refit mean - stored mean| in posterior sds

ZONES = text("""
    SELECT zone_id, city, country, class, charging_start, decision_date,
           includes_private_cars AS charges_cars, ST_Y(centre) AS lat, ST_X(centre) AS lon
    FROM ref.zones WHERE include ORDER BY charging_start
""")
CITIES = text("""
    SELECT city_id, city, country, role, ST_Y(centre) AS lat, ST_X(centre) AS lon
    FROM ref.control_cities WHERE include ORDER BY city
""")
MONITORS = text("""
    SELECT a.area_id, a.area_type, a.location, a.site_class, a.distance_m,
           s.network || ' ' || s.site_id AS monitor, s.site_name,
           ST_Y(s.geom) AS lat, ST_X(s.geom) AS lon
    FROM aq.site_areas a JOIN aq.sites s USING (network, site_id)
    ORDER BY a.area_id, a.location, monitor
""")
BOUNDARIES = text("""
    SELECT b.zone_id, ST_AsGeoJSON(b.geom, 6) AS geometry, b.source, b.licence
    FROM ref.zone_boundaries b JOIN ref.zones z USING (zone_id) WHERE z.include
""")
ESTIMATES = text("""
    SELECT zone_id, unit, location, specification, method, start_kind, window_name, status,
           detail, effect, lower_95, upper_95, p_value, n_placebos, rmspe_pre, n_donors,
           fragile, shift_flagged, method_disagrees, plain_effect, n_pre_weeks, n_post_weeks
    FROM model.zone_results WHERE label = :label
""")
WEEKS = text("""
    SELECT f.zone_id, w.week_start, w.treated, w.synthetic, w.gap
    FROM model.zone_runs r JOIN model.zone_fits f USING (run_id)
    JOIN model.zone_fit_weeks w USING (fit_id)
    WHERE r.label = :label AND f.specification = 'main' AND f.unit = 'zone'
      AND f.location = 'inside'
    ORDER BY f.zone_id, w.week_start
""")
POOLED = text("""
    SELECT f.version, e.quantity, e.label, e.mean, e.sd, e.lower_95, e.upper_95, e.p_negative
    FROM model.pooled_runs r JOIN model.pooled_fits f USING (run_id)
    JOIN model.pooled_estimates e USING (fit_id) WHERE r.label = :label
""")
SPILLOVER = text("""
    SELECT r.label AS model, f.version, e.quantity, e.label, e.mean, e.sd, e.lower_95,
           e.upper_95, e.p_negative, e.p_positive
    FROM model.spillover_runs r JOIN model.spillover_fits f USING (run_id)
    JOIN model.spillover_estimates e USING (fit_id) WHERE r.label = ANY(:labels)
""")
LEVELS = text("""
    SELECT a.area_id AS city_id, s.network || ' ' || s.site_id AS monitor, s.site_name,
           a.site_class, ST_Y(s.geom) AS lat, ST_X(s.geom) AS lon,
           count(d.no2) AS valid_days, avg(d.no2) AS level
    FROM panel.site_daily d
    JOIN aq.site_areas a USING (network, site_id)
    JOIN aq.sites s USING (network, site_id)
    WHERE a.area_type = 'control' AND extract(year FROM d.day) = :year
    GROUP BY 1, 2, 3, 4, 5, 6
    HAVING count(d.no2) >= :min_days
    ORDER BY 1, 2
""")


def read_tables(engine: Engine, zone_label: str = "main", pooled_label: str = "main",
                spillover_labels: tuple[str, ...] = ("main", "site_class")) -> dict:  # fmt: skip
    """Every table of the bundle except the posterior draws, as DataFrames."""
    with engine.connect() as conn:

        def read(sql, **params) -> pd.DataFrame:
            return pd.read_sql(sql, conn, params=params)

        return {
            "zones": read(ZONES), "cities": read(CITIES), "monitors": read(MONITORS),
            "boundaries": read(BOUNDARIES),
            "zone_estimates": read(ESTIMATES, label=zone_label),
            "zone_weeks": read(WEEKS, label=zone_label),
            "pooled_estimates": read(POOLED, label=pooled_label),
            "spillover_estimates": read(SPILLOVER, labels=list(spillover_labels)),
            "city_levels": read(LEVELS, year=LEVEL_YEAR, min_days=MIN_VALID_DAYS),
        }  # fmt: skip


def draws_frame(posterior, version: str) -> pd.DataFrame:
    """One row per draw (chains stacked) of the quantities in DRAW_QUANTITIES present."""
    columns = {q: posterior[q].values.ravel() for q in DRAW_QUANTITIES if q in posterior}
    out = pd.DataFrame(columns)
    out.insert(0, "draw", np.arange(len(out)))
    out.insert(0, "version", version)
    return out


def check_draws(draws: pd.DataFrame, stored: pd.DataFrame,
                tolerance: float = DRAW_TOLERANCE) -> pd.DataFrame:  # fmt: skip
    """Compare the draws' means with the stored summaries (version, quantity, mean, sd);
    raises if any differs by more than `tolerance` posterior sds."""
    rows = []
    for version, group in draws.groupby("version"):
        for q in DRAW_QUANTITIES:
            if q not in group:
                continue
            ref = stored[(stored["version"] == version) & (stored["quantity"] == q)]
            if ref.empty:
                raise ValueError(f"no stored summary for {version} {q}")
            ref = ref.iloc[0]
            diff = (group[q].mean() - ref["mean"]) / ref["sd"]
            rows.append({"version": version, "quantity": q, "stored_mean": ref["mean"],
                         "draws_mean": group[q].mean(), "diff_in_sd": diff})  # fmt: skip
    out = pd.DataFrame(rows)
    bad = out[out["diff_in_sd"].abs() > tolerance]
    if not bad.empty:
        raise ValueError(f"draws do not reproduce the stored summaries:\n{bad.to_string()}")
    return out


def write(tables: dict, draws: pd.DataFrame, out: Path, manifest: dict) -> dict:
    """Write the Parquet files, boundaries.geojson and manifest.json; returns the manifest
    with row counts."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, frame in tables.items():
        if name == "boundaries":
            continue
        frame.to_parquet(out / f"{name}.parquet", index=False)
        counts[name] = len(frame)
    # Only the predictive draws the scenario uses are stored (all were checked against the
    # stored summaries first), as float32: 7 significant digits, far below the draws' Monte
    # Carlo error. Keeps the file under the repo's 1 MB limit for committed files.
    keep = ["version", "draw", *[q for q in STORED_QUANTITIES if q in draws]]
    stored = draws[keep].astype(dict.fromkeys(keep[2:], "float32"))
    stored.to_parquet(out / "pooled_draws.parquet", index=False, compression="zstd")
    counts["pooled_draws"] = len(draws)
    features = [{"type": "Feature", "geometry": json.loads(r.geometry),
                 "properties": {"zone_id": r.zone_id, "source": r.source,
                                "licence": r.licence}}
                for r in tables["boundaries"].itertuples()]  # fmt: skip
    (out / "boundaries.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}) + "\n"
    )
    counts["boundaries"] = len(features)
    manifest = manifest | {
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "level_year": LEVEL_YEAR, "min_valid_days": MIN_VALID_DAYS, "rows": counts,
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return manifest
