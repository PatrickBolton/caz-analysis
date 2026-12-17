"""Weather normalisation of every study instrument, stored in the database.

The steps around caz.deweather.normalise that touch the database:
    1. which instruments to normalise, and their ERA5 grid cell (aq.site_era5_cell);
    2. load ERA5 for each cell once (obs.era5_hourly), since nearby instruments share a cell;
    3. read an instrument's hourly NO2 with its cell's weather;
    4. store the result with its settings (model.deweather_runs, model.deweathered_hourly).
Run by scripts/deweather_sites.py. Decisions: docs/DECISIONS.md, 2026-12-17.
"""

import datetime as dt
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import Connection, Engine, text

from caz import deweather
from caz.weather import VARIABLES

# One model per instrument over its whole record in this window; weather is
# resampled from the same window.
WINDOW_START = dt.date(2016, 1, 1)
WINDOW_END = dt.date(2025, 12, 31)
MIN_TRAIN_HOURS = 24 * 365  # at least a year of complete hours, or the site is skipped
STORED = list(VARIABLES.values())  # all ERA5 variables, kept in obs.era5_hourly
# Predictors: all but boundary-layer height, which Open-Meteo's ERA5 lacks for
# January-June 2024 (start of three Scottish zones). Without it, out-of-bag R^2 fell
# only 0.818 -> 0.809 at Glasgow Kerbside (DECISIONS.md 2026-12-17).
WEATHER = [c for c in STORED if c != "blh"]


@dataclass(frozen=True)
class Window:
    start: dt.date = WINDOW_START
    end: dt.date = WINDOW_END

    @property
    def end_exclusive(self) -> dt.date:
        return self.end + dt.timedelta(days=1)


STUDY_WINDOW = Window()


UNPROBED = text("""
    SELECT i.network, i.site_id, i.lat, i.lon
    FROM aq.study_instruments i
    LEFT JOIN aq.site_era5_cell c USING (network, site_id)
    WHERE c.cell_lat IS NULL
    ORDER BY i.network, i.site_id
""")


def instruments_without_cell(engine: Engine) -> pd.DataFrame:
    """Study instruments with no ERA5 cell yet, or whose coordinates changed since."""
    with engine.connect() as conn:
        return pd.read_sql(UNPROBED, conn)


def store_site_cell(
    engine: Engine, network: str, site_id: str, lat: float, lon: float, cell: tuple[float, float]
) -> None:
    """Record the ERA5 cell served for an instrument at (lat, lon) (caz.weather.land_cell)."""
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO obs.era5_site_cells (network, site_id, lat, lon, cell_lat, cell_lon)
                VALUES (:network, :site_id, :lat, :lon, :cell_lat, :cell_lon)
                ON CONFLICT (network, site_id) DO UPDATE
                SET lat = EXCLUDED.lat, lon = EXCLUDED.lon, cell_lat = EXCLUDED.cell_lat,
                    cell_lon = EXCLUDED.cell_lon, probed_at = now()
            """),
            {"network": network, "site_id": site_id, "lat": lat, "lon": lon,
             "cell_lat": cell[0], "cell_lon": cell[1]},
        )  # fmt: skip


TODO = text("""
    SELECT c.network, c.site_id, c.cell_lat::float AS cell_lat, c.cell_lon::float AS cell_lon
    FROM aq.site_era5_cell c
    LEFT JOIN model.deweather_runs r
           ON (r.network, r.site_id, r.label) = (c.network, c.site_id, :label)
    WHERE r.run_id IS NULL OR :redo
    ORDER BY c.network, c.site_id
""")


def sites_to_normalise(engine: Engine, label: str, redo: bool = False) -> pd.DataFrame:
    """Study instruments without a run under `label` (all of them if `redo`), with their cell."""
    with engine.connect() as conn:
        return pd.read_sql(TODO, conn, params={"label": label, "redo": redo})


LOADED_CELLS = text("""
    SELECT cell_lat::float AS cell_lat, cell_lon::float AS cell_lon
    FROM obs.era5_loads WHERE start_date <= :start AND end_date >= :end
""")


def cells_to_load(engine: Engine, cells: pd.DataFrame, window: Window) -> pd.DataFrame:
    """The distinct cells in `cells` (cell_lat, cell_lon) not yet loaded for the whole window."""
    wanted = cells[["cell_lat", "cell_lon"]].drop_duplicates()
    with engine.connect() as conn:
        loaded = pd.read_sql(LOADED_CELLS, conn, params={"start": window.start, "end": window.end})
    merged = wanted.merge(loaded, how="left", indicator=True)
    return merged[merged["_merge"] == "left_only"].drop(columns="_merge").reset_index(drop=True)


def load_era5_cell(
    engine: Engine, cell_lat: float, cell_lon: float, table: pd.DataFrame, window: Window
) -> None:
    """Replace a cell's weather with `table` (from caz.weather.cell_table), atomically."""
    key = {"lat": cell_lat, "lon": cell_lon}
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM obs.era5_hourly WHERE cell_lat = :lat AND cell_lon = :lon"), key
        )
        cursor = conn.connection.driver_connection.cursor()
        columns = ["cell_lat", "cell_lon", "measured_at", *STORED]
        with cursor.copy(f"COPY obs.era5_hourly ({', '.join(columns)}) FROM STDIN") as copy:
            for row in table[["measured_at", *STORED]].itertuples(index=False):
                values = [None if pd.isna(v) else float(v) for v in row[1:]]
                copy.write_row([cell_lat, cell_lon, row[0].to_pydatetime(), *values])
        conn.execute(
            text("""
                INSERT INTO obs.era5_loads (cell_lat, cell_lon, start_date, end_date, n_hours)
                VALUES (:lat, :lon, :start, :end, :n)
                ON CONFLICT (cell_lat, cell_lon) DO UPDATE
                SET start_date = EXCLUDED.start_date, end_date = EXCLUDED.end_date,
                    n_hours = EXCLUDED.n_hours, loaded_at = now()
            """),
            key | {"start": window.start, "end": window.end, "n": len(table)},
        )


SITE_HOURS = text(f"""
    SELECT h.measured_at, h.no2 AS value, {", ".join(f"e.{c}" for c in WEATHER)}
    FROM panel.hourly_clean h
    LEFT JOIN obs.era5_hourly e
           ON e.cell_lat = CAST(:lat AS numeric) AND e.cell_lon = CAST(:lon AS numeric)
          AND e.measured_at = h.measured_at
    WHERE h.network = :network AND h.site_id = :site_id AND h.no2 IS NOT NULL
      AND h.measured_at >= :start AND h.measured_at < :end
    ORDER BY h.measured_at
""")


def site_hours(engine: Engine, site: pd.Series, window: Window) -> pd.DataFrame:
    """Hourly NO2 (cleaned and pooled, panel.hourly_clean) of one instrument, with its weather.

    Columns: measured_at (UTC), value, and the ERA5 columns (missing if the cell has no
    weather for that hour).
    """
    params = {"network": site["network"], "site_id": site["site_id"],
              "lat": site["cell_lat"], "lon": site["cell_lon"],
              "start": window.start, "end": window.end_exclusive}  # fmt: skip
    with engine.connect() as conn:
        df = pd.read_sql(SITE_HOURS, conn, params=params)
    df["measured_at"] = pd.to_datetime(df["measured_at"], utc=True)
    return df


def complete_hours(hours: pd.DataFrame) -> int:
    """Hours with NO2 and all weather variables: the hours a forest can train on."""
    return int(hours.dropna(subset=["value", *WEATHER]).shape[0])


INSERT_RUN = text("""
    INSERT INTO model.deweather_runs
        (label, network, site_id, status, detail, cell_lat, cell_lon, window_start,
         window_end, n_train, r2_oob, n_trees, n_samples, max_features, min_samples_leaf,
         seed, variables, git_commit)
    VALUES (:label, :network, :site_id, :status, :detail, :cell_lat, :cell_lon, :start,
            :end, :n_train, :r2_oob, :n_trees, :n_samples, :max_features, :min_samples_leaf,
            :seed, :variables, :git_commit)
    RETURNING run_id
""")


def store_run(
    engine: Engine,
    label: str,
    site: pd.Series,
    window: Window,
    n_train: int,
    result: deweather.Normalised | None,
    *,
    n_trees: int,
    n_samples: int,
    seed: int,
    git_commit: str | None,
    detail: str | None = None,
) -> int:
    """Store one run (replacing any earlier run under `label`); `result` None means skipped.

    Returns the run_id.
    """
    params = {
        "label": label, "network": site["network"], "site_id": site["site_id"],
        "status": "skipped" if result is None else "done", "detail": detail,
        "cell_lat": site["cell_lat"], "cell_lon": site["cell_lon"],
        "start": window.start, "end": window.end, "n_train": n_train,
        "r2_oob": None if result is None else result.r2_oob,
        "n_trees": n_trees, "n_samples": n_samples, "max_features": deweather.MAX_FEATURES,
        "min_samples_leaf": deweather.MIN_SAMPLES_LEAF, "seed": seed,
        "variables": [*deweather.TIME_VARIABLES, *WEATHER], "git_commit": git_commit,
    }  # fmt: skip
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM model.deweather_runs "
                 "WHERE label = :label AND network = :network AND site_id = :site_id"),
            params,
        )  # fmt: skip
        run_id = conn.execute(INSERT_RUN, params).scalar_one()
        if result is not None:
            _copy_hourly(conn, run_id, result.hourly)
    return run_id


def _copy_hourly(conn: Connection, run_id: int, hourly: pd.DataFrame) -> None:
    cursor = conn.connection.driver_connection.cursor()
    copy_sql = (
        "COPY model.deweathered_hourly (run_id, measured_at, observed, normalised) FROM STDIN"
    )
    with cursor.copy(copy_sql) as copy:
        for row in hourly[["measured_at", "observed", "normalised"]].itertuples(index=False):
            copy.write_row([run_id, row[0].to_pydatetime(), float(row[1]), float(row[2])])


def normalise_site(
    engine: Engine,
    site: pd.Series,
    label: str,
    window: Window = STUDY_WINDOW,
    *,
    n_trees: int = deweather.N_TREES,
    n_samples: int = deweather.N_SAMPLES,
    seed: int = 0,
    git_commit: str | None = None,
    min_train_hours: int = MIN_TRAIN_HOURS,
) -> dict:
    """Read, normalise and store one instrument. Returns a summary for the progress log."""
    hours = site_hours(engine, site, window)
    n_train = complete_hours(hours)
    settings = {"n_trees": n_trees, "n_samples": n_samples, "seed": seed,
                "git_commit": git_commit}  # fmt: skip
    if n_train < min_train_hours:
        detail = f"{n_train} complete hours, fewer than {min_train_hours}"
        store_run(engine, label, site, window, n_train, None, detail=detail, **settings)
        return {"status": "skipped", "n_train": n_train, "detail": detail}
    result = deweather.normalise(hours, WEATHER, n_samples=n_samples, n_trees=n_trees, seed=seed)
    store_run(engine, label, site, window, n_train, result, **settings)
    return {"status": "done", "n_train": n_train, "r2_oob": result.r2_oob}
