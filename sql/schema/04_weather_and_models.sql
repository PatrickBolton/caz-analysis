-- ERA5 weather and weather-normalised NO2. Like obs.hourly, these tables are NOT
-- dropped on rebuild (IF NOT EXISTS): the weather comes from ~30 downloads and the
-- normalised series from about an hour of model fitting
-- (scripts/deweather_sites.py). Changing them later needs a migration.

-- Hourly ERA5 reanalysis per grid cell (0.25 degrees, ~25 km), from the Open-Meteo
-- archive API. A cell is named by its centre; nearby monitors share a cell
-- (obs.era5_site_cells). Timestamps are UTC and hour-beginning, like obs.hourly:
-- radiation and precipitation (preceding-hour values at the source) are already
-- moved back one hour (caz.weather.era5_table).
CREATE TABLE IF NOT EXISTS obs.era5_hourly (
    cell_lat    numeric(5, 2) NOT NULL,
    cell_lon    numeric(5, 2) NOT NULL,
    measured_at timestamptz NOT NULL,
    ws   double precision NOT NULL,  -- wind speed at 10 m, m/s
    wd   double precision NOT NULL,  -- wind direction at 10 m, degrees
    temp double precision NOT NULL,  -- air temperature at 2 m, degrees C
    rh   double precision NOT NULL,  -- relative humidity at 2 m, %
    sp   double precision NOT NULL,  -- surface pressure, hPa
    blh  double precision,           -- boundary-layer height, m; missing Jan-Jun 2024
                                     -- at Open-Meteo, so not a model predictor
    ssr  double precision NOT NULL,  -- shortwave radiation, W/m2
    tcc  double precision NOT NULL,  -- total cloud cover, %
    tp   double precision NOT NULL,  -- precipitation, mm
    PRIMARY KEY (cell_lat, cell_lon, measured_at)
);

-- The ERA5 cell of each instrument: the grid point Open-Meteo serves for the
-- instrument's own coordinates with cell_selection=land, the nearest mostly-land
-- cell (caz.weather.land_cell). For coastal monitors the strictly nearest cell can
-- be mostly sea (Aberdeen, Plymouth, Portsmouth: 11 of 140 instruments,
-- 2026-12-17). lat/lon: the coordinates probed; if the site moves, it is probed again.
CREATE TABLE IF NOT EXISTS obs.era5_site_cells (
    network   text NOT NULL,
    site_id   text NOT NULL,
    lat       double precision NOT NULL,
    lon       double precision NOT NULL,
    cell_lat  numeric(5, 2) NOT NULL,
    cell_lon  numeric(5, 2) NOT NULL,
    probed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (network, site_id)
);

-- Which period each cell has been loaded for (one load per cell).
CREATE TABLE IF NOT EXISTS obs.era5_loads (
    cell_lat   numeric(5, 2) NOT NULL,
    cell_lon   numeric(5, 2) NOT NULL,
    start_date date NOT NULL,
    end_date   date NOT NULL,
    n_hours    integer NOT NULL,
    loaded_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (cell_lat, cell_lon)
);

-- Model outputs: derived by Python, slow to recompute, and kept with the settings
-- that produced them.
CREATE SCHEMA IF NOT EXISTS model;

-- One row per instrument and run label ('main', or e.g. 'seed1' for a check).
-- status 'skipped': too few complete hours to train a model (detail says why).
CREATE TABLE IF NOT EXISTS model.deweather_runs (
    run_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label            text NOT NULL,
    network          text NOT NULL,
    site_id          text NOT NULL,
    status           text NOT NULL CHECK (status IN ('done', 'skipped')),
    detail           text,
    cell_lat         numeric(5, 2) NOT NULL,
    cell_lon         numeric(5, 2) NOT NULL,
    window_start     date NOT NULL,
    window_end       date NOT NULL,
    n_train          integer NOT NULL,  -- complete hours (NO2 and weather) used
    r2_oob           double precision,  -- out-of-bag R^2 of the forest
    n_trees          integer NOT NULL,
    n_samples        integer NOT NULL,  -- weather resamples per hour
    max_features     text NOT NULL,
    min_samples_leaf integer NOT NULL,
    seed             integer NOT NULL,
    variables        text[] NOT NULL,   -- predictors, time and weather
    git_commit       text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (label, network, site_id)
);

-- Hourly observed and weather-normalised NO2 for each completed run.
CREATE TABLE IF NOT EXISTS model.deweathered_hourly (
    run_id      bigint NOT NULL REFERENCES model.deweather_runs ON DELETE CASCADE,
    measured_at timestamptz NOT NULL,
    observed    double precision NOT NULL,  -- ug/m3, as in panel.hourly_clean
    normalised  double precision NOT NULL,  -- ug/m3, under average weather
    PRIMARY KEY (run_id, measured_at)
);
