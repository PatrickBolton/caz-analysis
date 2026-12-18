-- Zone effect estimates (caz.zone_run, scripts/run_zones.py). Schema `model` is never
-- dropped by a rebuild; rerunning a label replaces its rows (ON DELETE CASCADE).
-- Design: DECISIONS.md 2026-12-15 to 2026-12-18. Effects in ug/m3 (log specification:
-- log units, i.e. about a proportional change).

CREATE SCHEMA IF NOT EXISTS model;

-- One row per run: the settings it used.
CREATE TABLE IF NOT EXISTS model.zone_runs (
    run_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label      text NOT NULL UNIQUE,
    settings   jsonb NOT NULL,
    git_commit text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per zone x treated unit x specification: the fit (the same for every window).
CREATE TABLE IF NOT EXISTS model.zone_fits (
    fit_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id           bigint NOT NULL REFERENCES model.zone_runs ON DELETE CASCADE,
    zone_id          text NOT NULL,
    unit             text NOT NULL,  -- 'zone' (average of inside monitors) or a monitor
    location         text NOT NULL DEFAULT 'inside'
                     CHECK (location IN ('inside', 'edge', 'outside')),
    specification    text NOT NULL,  -- main, plain, did, log, no_covid, anticipation, ...
    status           text NOT NULL CHECK (status IN ('done', 'skipped')),
    detail           text,           -- why skipped
    method           text NOT NULL CHECK (method IN ('scm', 'did', 'augmented')),
    start_kind       text NOT NULL CHECK (start_kind IN ('charging_start', 'decision_date')),
    start_date       date NOT NULL,
    pre_first_week   date,
    first_post_week  date,
    n_pre_weeks      integer,
    n_post_weeks     integer,
    n_monitors       integer,
    n_donors         integer,
    n_donor_cities   integer,
    donor_weeks_filled integer,
    lambda           double precision,  -- ridge penalty (augmented only)
    rmspe_pre        double precision,
    j_eff            double precision,  -- 1 / sum(w^2)
    max_weight       double precision,
    max_weight_donor text,
    shift_size       double precision,  -- largest lasting pre-period gap shift
    shift_week       date,
    shift_threshold  double precision,  -- 95th percentile of the placebos' shifts
    shift_flagged    boolean,
    UNIQUE (run_id, zone_id, unit, specification)
);

-- Donor weights of each fit.
CREATE TABLE IF NOT EXISTS model.zone_fit_weights (
    fit_id       bigint NOT NULL REFERENCES model.zone_fits ON DELETE CASCADE,
    donor        text NOT NULL,
    city         text NOT NULL,
    weight       double precision NOT NULL,
    weeks_filled integer NOT NULL,  -- gap weeks filled from other donors, in the design span
    PRIMARY KEY (fit_id, donor)
);

-- Weekly treated series, its synthetic control and the gap, over the design span.
CREATE TABLE IF NOT EXISTS model.zone_fit_weeks (
    fit_id     bigint NOT NULL REFERENCES model.zone_fits ON DELETE CASCADE,
    week_start date NOT NULL,
    treated    double precision,  -- NaN-free: missing weeks are NULL
    synthetic  double precision NOT NULL,
    gap        double precision,
    PRIMARY KEY (fit_id, week_start)
);

-- One row per fit x post window: the effect, its placebo inference and donor dependence.
CREATE TABLE IF NOT EXISTS model.zone_estimates (
    estimate_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    fit_id           bigint NOT NULL REFERENCES model.zone_fits ON DELETE CASCADE,
    window_name      text NOT NULL CHECK (window_name IN ('year1', 'year2', 'all')),
    status           text NOT NULL CHECK (status IN ('done', 'skipped')),
    detail           text,
    n_weeks          integer,  -- treated weeks with data in the window
    effect           double precision,
    lower_95         double precision,
    upper_95         double precision,
    p_value          double precision,
    n_placebos       integer,
    loo_site_min     double precision,
    loo_site_max     double precision,
    loo_city_min     double precision,
    loo_city_max     double precision,
    most_influential text,
    max_shift        double precision,  -- largest move from dropping one site or city
    fragile          boolean,
    plain_effect     double precision,  -- plain SCM on the same panel (augmented fits)
    method_gap       double precision,  -- effect minus plain_effect
    method_gap_threshold double precision,  -- 95th percentile of |gap| at fake zones
    method_disagrees boolean,           -- |method_gap| above the threshold
    UNIQUE (fit_id, window_name)
);

-- Added 2026-12-18 to tables created before the spillover fits.
ALTER TABLE model.zone_fits ADD COLUMN IF NOT EXISTS location text NOT NULL DEFAULT 'inside'
    CHECK (location IN ('inside', 'edge', 'outside'));

-- Added 2026-12-18 to tables created before the method-disagreement flag.
ALTER TABLE model.zone_estimates
    ADD COLUMN IF NOT EXISTS plain_effect double precision,
    ADD COLUMN IF NOT EXISTS method_gap double precision,
    ADD COLUMN IF NOT EXISTS method_gap_threshold double precision,
    ADD COLUMN IF NOT EXISTS method_disagrees boolean;

-- The placebos behind each estimate (for plots, and for pooling across zones later).
CREATE TABLE IF NOT EXISTS model.zone_placebos (
    estimate_id bigint NOT NULL REFERENCES model.zone_estimates ON DELETE CASCADE,
    kind        text NOT NULL CHECK (kind IN ('space', 'time')),
    label       text NOT NULL,
    effect      double precision NOT NULL,
    rmspe_pre   double precision NOT NULL,
    pre_shift   double precision,  -- space placebos only
    PRIMARY KEY (estimate_id, kind, label)
);

-- One readable row per estimate.
CREATE OR REPLACE VIEW model.zone_results AS
SELECT r.label, f.zone_id, f.unit, f.specification, f.method, f.start_kind, e.window_name,
       coalesce(e.status, f.status) AS status, coalesce(e.detail, f.detail) AS detail,
       e.effect, e.lower_95, e.upper_95,
       e.p_value, e.n_placebos, f.rmspe_pre, f.n_donors, f.j_eff, f.max_weight_donor,
       e.fragile, e.most_influential, f.shift_flagged, f.shift_size, f.shift_week,
       f.n_pre_weeks, f.n_post_weeks, e.n_weeks, e.plain_effect, e.method_gap,
       e.method_disagrees, f.location
FROM model.zone_runs r
JOIN model.zone_fits f USING (run_id)
LEFT JOIN model.zone_estimates e USING (fit_id);
