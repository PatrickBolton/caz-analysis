-- Pooled zone effects (caz.pooling_run, scripts/pool_zones.py). Schema `model` is never
-- dropped by a rebuild; rerunning a label replaces its rows (ON DELETE CASCADE).
-- Design: DECISIONS.md 2026-12-18 (Phase 3). Effects in ug/m3 (log version: log units).

CREATE SCHEMA IF NOT EXISTS model;

-- One row per run: the settings it used and the zone run it pooled.
CREATE TABLE IF NOT EXISTS model.pooled_runs (
    run_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label      text NOT NULL UNIQUE,
    zone_label text NOT NULL,  -- model.zone_runs.label of the pooled estimates
    settings   jsonb NOT NULL,
    git_commit text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per version (main and each sensitivity), with its sampler diagnostics.
CREATE TABLE IF NOT EXISTS model.pooled_fits (
    fit_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id        bigint NOT NULL REFERENCES model.pooled_runs ON DELETE CASCADE,
    version       text NOT NULL,   -- main, all_weeks, student_t, correlated, ...
    specification text NOT NULL,   -- zone specification pooled (main, plain, log)
    window_name   text NOT NULL CHECK (window_name IN ('year1', 'year2', 'all')),
    likelihood    text NOT NULL CHECK (likelihood IN ('normal', 't')),
    s_column      text NOT NULL CHECK (s_column IN ('s_interval', 's_sd')),
    rho           double precision NOT NULL,
    priors        jsonb NOT NULL,
    zones         text[] NOT NULL,
    n_cars        integer NOT NULL,  -- zones charging private cars
    divergences   integer NOT NULL,
    max_rhat      double precision NOT NULL,
    min_ess_bulk  double precision NOT NULL,
    UNIQUE (run_id, version)
);

-- The zones as they entered each version (inputs, not results).
CREATE TABLE IF NOT EXISTS model.pooled_inputs (
    fit_id   bigint NOT NULL REFERENCES model.pooled_fits ON DELETE CASCADE,
    zone_id  text NOT NULL,
    effect   double precision NOT NULL,
    s        double precision NOT NULL,  -- the noise scale used (s_column)
    cars     boolean NOT NULL,
    scottish boolean NOT NULL,
    PRIMARY KEY (fit_id, zone_id)
);

-- Posterior summaries: pooled quantities (mu, mu_cars, delta, sigma_tau, tau_new,
-- tau_new_cars) and each zone's shrunken effect (tau[zone]).
CREATE TABLE IF NOT EXISTS model.pooled_estimates (
    fit_id     bigint NOT NULL REFERENCES model.pooled_fits ON DELETE CASCADE,
    quantity   text NOT NULL,
    label      text NOT NULL,
    mean       double precision NOT NULL,
    sd         double precision NOT NULL,
    lower_95   double precision NOT NULL,
    upper_95   double precision NOT NULL,
    p_negative double precision NOT NULL,  -- posterior probability that it is below zero
    PRIMARY KEY (fit_id, quantity)
);
