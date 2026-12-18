-- Pooled spillover effects (caz.spillover_run, scripts/spillover_fit.py). Schema `model`
-- is never dropped by a rebuild; rerunning a label replaces its rows (ON DELETE CASCADE).
-- Design: DECISIONS.md 2026-12-18 (spillover). Effects in ug/m3.

CREATE SCHEMA IF NOT EXISTS model;

CREATE TABLE IF NOT EXISTS model.spillover_runs (
    run_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label      text NOT NULL UNIQUE,
    zone_label text NOT NULL,  -- model.zone_runs.label of the monitor estimates
    settings   jsonb NOT NULL,
    git_commit text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per version, with its sampler diagnostics.
CREATE TABLE IF NOT EXISTS model.spillover_fits (
    fit_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id       bigint NOT NULL REFERENCES model.spillover_runs ON DELETE CASCADE,
    version      text NOT NULL,  -- main, all_weeks, rho_high, without_flagged
    window_name  text NOT NULL CHECK (window_name IN ('year1', 'year2', 'all')),
    rho_city     double precision NOT NULL,
    priors       jsonb NOT NULL,
    n_monitors   integer NOT NULL,
    n_zones      integer NOT NULL,
    divergences  integer NOT NULL,
    max_rhat     double precision NOT NULL,
    min_ess_bulk double precision NOT NULL,
    UNIQUE (run_id, version)
);

-- The monitors as they entered each version (inputs, not results).
CREATE TABLE IF NOT EXISTS model.spillover_inputs (
    fit_id     bigint NOT NULL REFERENCES model.spillover_fits ON DELETE CASCADE,
    zone_id    text NOT NULL,
    monitor    text NOT NULL,
    ring       text NOT NULL CHECK (ring IN ('inside', 'edge', 'outside')),
    effect     double precision NOT NULL,
    s          double precision NOT NULL,
    site_class text,
    distance_m integer,  -- from the zone boundary (0 inside)
    PRIMARY KEY (fit_id, zone_id, monitor)
);

-- Posterior summaries: ring means, contrasts, spreads, and each monitor's shrunken
-- effect (tau[monitor]).
CREATE TABLE IF NOT EXISTS model.spillover_estimates (
    fit_id     bigint NOT NULL REFERENCES model.spillover_fits ON DELETE CASCADE,
    quantity   text NOT NULL,
    label      text NOT NULL,
    mean       double precision NOT NULL,
    sd         double precision NOT NULL,
    lower_95   double precision NOT NULL,
    upper_95   double precision NOT NULL,
    p_negative double precision NOT NULL,
    p_positive double precision NOT NULL,
    PRIMARY KEY (fit_id, quantity)
);
