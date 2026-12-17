-- Weather-normalised NO2 panels, and the ERA5 cell of each study instrument.

-- Every instrument in the study areas, with its coordinates.
CREATE VIEW aq.study_instruments AS
SELECT DISTINCT a.network, a.site_id, ST_Y(s.geom) AS lat, ST_X(s.geom) AS lon
FROM aq.site_areas a
JOIN aq.sites s USING (network, site_id);

-- Its ERA5 cell (obs.era5_site_cells), if probed at its current coordinates.
CREATE VIEW aq.site_era5_cell AS
SELECT i.network, i.site_id, c.cell_lat, c.cell_lon
FROM aq.study_instruments i
JOIN obs.era5_site_cells c USING (network, site_id)
WHERE abs(c.lat - i.lat) < 1e-6 AND abs(c.lon - i.lon) < 1e-6;

-- Daily and weekly means of the normalised series, with the same rules as the
-- observed panels (sql/views/04_panels.sql): a day needs 18 of 24 hours, a week
-- (Monday-Sunday) 5 of 7 valid days. Only hours with both NO2 and weather have a
-- normalised value. One series per run label.
CREATE MATERIALIZED VIEW panel.site_daily_normalised AS
SELECT r.label, r.network, r.site_id,
       (h.measured_at AT TIME ZONE 'UTC')::date AS day,
       count(*) AS hours,
       CASE WHEN count(*) >= 18 THEN avg(h.normalised) END AS no2_normalised,
       CASE WHEN count(*) >= 18 THEN avg(h.observed) END AS no2_observed
FROM model.deweathered_hourly h
JOIN model.deweather_runs r USING (run_id)
GROUP BY 1, 2, 3, 4;
CREATE UNIQUE INDEX ON panel.site_daily_normalised (label, network, site_id, day);

CREATE MATERIALIZED VIEW panel.site_weekly_normalised AS
SELECT label, network, site_id,
       date_trunc('week', day)::date AS week_start,
       count(no2_normalised) AS valid_days,
       CASE WHEN count(no2_normalised) >= 5 THEN avg(no2_normalised) END AS no2_normalised,
       CASE WHEN count(no2_normalised) >= 5 THEN avg(no2_observed) END AS no2_observed
FROM panel.site_daily_normalised
GROUP BY 1, 2, 3, 4;
CREATE UNIQUE INDEX ON panel.site_weekly_normalised (label, network, site_id, week_start);
