"""Naive before/after baseline: what a simple analysis would say (DECISIONS.md 2026-12-19).

For each zone, from naive to causal:
  (a) raw before/after: observed NO2, 52 weeks before charging against a post window;
  (b) the same with weather-normalised NO2;
  (c) a simple 2x2 difference-in-differences: (b) minus the same change in the equal-weight
      average of the zone's donor sites;
  (d) the main causal estimate (stored zone run; read by the script, not here).
The treated series, weeks and donors are exactly those of the causal fits
(caz.zone_panel.build_panel), built once from observed and once from normalised NO2.

Intervals are what a naive analysis would quote: a Welch two-sample interval on the
weekly values, which ignores their strong autocorrelation (AR(1) rho about 0.9), so they are
far too narrow. The placebo check (`placebo_rows`) shows this: the same calculations at
control sites, where there was no zone.
"""

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import Engine, text

from caz import zone_panel as zp

BEFORE_WEEKS = zp.YEAR  # the 52 weeks before charging (the start week excluded)
MEASURES = ("observed", "normalised")
STEPS = ("raw", "normalised", "did")  # (a), (b), (c)

WEEKLY_BOTH = text("""
    SELECT w.network || ' ' || w.site_id AS name, w.week_start,
           w.no2_observed AS observed, w.no2_normalised AS normalised
    FROM panel.site_weekly_normalised w
    JOIN (SELECT DISTINCT network, site_id FROM aq.site_areas
          WHERE area_id = :area_id AND location = :location) a USING (network, site_id)
    WHERE w.label = :label
""")


@dataclass
class Change:
    """A before/after difference in means with a naive (Welch) 95% interval."""

    change: float
    lower_95: float
    upper_95: float
    p_value: float
    before_mean: float
    n_before: int
    n_after: int

    @property
    def percent(self) -> float:
        return 100 * self.change / self.before_mean


def welch_change(before: np.ndarray, after: np.ndarray) -> Change:
    """Mean(after) - mean(before), missing values dropped, Welch interval and p-value
    (treats the weeks as independent)."""
    b, a = before[~np.isnan(before)], after[~np.isnan(after)]
    if len(b) < 2 or len(a) < 2:
        raise ValueError(f"too few weeks: {len(b)} before, {len(a)} after")
    vb, va = b.var(ddof=1) / len(b), a.var(ddof=1) / len(a)
    se = np.sqrt(vb + va)
    df = (vb + va) ** 2 / (vb**2 / (len(b) - 1) + va**2 / (len(a) - 1))
    diff = a.mean() - b.mean()
    half = stats.t.ppf(0.975, df) * se
    p = 2 * stats.t.sf(abs(diff) / se, df)
    return Change(diff, diff - half, diff + half, p, b.mean(), len(b), len(a))


def windows(panel: zp.ZonePanel) -> dict[str, tuple[slice, slice]]:
    """(before, after) week slices over the calendar for each post window."""
    _, pre_end, _ = zp.design_weeks(panel.start_date, panel.weeks)
    before = slice(pre_end - BEFORE_WEEKS, pre_end)
    return {name: (before, slice(panel.start + lo, panel.start + hi + 1))
            for name, (lo, hi) in panel.windows().items()}  # fmt: skip


def zone_rows(observed: zp.ZonePanel, normalised: zp.ZonePanel) -> list[dict]:
    """Steps (a)-(c) for each window of one zone."""
    donor_mean = normalised.donors.mean(axis=1).to_numpy()
    series = {"raw": observed.treated, "normalised": normalised.treated,
              "did": normalised.treated - donor_mean}  # fmt: skip
    rows = []
    for window, (before, after) in windows(normalised).items():
        for step, y in series.items():
            c = welch_change(y[before], y[after])
            level = normalised.treated[before] if step == "did" else y[before]
            rows.append({"zone_id": normalised.zone_id, "window_name": window, "step": step,
                         "change": c.change, "lower_95": c.lower_95, "upper_95": c.upper_95,
                         "p_value": c.p_value, "before_mean": float(np.nanmean(level)),
                         "n_before": c.n_before, "n_after": c.n_after})  # fmt: skip
    for row in rows:
        row["percent"] = 100 * row["change"] / row["before_mean"]
    return rows


def placebo_rows(observed: zp.ZonePanel, normalised: zp.ZonePanel,
                 raw_controls: dict[str, pd.DataFrame]) -> list[dict]:  # fmt: skip
    """Steps (a)-(c) at each of the zone's donor sites, at the zone's dates (no zone there).

    Before/after use the site's own unfilled series; the 2x2 comparison is the average of
    the donors in other cities (filled, as for the zones).
    """
    cities = pd.Series(normalised.donor_cities, index=normalised.donors.columns)
    rows = []
    for window, (before, after) in windows(normalised).items():
        for site in normalised.donors.columns:
            others = normalised.donors.loc[:, cities != cities[site]].mean(axis=1).to_numpy()
            own = {m: raw_controls[m][site].to_numpy() for m in MEASURES}
            series = {"raw": own["observed"], "normalised": own["normalised"],
                      "did": own["normalised"] - others}  # fmt: skip
            for step, y in series.items():
                try:
                    c = welch_change(y[before], y[after])
                except ValueError:
                    continue
                rows.append({"zone_id": normalised.zone_id, "site": site,
                             "city": cities[site], "window_name": window, "step": step,
                             "change": c.change, "p_value": c.p_value})  # fmt: skip
    return rows


def weekly_both(engine: Engine, area_id: str, location: str) -> dict[str, pd.DataFrame]:
    """Weeks x sites, observed and normalised NO2 (same instruments, same valid weeks)."""
    weeks = zp.calendar()
    params = {"area_id": area_id, "location": location, "label": zp.LABEL}
    with engine.connect() as conn:
        long = pd.read_sql(WEEKLY_BOTH, conn, params=params)
    out = {}
    for m in MEASURES:
        wide = long.pivot(index="week_start", columns="name", values=m)
        wide.index = pd.to_datetime(wide.index)
        out[m] = wide.reindex(weeks).sort_index(axis=1)
    return out


def panels(
    zone_id: str,
    start_date: dt.date,
    inside: dict[str, pd.DataFrame],
    controls: dict[str, pd.DataFrame],
    cities: pd.Series,
) -> dict[str, zp.ZonePanel]:
    """The zone's design built from observed and from normalised NO2."""
    weeks = zp.calendar()
    return {m: zp.build_panel(zone_id, "charging_start", start_date, weeks, inside[m],
                              controls[m], cities) for m in MEASURES}  # fmt: skip
