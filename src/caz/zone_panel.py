"""A zone's weekly weather-normalised series, set up for the synthetic control.

Design rules (docs/DECISIONS.md 2026-12-15 and 2026-12-17):
- Calendar: Monday weeks from 2016-01-04 to 2025-12-22 (the last full week of 2025).
- Start: the first full week on or after the start date (charging start, or the
  council's decision date for the anticipation check). The week containing the
  start date, if it starts earlier, is in neither period.
- Pre-period: up to 5 years (260 weeks) before the start, not before 2016, at least
  3 years (156 weeks).
- Post windows: year 1 (weeks 0-51), year 2 (52-103, if the data reach it), and
  all post weeks to the end of 2025.
- Treated unit: the average of the zone's inside monitors, in weeks when all of them
  report (other weeks count as missing), so the average never changes make-up
  (2026-12-18: Tyneside's roadside monitors were missing half of 2018). Each monitor is
  first put on a common level (its pre-period mean subtracted, the average of those
  means added back).
- Donors: monitors in the control cities with at least 90% valid weeks in both the
  pre- and post-period and no gap longer than 13 weeks; gaps are filled from the
  other donors' movements (fill_from_other_donors), counted per donor.
"""

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from caz.synth import _missing_runs

FIRST_WEEK = dt.date(2016, 1, 4)
LAST_WEEK = dt.date(2025, 12, 22)
MAX_PRE_WEEKS = 260
MIN_PRE_WEEKS = 156
MIN_DONOR_SHARE = 0.9
MAX_DONOR_GAP = 13  # weeks; longer gaps exclude a donor
GAP_REFERENCE_WEEKS = 8  # valid weeks each side of a gap that set the filled level
YEAR = 52
LABEL = "main"  # deweathering run (model.deweather_runs.label)
COVID_WEEKS = (dt.date(2020, 3, 23), dt.date(2021, 8, 8))  # UK lockdown to Scotland's
# move beyond level 0 (England's last step was 19 July 2021); no real post window overlaps


def calendar() -> pd.DatetimeIndex:
    return pd.date_range(FIRST_WEEK, LAST_WEEK, freq="W-MON")


def first_week_on_or_after(day: dt.date, weeks: pd.DatetimeIndex) -> int:
    """Index of the first week starting on or after `day`."""
    return int(weeks.searchsorted(pd.Timestamp(day)))


def design_weeks(start_date: dt.date, weeks: pd.DatetimeIndex) -> tuple[int, int, int]:
    """(pre_first, pre_end, start) week indices for a start date.

    Pre weeks are pre_first .. pre_end - 1 (all end before the start date); post
    weeks begin at `start`. If the start date is not a Monday, the week containing
    it (pre_end) is in neither period. Raises if the pre-period is under 3 years.
    """
    start = first_week_on_or_after(start_date, weeks)
    pre_end = first_week_on_or_after(start_date - dt.timedelta(days=6), weeks)
    pre_first = max(0, start - MAX_PRE_WEEKS)
    if pre_end - pre_first < MIN_PRE_WEEKS:
        raise ValueError(f"{pre_end - pre_first} pre-period weeks from "
                         f"{weeks[pre_first].date()}, fewer than {MIN_PRE_WEEKS}")  # fmt: skip
    return pre_first, pre_end, start


@dataclass
class ZonePanel:
    zone_id: str
    start_kind: str  # "charging_start" or "decision_date"
    start_date: dt.date
    weeks: pd.DatetimeIndex  # whole calendar
    start: int  # index of the first post week
    pre_first: int  # index of the first pre week
    treated: np.ndarray  # (len(weeks),) average inside series, NaN where no monitor
    monitors: pd.DataFrame  # weeks x inside monitors (normalised NO2)
    donors: pd.DataFrame  # weeks x eligible donors; gaps filled within the design span
    donor_cities: list[str]
    dropped_donors: dict[str, str] = field(default_factory=dict)  # name -> reason
    donor_filled_weeks: pd.Series | None = None  # weeks filled per donor in the design span

    @property
    def span(self) -> slice:
        """The design's weeks: pre-period and all post weeks."""
        return slice(self.pre_first, len(self.weeks))

    @property
    def t0(self) -> int:
        """Number of pre-period weeks."""
        return self.start - self.pre_first

    @property
    def n_post(self) -> int:
        return len(self.weeks) - self.start

    def windows(self) -> dict[str, tuple[int, int]]:
        """Post windows as (first, last) week offsets from the start."""
        out = {"year1": (0, YEAR - 1)}
        if self.n_post >= 2 * YEAR:
            out["year2"] = (YEAR, 2 * YEAR - 1)
        out["all"] = (0, self.n_post - 1)
        return out

    def mask(self, window: tuple[int, int]) -> np.ndarray:
        """Boolean mask over the design span for a post window."""
        m = np.zeros(len(self.weeks) - self.pre_first, dtype=bool)
        m[self.t0 + window[0] : self.t0 + window[1] + 1] = True
        return m

    def design_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(treated (T,), donors (J, T)) over the design span; donors complete."""
        y1 = self.treated[self.span]
        y0 = self.donors.iloc[self.span].to_numpy().T
        return y1, y0


ZONE = text("SELECT charging_start, decision_date FROM ref.zones WHERE zone_id = :zone_id")

WEEKLY = text("""
    SELECT w.network || ' ' || w.site_id AS name, w.week_start, w.no2_normalised
    FROM panel.site_weekly_normalised w
    JOIN (SELECT DISTINCT network, site_id FROM aq.site_areas
          WHERE area_id = :area_id AND location = :location) a USING (network, site_id)
    WHERE w.label = :label
""")

CONTROL_CITIES = text("""
    SELECT DISTINCT network || ' ' || site_id AS name, area_id AS city
    FROM aq.site_areas WHERE area_type = 'control'
""")


def _weekly(engine: Engine, area_id: str, location: str, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    params = {"area_id": area_id, "location": location, "label": LABEL}
    with engine.connect() as conn:
        long = pd.read_sql(WEEKLY, conn, params=params)
    if long.empty:
        return pd.DataFrame(index=weeks)
    wide = long.pivot(index="week_start", columns="name", values="no2_normalised")
    wide.index = pd.to_datetime(wide.index)
    return wide.reindex(weeks).sort_index(axis=1)


def common_level_average(monitors: pd.DataFrame, pre: slice) -> np.ndarray:
    """Mean across monitors after putting each on the monitors' average pre-period level;
    missing in any week where a monitor is missing (no change of make-up)."""
    means = monitors.iloc[pre].mean()
    shifted = monitors - means + means.mean()
    return shifted.mean(axis=1, skipna=False).to_numpy(copy=True)


def covid_mask(weeks: pd.DatetimeIndex) -> np.ndarray:
    """True for weeks within COVID_WEEKS."""
    first, last = (pd.Timestamp(d) for d in COVID_WEEKS)
    return np.asarray((weeks >= first) & (weeks <= last))


def fill_from_other_donors(
    panel: pd.DataFrame, max_gap: int = MAX_DONOR_GAP, reference: int = GAP_REFERENCE_WEEKS
) -> tuple[pd.DataFrame, pd.Series]:
    """Fill gaps of up to `max_gap` weeks in each series from the other series' movements.

    For a gap in series j: fill = m_t + offset, where m_t is the mean across the other
    series of their values minus their own means (their common week-by-week movement)
    and offset is j's mean of (y_j - m) over up to `reference` valid weeks on each
    side of the gap. Keeps seasonality and shared shocks that a straight line would
    flatten. Longer gaps stay missing. Returns (filled panel, weeks filled per series).
    """
    values = panel.to_numpy(dtype=float)
    centred = values - np.nanmean(values, axis=0)
    observed = ~np.isnan(centred)
    total = np.nansum(centred, axis=1)
    count = observed.sum(axis=1)
    out = values.copy()
    filled = {}
    for j, name in enumerate(panel.columns):
        # the others' common movement: leave series j out of the mean
        own = np.where(observed[:, j], centred[:, j], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):  # weeks with no other donor
            others = (total - own) / (count - observed[:, j])
        n_filled = 0
        for start, length in _missing_runs(~observed[:, j]):
            if length > max_gap:
                continue
            before = np.flatnonzero(observed[:start, j])[-reference:]
            after = start + length + np.flatnonzero(observed[start + length :, j])[:reference]
            ref = np.concatenate([before, after])
            gap = slice(start, start + length)
            if len(ref) == 0 or np.isnan(others[gap]).any():
                continue
            offset = np.nanmean(values[ref, j] - others[ref])
            out[gap, j] = others[gap] + offset
            n_filled += length
        filled[name] = n_filled
    return pd.DataFrame(out, index=panel.index, columns=panel.columns), pd.Series(filled)


def eligible_donors(
    controls: pd.DataFrame, pre: slice, post: slice, span: slice
) -> tuple[pd.DataFrame, dict[str, str], pd.Series]:
    """Control monitors with >= 90% valid weeks before and after and no gap longer
    than MAX_DONOR_GAP weeks within `span`; gaps filled (fill_from_other_donors).

    Returns (weeks x donors, reasons for the dropped ones, weeks filled per donor
    within the span).
    """
    dropped = {}
    keep = []
    for name, series in controls.items():
        shares = series.iloc[pre].notna().mean(), series.iloc[post].notna().mean()
        if min(shares) < MIN_DONOR_SHARE:
            dropped[name] = f"valid weeks pre {shares[0]:.0%}, post {shares[1]:.0%}"
        else:
            keep.append(name)
    # fill over the whole calendar (placebos in time use earlier weeks too)
    filled, _ = fill_from_other_donors(controls[keep])
    gappy = filled.iloc[span].isna().any()
    for name in gappy[gappy].index:
        dropped[name] = f"a gap longer than {MAX_DONOR_GAP} weeks"
    donors = filled.loc[:, ~gappy]
    n_filled = controls[donors.columns].iloc[span].isna().sum()
    return donors, dropped, n_filled


def build_panel(
    zone_id: str,
    start_kind: str,
    start_date: dt.date,
    weeks: pd.DatetimeIndex,
    monitors: pd.DataFrame,
    controls: pd.DataFrame,
    cities: pd.Series,
) -> ZonePanel:
    """The design from weekly series (weeks x monitors, weeks x control sites) and
    each control site's city: no database, so the simulation uses exactly this too."""
    try:
        pre_first, pre_end, start = design_weeks(start_date, weeks)
    except ValueError as e:
        raise ValueError(f"{zone_id} ({start_kind} {start_date}): {e}") from e
    if monitors.empty:
        raise ValueError(f"{zone_id}: no inside monitor with a normalised series")
    treated = common_level_average(monitors, slice(pre_first, pre_end))
    if pre_end < start:  # the week containing the start date: in neither period
        treated[pre_end:start] = np.nan
    donors, dropped, n_filled = eligible_donors(
        controls, slice(pre_first, pre_end), slice(start, len(weeks)), slice(pre_first, None)
    )
    return ZonePanel(
        zone_id=zone_id,
        start_kind=start_kind,
        start_date=start_date,
        weeks=weeks,
        start=start,
        pre_first=pre_first,
        treated=treated,
        monitors=monitors,
        donors=donors,
        donor_cities=[cities[name] for name in donors.columns],
        dropped_donors=dropped,
        donor_filled_weeks=n_filled,
    )


def control_series(engine: Engine) -> tuple[pd.DataFrame, pd.Series]:
    """(weeks x control sites, normalised NO2; each site's city)."""
    weeks = calendar()
    with engine.connect() as conn:
        cities = pd.read_sql(CONTROL_CITIES, conn).set_index("name")["city"]
    controls = pd.concat(
        [_weekly(engine, city, "control", weeks) for city in sorted(set(cities))], axis=1
    )
    return controls, cities


def zone_panel(engine: Engine, zone_id: str, start_kind: str = "charging_start") -> ZonePanel:
    """Assemble a zone's design from the database (see module docstring)."""
    if start_kind not in ("charging_start", "decision_date"):
        raise ValueError("start_kind must be charging_start or decision_date")
    with engine.connect() as conn:
        zone = conn.execute(ZONE, {"zone_id": zone_id}).mappings().one()
    weeks = calendar()
    monitors = _weekly(engine, zone_id, "inside", weeks)
    controls, cities = control_series(engine)
    return build_panel(zone_id, start_kind, zone[start_kind], weeks, monitors, controls, cities)
