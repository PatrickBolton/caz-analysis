"""The all-zone run: every specification for every zone, as tables for the database.

Specifications (DECISIONS.md 2026-12-17 and 2026-12-18):
- main: ridge-augmented synthetic control (the default by the augmentation rule),
  charging start; also per inside monitor for zones with several;
- plain: de-meaned synthetic control without augmentation;
- did: equal weights (difference-in-differences);
- log: main on log NO2 (effects in log units, about a proportional change);
- no_covid: main with the COVID weeks removed from the calendar (so the pre-period
  reaches further back);
- anticipation: main with the start at the council's decision date;
- without_EDNS: Edinburgh without St John's Road, whose level fell for good in 2020.
Spillover (DECISIONS.md 2026-12-18): under the main specification each monitor at the
edge (within 1 km outside the boundary) or outside (1-5 km) is also fitted on its own,
stored with its location; it needs RING_MIN_PRE_SHARE of its pre-period weeks (the
calibration's rule for single sites) and, as every estimate, half of each window.
Windows: year 1, year 2 (if reached), all post weeks. Each fit is one job; jobs share
nothing, so they run in parallel.

Method disagreement (a flag, like the level-shift flag; DECISIONS.md 2026-12-18): each
augmented estimate in ug/m3 is compared with plain SCM on the same panel; it is flagged
when the two differ by more than the 95th percentile seen at the calibration's fake
zones (caz.calibration.method_gap_thresholds), i.e. the result depends on the weighting.

The run is in two stages (DECISIONS.md 2026-12-18): scripts/run_zones.py stores
everything and shows diagnostics only; scripts/report_zones.py shows the effects.
"""

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from sqlalchemy import Engine, text

from caz import inference as inf
from caz import zone_panel as zp
from caz.synth import demean, fit_demeaned
from caz.zone_effects import DEFAULT_METHOD, NoEstimateError, estimate

EDINBURGH_STEP_MONITOR = "AURN EDNS"
RINGS = ("edge", "outside")
RING_MIN_PRE_SHARE = 0.75  # as caz.calibration.TREATED_MIN_PRE_SHARE for single sites


@dataclass(frozen=True)
class Specification:
    name: str
    method: str = DEFAULT_METHOD
    start_kind: str = "charging_start"
    log: bool = False
    drop_covid: bool = False
    zones: tuple[str, ...] | None = None  # None: every zone
    drop_monitors: tuple[str, ...] = ()
    per_monitor: bool = False


# (specification, window) pairs that failed the real-data calibration (coverage of zero
# below 0.92; DECISIONS.md 2026-12-18): reported, flagged, not used for conclusions
CALIBRATION_FAILED = {("plain", "year2"), ("plain", "all")}

SPECIFICATIONS = (
    Specification("main", per_monitor=True),
    Specification("plain", method="scm"),
    Specification("did", method="did"),
    Specification("log", log=True),
    Specification("no_covid", drop_covid=True),
    Specification("anticipation", start_kind="decision_date"),
    Specification("without_EDNS", zones=("edinburgh",), drop_monitors=(EDINBURGH_STEP_MONITOR,)),
)


@dataclass
class ZoneInput:
    zone_id: str
    charging_start: dt.date
    decision_date: dt.date
    monitors: pd.DataFrame  # weeks x inside monitors, normalised NO2
    rings: dict[str, pd.DataFrame] = field(default_factory=dict)  # edge / outside monitors


@dataclass
class Job:
    zone: ZoneInput
    spec: Specification
    unit: str  # "zone" or a monitor name
    location: str = "inside"  # "inside", "edge" or "outside"


@dataclass
class FitResult:
    fit: dict
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    weeks: pd.DataFrame = field(default_factory=pd.DataFrame)
    estimates: list[dict] = field(default_factory=list)
    placebos: list[pd.DataFrame] = field(default_factory=list)  # one per estimate


def jobs(zones: list[ZoneInput], specs: tuple[Specification, ...] = SPECIFICATIONS) -> list[Job]:
    """Every (zone, specification, unit) to fit."""
    out = []
    for zone in zones:
        for spec in specs:
            if spec.zones is not None and zone.zone_id not in spec.zones:
                continue
            out.append(Job(zone, spec, "zone"))
            if spec.per_monitor and zone.monitors.shape[1] > 1:
                out += [Job(zone, spec, name) for name in zone.monitors.columns]
            if spec.per_monitor:  # spillover: every edge and outside monitor on its own
                out += [Job(zone, spec, name, ring) for ring in RINGS
                        for name in zone.rings.get(ring, pd.DataFrame()).columns]  # fmt: skip
    return out


def _inputs(job: Job, controls: pd.DataFrame) -> tuple:
    """(weeks, monitors, controls) for the job's specification."""
    if job.location == "inside":
        monitors = job.zone.monitors
    else:
        monitors = job.zone.rings[job.location]
    if job.unit != "zone":
        monitors = monitors[[job.unit]]
    monitors = monitors.drop(columns=list(job.spec.drop_monitors), errors="ignore")
    weeks = monitors.index
    if job.spec.drop_covid:
        keep = ~zp.covid_mask(weeks)
        weeks, monitors, controls = weeks[keep], monitors[keep], controls[keep]
    if job.spec.log:
        monitors, controls = np.log(monitors), np.log(controls)
    return weeks, monitors, controls


def fit_job(
    job: Job,
    controls: pd.DataFrame,
    cities: pd.Series,
    method_gap: dict[str, float] | None = None,
) -> FitResult:
    """Build the panel, estimate every window, and return plain tables.

    method_gap: per-window thresholds for the method-disagreement flag (None: the plain
    comparison is stored but nothing is flagged)."""
    spec = job.spec
    start_date = getattr(job.zone, spec.start_kind)
    fit_row = {
        "zone_id": job.zone.zone_id, "unit": job.unit, "location": job.location,
        "specification": spec.name, "method": spec.method, "start_kind": spec.start_kind,
        "start_date": start_date,
    }  # fmt: skip
    weeks, monitors, ctrl = _inputs(job, controls)
    try:
        panel = zp.build_panel(job.zone.zone_id, spec.start_kind, start_date, weeks, monitors,
                               ctrl, cities)  # fmt: skip
    except ValueError as e:
        return FitResult(fit_row | {"status": "skipped", "detail": str(e)})
    if job.location != "inside":
        y1, _ = panel.design_arrays()
        share = float(np.mean(~np.isnan(y1[: panel.t0])))
        if share < RING_MIN_PRE_SHARE:
            detail = f"{share:.0%} of the pre-period weeks, fewer than {RING_MIN_PRE_SHARE:.0%}"
            return FitResult(fit_row | {"status": "skipped", "detail": detail})
    result = FitResult(fit_row)
    first = None
    compare = spec.method == "augmented" and not spec.log  # thresholds are in ug/m3
    if compare:
        y1, y0 = panel.design_arrays()
        plain = fit_demeaned(y1, y0, panel.t0, "scm")
    for window in panel.windows():
        row = {"window_name": window}
        try:
            est = estimate(panel, window, spec.method, dependence=True)
        except NoEstimateError as e:
            result.estimates.append(row | {"status": "skipped", "detail": str(e)})
            result.placebos.append(pd.DataFrame())
            continue
        first = first or est
        inf_, dep = est.inference, est.dependence
        mask = panel.mask(panel.windows()[window])
        y1, _ = panel.design_arrays()
        result.estimates.append(row | {
            "status": "done", "n_weeks": int((~np.isnan(y1[mask])).sum()),
            "effect": inf_.effect, "lower_95": inf_.lower, "upper_95": inf_.upper,
            "p_value": inf_.p, "n_placebos": inf_.n_placebos,
            "loo_site_min": _min(dep.loo_site), "loo_site_max": _max(dep.loo_site),
            "loo_city_min": _min(dep.loo_city), "loo_city_max": _max(dep.loo_city),
            "most_influential": dep.most_influential, "max_shift": dep.max_shift,
            "fragile": bool(dep.fragile),
        } | (_method_gap(inf_.effect, plain.effect(mask), window, method_gap)
             if compare else {}))  # fmt: skip
        result.placebos.append(pd.DataFrame(
            [{"kind": p.kind, "label": p.label, "effect": p.effect, "rmspe_pre": p.rmspe_pre,
              "pre_shift": None if np.isnan(p.pre_shift) else p.pre_shift} for p in est.placebos]
        ))  # fmt: skip
    if first is None:
        result.fit |= {"status": "skipped", "detail": "no window with enough treated data"}
        return result
    result.fit |= _fit_summary(panel, first)
    result.weights = pd.DataFrame({
        "donor": panel.donors.columns, "city": panel.donor_cities,
        "weight": first.fit.weights,
        "weeks_filled": panel.donor_filled_weeks.reindex(panel.donors.columns).fillna(0)
        .astype(int).to_numpy(),
    })  # fmt: skip
    result.weeks = _weekly_series(panel, first)
    return result


def _method_gap(
    effect: float, plain: float, window: str, thresholds: dict[str, float] | None
) -> dict:
    """The plain-SCM comparison of one augmented estimate, and its flag."""
    gap = effect - plain
    limit = None if thresholds is None else thresholds.get(window)
    return {"plain_effect": plain, "method_gap": gap, "method_gap_threshold": limit,
            "method_disagrees": None if limit is None else bool(abs(gap) > limit)}  # fmt: skip


def _min(d: dict) -> float | None:
    return min(d.values()) if d else None


def _max(d: dict) -> float | None:
    return max(d.values()) if d else None


def _fit_summary(panel: zp.ZonePanel, est) -> dict:
    w = est.fit.weights
    top = int(np.argmax(np.abs(w)))
    shift = est.level_shift
    span_weeks = panel.weeks[panel.span]
    return {
        "status": "done", "detail": None,
        "pre_first_week": panel.weeks[panel.pre_first].date(),
        "first_post_week": panel.weeks[panel.start].date(),
        "n_pre_weeks": panel.t0, "n_post_weeks": panel.n_post,
        "n_monitors": panel.monitors.shape[1], "n_donors": len(w),
        "n_donor_cities": len(set(panel.donor_cities)),
        "donor_weeks_filled": int(panel.donor_filled_weeks.sum()),
        "lambda": est.fit.lam, "rmspe_pre": est.fit.rmspe_pre,
        "j_eff": est.dependence.j_eff if est.dependence else float(1 / np.sum(w**2)),
        "max_weight": float(w[top]),
        "max_weight_donor": panel.donors.columns[top],
        "shift_size": shift.size, "shift_week": span_weeks[shift.at].date(),
        "shift_threshold": shift.threshold, "shift_flagged": bool(shift.flagged),
    }  # fmt: skip


def _weekly_series(panel: zp.ZonePanel, est) -> pd.DataFrame:
    """Treated series, synthetic control (on the treated pre-period level) and gap."""
    y1, y0 = panel.design_arrays()
    synthetic = np.nanmean(y1[: panel.t0]) + est.fit.weights @ demean(y0, panel.t0)
    return pd.DataFrame({
        "week_start": panel.weeks[panel.span].date, "treated": y1, "synthetic": synthetic,
        "gap": est.fit.gap,
    })  # fmt: skip


# ---- validation before writing -------------------------------------------------------

_finite = pa.Check(lambda s: np.isfinite(s.dropna()).all(), error="not finite")

FIT_SCHEMA = pa.DataFrameSchema({
    "zone_id": pa.Column(str), "unit": pa.Column(str), "specification": pa.Column(str),
    "status": pa.Column(str, pa.Check.isin(["done", "skipped"])),
    "method": pa.Column(str, pa.Check.isin(["scm", "did", "augmented"])),
    "rmspe_pre": pa.Column(float, [pa.Check.gt(0), _finite], nullable=True),
    "j_eff": pa.Column(float, pa.Check.gt(0), nullable=True),
    "n_pre_weeks": pa.Column(float, pa.Check.ge(zp.MIN_PRE_WEEKS), nullable=True),
})  # fmt: skip
FIT_NUMBERS = ["rmspe_pre", "j_eff", "n_pre_weeks"]
ESTIMATE_NUMBERS = ["effect", "lower_95", "upper_95", "p_value"]

ESTIMATE_SCHEMA = pa.DataFrameSchema({
    "window_name": pa.Column(str, pa.Check.isin(["year1", "year2", "all"])),
    "status": pa.Column(str, pa.Check.isin(["done", "skipped"])),
    "effect": pa.Column(float, _finite, nullable=True),
    "lower_95": pa.Column(float, nullable=True),  # infinite if too few placebos
    "upper_95": pa.Column(float, nullable=True),
    "p_value": pa.Column(float, pa.Check.in_range(0, 1, include_min=False), nullable=True),
}, checks=pa.Check(lambda d: ((d["lower_95"] <= d["effect"]) & (d["effect"] <= d["upper_95"]))
                   | d["effect"].isna(), error="effect outside its interval"))  # fmt: skip

WEIGHTS_SCHEMA = pa.DataFrameSchema({
    "donor": pa.Column(str, unique=True), "city": pa.Column(str),
    "weight": pa.Column(float, _finite), "weeks_filled": pa.Column(int, pa.Check.ge(0)),
}, checks=pa.Check(lambda d: abs(d["weight"].sum() - 1) < 1e-6,
                   error="weights sum to 1"))  # fmt: skip


def validate(result: FitResult) -> None:
    """pandera checks on one fit's tables (raises SchemaError)."""
    fit = pd.DataFrame([result.fit]).reindex(columns=[*FIT_SCHEMA.columns])
    FIT_SCHEMA.validate(fit.astype({c: float for c in FIT_NUMBERS}))
    if result.estimates:
        estimates = pd.DataFrame(result.estimates).reindex(columns=[*ESTIMATE_SCHEMA.columns])
        ESTIMATE_SCHEMA.validate(estimates.astype({c: float for c in ESTIMATE_NUMBERS}))
    if not result.weights.empty:
        WEIGHTS_SCHEMA.validate(result.weights)


# ---- storage ---------------------------------------------------------------------------

DELETE_RUN = text("DELETE FROM model.zone_runs WHERE label = :label")
INSERT_RUN = text("""INSERT INTO model.zone_runs (label, settings, git_commit)
                     VALUES (:label, CAST(:settings AS jsonb), :git_commit) RETURNING run_id""")


def _insert(conn, table: str, rows: list[dict], returning: str | None = None) -> list:
    """Insert rows (dicts with the same keys); NaN stored as NULL."""
    if not rows:
        return []
    columns = list(rows[0])
    sql = (f"INSERT INTO model.{table} ({', '.join(columns)}) "
           f"VALUES ({', '.join(':' + c for c in columns)})")  # fmt: skip
    clean = [{k: _sql_value(v) for k, v in row.items()} for row in rows]
    if returning:
        return [conn.execute(text(sql + f" RETURNING {returning}"), r).scalar_one() for r in clean]
    conn.execute(text(sql), clean)
    return []


def _sql_value(v):
    if isinstance(v, float | np.floating) and np.isnan(v):
        return None
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer | np.bool_):
        return v.item()
    return v


def settings(method_gap: dict[str, float] | None = None) -> dict:
    """What the run used, stored with it."""
    return {
        "specifications": [s.__dict__ for s in SPECIFICATIONS],
        "default_method": DEFAULT_METHOD, "alpha": inf.ALPHA,
        "time_placebo_step": inf.TIME_PLACEBO_STEP, "max_pre_weeks": zp.MAX_PRE_WEEKS,
        "min_pre_weeks": zp.MIN_PRE_WEEKS, "min_donor_share": zp.MIN_DONOR_SHARE,
        "max_donor_gap": zp.MAX_DONOR_GAP, "deweather_label": zp.LABEL,
        "fragile_shift": inf.FRAGILE_SHIFT, "fragile_j_eff": inf.FRAGILE_J_EFF,
        "shift_quantile": inf.SHIFT_QUANTILE, "covid_weeks": [str(d) for d in zp.COVID_WEEKS],
        "time_placebos": "fake windows overlapping covid_weeks left out",
        "treated_average": "weeks when all inside monitors report",
        "fragile_augmented": "leave-one-out shift only; j_eff from the plain SCM weights",
        "calibration_failed": sorted(CALIBRATION_FAILED),
        "rings": list(RINGS), "ring_min_pre_share": RING_MIN_PRE_SHARE,
        "method_gap_thresholds": method_gap,
        "method_gap": "augmented vs plain SCM on the same panel; flag above the 95th "
                      "percentile of |difference| at the calibration's fake zones",
    }  # fmt: skip


def store_run(
    engine: Engine,
    label: str,
    results: list[FitResult],
    git_commit: str | None,
    method_gap: dict[str, float] | None = None,
) -> int:
    """Validate and store a run in one transaction, replacing any earlier run of `label`."""
    for result in results:
        validate(result)
    with engine.begin() as conn:
        conn.execute(DELETE_RUN, {"label": label})
        stored = json.dumps(settings(method_gap), default=str)
        run_id = conn.execute(INSERT_RUN, {"label": label, "git_commit": git_commit,
                                           "settings": stored}).scalar_one()  # fmt: skip
        for result in results:
            [fit_id] = _insert(conn, "zone_fits", [result.fit | {"run_id": run_id}], "fit_id")
            _insert(
                conn,
                "zone_fit_weights",
                [r | {"fit_id": fit_id} for r in result.weights.to_dict("records")],
            )
            _insert(
                conn,
                "zone_fit_weeks",
                [r | {"fit_id": fit_id} for r in result.weeks.to_dict("records")],
            )
            for row, placebos in zip(result.estimates, result.placebos, strict=True):
                [est_id] = _insert(conn, "zone_estimates", [row | {"fit_id": fit_id}],
                                   "estimate_id")  # fmt: skip
                _insert(
                    conn,
                    "zone_placebos",
                    [r | {"estimate_id": est_id} for r in placebos.to_dict("records")],
                )
    return run_id


# ---- reading inputs ----------------------------------------------------------------------

TABLES_SQL = Path(__file__).resolve().parents[2] / "sql" / "schema" / "05_zone_estimates.sql"


def ensure_tables(engine: Engine) -> None:
    """Create the result tables if missing (also done by every database build)."""
    with engine.begin() as conn:
        conn.connection.cursor().execute(TABLES_SQL.read_text())


ZONES = text("""SELECT zone_id, charging_start, decision_date FROM ref.zones
                ORDER BY charging_start""")


def zone_inputs(engine: Engine) -> list[ZoneInput]:
    """Every zone with at least one inside monitor with a normalised series."""
    weeks = zp.calendar()
    with engine.connect() as conn:
        zones = conn.execute(ZONES).mappings().all()
    out = []
    for z in zones:
        monitors = zp._weekly(engine, z["zone_id"], "inside", weeks)
        if monitors.shape[1] > 0:
            rings = {ring: zp._weekly(engine, z["zone_id"], ring, weeks) for ring in RINGS}
            out.append(ZoneInput(z["zone_id"], z["charging_start"], z["decision_date"], monitors,
                                 rings))  # fmt: skip
    return out
