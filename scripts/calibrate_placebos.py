"""Real-data calibration of the zone design (step C), and the augmentation rule.

Run from the project root (needs the database):
    caffeinate -i uv run --env-file .env python scripts/calibrate_placebos.py

1. Augmentation rule (pre-period fits only, no effects): each zone's average inside
   series against its placebo sites; augmentation becomes the default if more than a
   third of the zones fit worse than the placebos' 90th percentile. Per-monitor fits
   are printed as detail.
2. Calibration: each control site with 75% valid pre-period weeks plays a zone that
   did nothing, at each real zone's start date, with donors from the other control
   cities. Coverage of zero must be at least 92% and the p-values roughly uniform
   (DECISIONS.md 2026-12-17). Run with the default method, and also with augmentation
   if the rule chose it.

Results: data/processed/calibration/{prefit,results,summary}.csv.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from caz import calibration as cal
from caz.db import get_engine
from caz.zone_panel import build_panel, calendar, control_series, design_weeks, zone_panel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "calibration"
ZONES = "SELECT zone_id FROM ref.zones ORDER BY charging_start"

_data: tuple | None = None


def _calibrate(task: tuple[str, object, str]) -> list[dict]:
    global _data
    if _data is None:
        _data = (*control_series(get_engine()), calendar())
    controls, cities, weeks = _data
    site, start_date, method = task
    return cal.calibrate_one(site, start_date, controls, cities, weeks, method)


def zone_panels(engine) -> list:
    panels = []
    with engine.connect() as conn:
        zone_ids = pd.read_sql(ZONES, conn)["zone_id"]
    for zone_id in zone_ids:
        try:
            panels.append(zone_panel(engine, zone_id))
        except ValueError as e:
            print(f"  skipped: {e}")
    return panels


def prefit(panels: list, controls: pd.DataFrame, cities: pd.Series) -> pd.DataFrame:
    rows = []
    for panel in panels:
        rows.append(cal.pre_fit_check(panel) | {"unit": "zone average"})
        if panel.monitors.shape[1] > 1:
            for name in panel.monitors.columns:
                single = build_panel(f"{panel.zone_id} {name}", "charging_start",
                                     panel.start_date, panel.weeks, panel.monitors[[name]],
                                     controls, cities)  # fmt: skip
                rows.append(cal.pre_fit_check(single) | {"unit": "monitor"})
    return pd.DataFrame(rows)


def main() -> None:
    engine = get_engine()
    controls, cities = control_series(engine)
    weeks = calendar()
    panels = zone_panels(engine)
    print(f"{len(panels)} zones, {controls.shape[1]} control sites\n")

    print("1. Augmentation rule (pre-period fit only)")
    checks = prefit(panels, controls, cities)
    pd.set_option("display.width", 200)
    print(checks.round(3).to_string(index=False))
    zones = checks[checks["unit"] == "zone average"]
    augment = cal.augmentation_needed(zones)
    print(f"\n{int(zones['poor_fit'].sum())} of {len(zones)} zones fit worse than the placebos' "
          f"90th percentile (rule: more than a third) -> augmentation "
          f"{'becomes the default' if augment else 'stays a sensitivity check'}\n")  # fmt: skip

    # one date per design: zones whose dates fall in the same week share a design
    by_week = {design_weeks(p.start_date, weeks)[2]: p.start_date for p in panels}
    starts = sorted(by_week.values())
    pairs = cal.fake_zones(controls, starts, weeks)
    methods = ["scm", "augmented"] if augment else ["scm"]
    tasks = [(site, start, method) for method in methods for site, start in pairs]
    print(f"2. Calibration: {len(pairs)} fake zones ({len(starts)} start dates) x {methods}",
          flush=True)  # fmt: skip
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        results = pd.DataFrame([r for rows in pool.map(_calibrate, tasks) for r in rows])
    print(f"done in {time.time() - t0:.0f} s\n")
    summary = cal.summarise(results)
    OUT.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT / "prefit.csv", index=False)
    results.to_csv(OUT / "results.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.drop(columns="p_deciles").round(3).to_string(index=False))
    print("\np-value deciles (share in 0-0.1, ..., 0.9-1; uniform = 0.10 each):")
    for _, row in summary.iterrows():
        print(f"  {row['method']:9} {row['window']:5}  {row['p_deciles']}")
    print(f"\nPass/fail: coverage of zero >= {cal.MIN_COVERAGE}")
    for _, row in summary.iterrows():
        status = "ok" if row["coverage"] >= cal.MIN_COVERAGE else "FAIL"
        print(
            f"  {row['method']:9} {row['window']:5}  {row['coverage']:.3f} "
            f"(site bootstrap {row['coverage_low']:.3f}-{row['coverage_high']:.3f}): {status}"
        )


if __name__ == "__main__":
    main()
