"""The all-zone run, stage 1: fit and store every zone and specification; show
diagnostics only (no effects).

Run from the project root (needs the database; about 10 minutes):
    caffeinate -i uv run --env-file .env python scripts/run_zones.py

Stores the run under a label (default "main"; rerunning replaces it) in the model.zone_*
tables, and prints what can be judged without seeing any effect: pre-period fit,
donors and weights, level-shift flags, placebos, fragility. Review these, record any
last design decision, then see the effects with scripts/report_zones.py (stage 2;
DECISIONS.md 2026-12-18). Diagnostics also go to data/processed/zones/diagnostics.csv.

Needs the calibration results (scripts/calibrate_placebos.py) for the thresholds of the
method-disagreement flag.
"""

import argparse
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from caz import calibration as cal
from caz import zone_run as zr
from caz.db import get_engine
from caz.zone_panel import control_series

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "zones"
CALIBRATION = ROOT / "data" / "processed" / "calibration" / "results.csv"
FIT_COLUMNS = [
    "zone_id", "unit", "location", "specification", "status", "n_pre_weeks", "n_post_weeks",
    "n_monitors",
    "n_donors", "n_donor_cities", "donor_weeks_filled", "rmspe_pre", "lambda", "j_eff",
    "max_weight", "max_weight_donor", "shift_flagged", "shift_size", "shift_week",
    "shift_threshold", "detail",
]  # fmt: skip

_shared: tuple | None = None


def _init(controls: pd.DataFrame, cities: pd.Series, method_gap: dict[str, float]) -> None:
    global _shared
    _shared = (controls, cities, method_gap)


def _fit(job: zr.Job) -> zr.FitResult:
    return zr.fit_job(job, *_shared)


def git_commit() -> str | None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         text=True).strip()  # fmt: skip
        dirty = subprocess.check_output(["git", "status", "--porcelain", "src", "sql"], cwd=ROOT,
                                        text=True).strip()  # fmt: skip
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def diagnostics(results: list[zr.FitResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per fit, and per fit and window, the quantities that reveal no effect."""
    fits = pd.DataFrame([r.fit for r in results]).reindex(columns=FIT_COLUMNS)
    windows = pd.DataFrame([
        {"zone_id": r.fit["zone_id"], "unit": r.fit["unit"], "location": r.fit["location"],
         "specification": r.fit["specification"], "window": e["window_name"],
         "status": e["status"], "n_weeks": e.get("n_weeks"), "n_placebos": e.get("n_placebos"),
         "fragile": e.get("fragile"), "most_influential": e.get("most_influential"),
         "method_disagrees": e.get("method_disagrees"),
         "detail": e.get("detail")}
        for r in results for e in r.estimates
    ])  # fmt: skip
    return fits, windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    if not CALIBRATION.exists():
        raise SystemExit(f"{CALIBRATION} missing: run scripts/calibrate_placebos.py first")
    method_gap = cal.method_gap_thresholds(pd.read_csv(CALIBRATION))
    print("Method-disagreement thresholds (ug/m3): "
          + ", ".join(f"{w} {v:.2f}" for w, v in method_gap.items()))  # fmt: skip
    engine = get_engine()
    zr.ensure_tables(engine)
    zones = zr.zone_inputs(engine)
    controls, cities = control_series(engine)
    jobs = zr.jobs(zones)
    print(f"{len(zones)} zones, {len(jobs)} fits", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(initializer=_init, initargs=(controls, cities, method_gap)) as pool:
        futures = {pool.submit(_fit, job): job for job in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            results.append(future.result())
            print(f"  [{k}/{len(jobs)}] {job.zone.zone_id} {job.spec.name} {job.unit} "
                  f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    order = {(j.zone.zone_id, j.spec.name, j.unit): i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order[(r.fit["zone_id"], r.fit["specification"], r.fit["unit"])])
    run_id = zr.store_run(engine, args.label, results, git_commit(), method_gap)
    print(f"stored as run {run_id} (label '{args.label}')\n")

    fits, windows = diagnostics(results)
    OUT.mkdir(parents=True, exist_ok=True)
    fits.to_csv(OUT / "diagnostics.csv", index=False)
    windows.to_csv(OUT / "diagnostics_windows.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    show = fits.drop(columns=["detail", "shift_threshold"]).round(2)
    print("Fits (no effects shown):")
    print(show.to_string(index=False))
    skipped = fits[fits["status"] == "skipped"]
    if len(skipped):
        print("\nSkipped:")
        for _, row in skipped.iterrows():
            print(f"  {row['zone_id']} {row['specification']} {row['unit']}: {row['detail']}")
    print("\nWindows (no effects shown):")
    print(windows.drop(columns=["detail"]).to_string(index=False))
    print("\nNext: review these, then `uv run --env-file .env python scripts/report_zones.py`.")


if __name__ == "__main__":
    main()
