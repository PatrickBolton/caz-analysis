"""The all-zone run, stage 2: show the effects stored by scripts/run_zones.py.

Run from the project root (needs the database), only after the stage 1 diagnostics
have been reviewed (DECISIONS.md 2026-12-18):
    uv run --env-file .env python scripts/report_zones.py [--label main]

Effects in ug/m3 (log specification: log units), with 95% placebo intervals and
p-values; flags: F = fragile (rests on one donor site or city), S = level shift in the
pre-period, M = main and plain SCM disagree beyond the 95th percentile seen at the
calibration's control sites (the result depends on the weighting), C = failed the
real-data calibration (plain SCM, year 2 and all weeks; reported, not for conclusions).
Also written to data/processed/zones/results.csv.
"""

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from caz.db import get_engine
from caz.zone_run import CALIBRATION_FAILED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "zones"
RESULTS = text("SELECT * FROM model.zone_results WHERE label = :label")
WINDOWS = ["year1", "year2", "all"]


def cell(row: pd.Series) -> str:
    if row["status"] != "done":
        return "-"
    flags = ("F" if row["fragile"] else "") + ("S" if row["shift_flagged"] else "")
    flags += "M" if row["method_disagrees"] is True else ""
    flags += "C" if (row["specification"], row["window_name"]) in CALIBRATION_FAILED else ""
    return (f"{row['effect']:+.2f} [{row['lower_95']:+.1f}, {row['upper_95']:+.1f}] "
            f"p={row['p_value']:.2f} {flags}").strip()  # fmt: skip


def table(results: pd.DataFrame) -> pd.DataFrame:
    results = results.assign(cell=results.apply(cell, axis=1))
    wide = results.pivot_table(index=["zone_id", "unit", "specification"],
                               columns="window_name", values="cell", aggfunc="first")  # fmt: skip
    return wide.reindex(columns=[w for w in WINDOWS if w in wide.columns]).fillna("-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    with get_engine().connect() as conn:
        results = pd.read_sql(RESULTS, conn, params={"label": args.label})
    if results.empty:
        raise SystemExit(f"no run labelled '{args.label}'; run scripts/run_zones.py first")
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    done = results[results["status"] == "done"]
    pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)
    zones = done[(done["unit"] == "zone") & (done["specification"] == "main")]  # inside
    print("Main estimates (zone average, augmented synthetic control):")
    print(table(zones).droplevel(["unit", "specification"]).to_string())
    inside = done["location"] == "inside"
    print("\nPer monitor (main specification):")
    print(table(done[(done["unit"] != "zone") & inside]).droplevel("specification").to_string())
    for ring, label in (("edge", "edge, within 1 km"), ("outside", "outside, 1-5 km")):
        ring_rows = done[done["location"] == ring]
        if len(ring_rows):
            print(f"\nSpillover monitors ({label}; main specification):")
            print(table(ring_rows).droplevel("specification").to_string())
    print("\nSensitivity (zone average):")
    sens = done[(done["unit"] == "zone") & (done["specification"] != "main")]
    print(table(sens).droplevel("unit").to_string())
    skipped = results[results["status"] != "done"].drop_duplicates(["zone_id", "specification",
                                                                     "unit", "detail"])  # fmt: skip
    if len(skipped):
        print("\nNot estimated:")
        for _, row in skipped.iterrows():
            print(f"  {row['zone_id']} {row['specification']} {row['unit']} "
                  f"{row['window_name'] or ''}: {row['detail']}")  # fmt: skip


if __name__ == "__main__":
    main()
