"""Spillover fit, stage 2: show the pooled spillover results stored by
scripts/spillover_fit.py.

Run from the project root (needs the database), only after the stage 1 diagnostics
have been reviewed (DECISIONS.md 2026-12-18):
    uv run --env-file .env python scripts/report_spillover.py [--label main]

Posterior mean [95% interval], P(< 0) and P(> 0), in ug/m3. Reading fixed in advance:
displacement of traffic would make edge - inside positive; a city-wide benefit would
make the edge and outside means negative too. Also written to
data/processed/spillover/results.csv.
"""

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from caz.db import get_engine
from caz.spillover_run import VERSIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "spillover"
RESULTS = text("""
    SELECT f.version, e.quantity, e.label, e.mean, e.sd, e.lower_95, e.upper_95,
           e.p_negative, e.p_positive
    FROM model.spillover_runs r JOIN model.spillover_fits f USING (run_id)
    JOIN model.spillover_estimates e USING (fit_id) WHERE r.label = :label
""")
INPUTS = text("""
    SELECT i.zone_id, i.monitor, i.ring, i.effect, i.s, i.site_class, i.distance_m
    FROM model.spillover_runs r JOIN model.spillover_fits f USING (run_id)
    JOIN model.spillover_inputs i USING (fit_id)
    WHERE r.label = :label AND f.version = 'main'
""")
POOLED = ["mu_inside", "mu_edge", "mu_outside", "edge_minus_inside", "outside_minus_inside",
          "sigma_zone", "sigma_monitor"]  # fmt: skip
RING_ORDER = {"inside": 0, "edge": 1, "outside": 2}


def cell(row: pd.Series) -> str:
    return (f"{row['mean']:+.2f} [{row['lower_95']:+.2f}, {row['upper_95']:+.2f}] "
            f"P<0 {row['p_negative']:.2f}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    with get_engine().connect() as conn:
        results = pd.read_sql(RESULTS, conn, params={"label": args.label})
        inputs = pd.read_sql(INPUTS, conn, params={"label": args.label})
    if results.empty:
        raise SystemExit(f"no spillover run labelled '{args.label}'; run spillover_fit.py")
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)

    main_ = results[results["version"] == "main"].set_index("quantity")
    print("Main version (year 1, per-monitor main estimates, same-city correlation 0.1):")
    for q in POOLED:
        row = main_.loc[q]
        extra = f"  P>0 {row['p_positive']:.2f}" if "minus" in q else ""
        print(f"  {row['label']:38s} {cell(row)}{extra}")

    print("\nMonitors: own estimate (s) and shrunken effect:")
    inputs = inputs.assign(order=inputs["ring"].map(RING_ORDER))
    for m in inputs.sort_values(["zone_id", "order", "distance_m"]).itertuples():
        shrunk = main_.loc[f"tau[{m.monitor}]"]
        print(f"  {m.zone_id:10s} {m.ring:7s} {m.monitor:10s} {m.site_class or '':10s} "
              f"{m.distance_m if pd.notna(m.distance_m) else '':>5} m  own {m.effect:+.2f} "
              f"(s {m.s:.2f})  shrunken {cell(shrunk)}")  # fmt: skip

    print("\nAll versions:")
    results["cell"] = results.apply(cell, axis=1)
    pooled = results[results["quantity"].isin(POOLED[:5])]
    wide = pooled.pivot(index="version", columns="quantity", values="cell")
    print(wide.reindex(index=[v.name for v in VERSIONS], columns=POOLED[:5]).to_string())


if __name__ == "__main__":
    main()
