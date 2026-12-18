"""Pooled fit, stage 2: show the pooled results stored by scripts/pool_zones.py.

Run from the project root (needs the database), only after the stage 1 diagnostics
have been reviewed (DECISIONS.md 2026-12-18):
    uv run --env-file .env python scripts/report_pooling.py [--label main]

Posterior mean [95% interval] and P(< 0), in ug/m3 (log version: log units, about a
proportional change). mu: zone charging commercial vehicles only; mu_cars: zone also
charging private cars; delta: the difference; sigma_tau: how much true effects differ
between cities; tau_new: the effect to expect at a new zone. Also written to
data/processed/pooling/results.csv.
"""

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from caz.db import get_engine
from caz.pooling_run import VERSIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "pooling"
RESULTS = text("""
    SELECT f.version, e.quantity, e.label, e.mean, e.sd, e.lower_95, e.upper_95, e.p_negative
    FROM model.pooled_runs r JOIN model.pooled_fits f USING (run_id)
    JOIN model.pooled_estimates e USING (fit_id)
    WHERE r.label = :label
""")
INPUTS = text("""
    SELECT i.zone_id, i.effect, i.s, i.cars FROM model.pooled_runs r
    JOIN model.pooled_fits f USING (run_id) JOIN model.pooled_inputs i USING (fit_id)
    WHERE r.label = :label AND f.version = 'main'
""")
POOLED = ["mu", "mu_cars", "delta", "sigma_tau", "tau_new", "tau_new_cars"]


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
        raise SystemExit(f"no pooled run labelled '{args.label}'; run scripts/pool_zones.py")
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    results["cell"] = results.apply(cell, axis=1)
    pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)

    main_ = results[results["version"] == "main"].set_index("quantity")
    print("Main version (year 1, main specification, ug/m3):")
    for q in POOLED:
        print(f"  {main_.loc[q, 'label']:40s} {main_.loc[q, 'cell']}")
    print("\nZones: own estimate (s) and shrunken effect:")
    for z in inputs.itertuples():
        shrunk = main_.loc[f"tau[{z.zone_id}]"]
        print(f"  {z.zone_id:11s} {'cars' if z.cars else '    '}  own {z.effect:+.2f} "
              f"(s {z.s:.2f})  shrunken {cell(shrunk)}")  # fmt: skip

    print("\nAll versions:")
    wide = results[results["quantity"].isin(POOLED)].pivot(index="version", columns="quantity",
                                                            values="cell")  # fmt: skip
    wide = wide.reindex(index=[v.name for v in VERSIONS], columns=POOLED)
    print(wide.fillna("-").to_string())


if __name__ == "__main__":
    main()
