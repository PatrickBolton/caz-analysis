"""Spillover fit, stage 2: show the pooled spillover results stored by
scripts/spillover_fit.py.

Run from the project root (needs the database), only after the stage 1 diagnostics
have been reviewed (DECISIONS.md 2026-12-18):
    uv run --env-file .env python scripts/report_spillover.py [--model rings] [--label main]

--model site_class: roadside against background (DECISIONS.md 2026-12-19). Reading fixed in
advance: if zones work by cutting traffic, roadside falls more, so not roadside minus
roadside (beta) is positive; beta near zero with all rings negative points to a city-wide or
non-traffic change. The ring means are then roadside means.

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
from caz.spillover_run import MODELS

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
SITE_POOLED = ["background_minus_roadside", *POOLED]
RING_ORDER = {"inside": 0, "edge": 1, "outside": 2}


def cell(row: pd.Series) -> str:
    return (f"{row['mean']:+.2f} [{row['lower_95']:+.2f}, {row['upper_95']:+.2f}] "
            f"P<0 {row['p_negative']:.2f}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(MODELS), default="rings")
    parser.add_argument("--label", help="default: main (rings) or site_class")
    args = parser.parse_args()
    args.label = args.label or ("main" if args.model == "rings" else args.model)
    with get_engine().connect() as conn:
        results = pd.read_sql(RESULTS, conn, params={"label": args.label})
        inputs = pd.read_sql(INPUTS, conn, params={"label": args.label})
    if results.empty:
        raise SystemExit(f"no spillover run labelled '{args.label}'; run spillover_fit.py")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "results.csv" if args.model == "rings" else f"results_{args.model}.csv"
    results.to_csv(OUT / name, index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)

    if args.model == "site_class":
        site_report(results, inputs)
        return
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
    print(wide.reindex(index=[v.name for v in MODELS["rings"]], columns=POOLED[:5]).to_string())


def site_report(results: pd.DataFrame, inputs: pd.DataFrame) -> None:
    """Roadside against background: beta, the roadside ring means, the within-zone inside
    comparison (own estimates) and all versions."""
    main_ = results[results["version"] == "main"].set_index("quantity")
    print("Main version (year 1, µg/m³; ring means are roadside means):")
    for q in SITE_POOLED:
        row = main_.loc[q]
        extra = f"  P>0 {row['p_positive']:.2f}" if q in SITE_POOLED[:1] + SITE_POOLED[4:6] else ""
        print(f"  {row['label']:38s} {cell(row)}{extra}")

    print("\nInside monitors in zones with both types (own estimates, year 1):")
    inside = inputs[inputs["ring"] == "inside"]
    for zone, g in inside.groupby("zone_id"):
        if g["site_class"].nunique() < 2:
            continue
        parts = "; ".join(f"{m.monitor} {m.site_class} {m.effect:+.2f} (s {m.s:.2f})"
                          for m in g.itertuples())  # fmt: skip
        road = g.loc[g["site_class"] == "roadside", "effect"].mean()
        other = g.loc[g["site_class"] != "roadside", "effect"].mean()
        print(f"  {zone:10s} {parts}; background - roadside {other - road:+.2f}")

    print("\nAll versions (percent: % of each monitor's pre-period level):")
    results["cell"] = results.apply(cell, axis=1)
    cols = SITE_POOLED[:1] + SITE_POOLED[1:2] + SITE_POOLED[4:6]
    wide = results[results["quantity"].isin(cols)].pivot(index="version", columns="quantity",
                                                          values="cell")  # fmt: skip
    print(wide.reindex(index=[v.name for v in MODELS["site_class"]], columns=cols).to_string())


if __name__ == "__main__":
    main()
