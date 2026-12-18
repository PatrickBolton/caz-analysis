"""Spillover fit, stage 1: fit and store the main version and every sensitivity; show the
monitors that enter and the sampler diagnostics only (no pooled spillover result).

Run from the project root (needs the database and a stored zone run; ~1 minute):
    uv run --env-file .env python scripts/spillover_fit.py [--label main] [--zone-label main]

Review the diagnostics, then see the results with scripts/report_spillover.py (stage 2;
DECISIONS.md 2026-12-18). Diagnostics also go to data/processed/spillover/diagnostics.csv.
"""

import argparse
import logging
import subprocess
import time
from pathlib import Path

import pandas as pd

from caz import spillover_run as sr
from caz.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "spillover"


def git_commit() -> str | None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         text=True).strip()  # fmt: skip
        dirty = subprocess.check_output(["git", "status", "--porcelain", "src", "sql"], cwd=ROOT,
                                        text=True).strip()  # fmt: skip
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    parser.add_argument("--zone-label", default="main", help="the zone run to pool")
    args = parser.parse_args()
    logging.getLogger("pymc").setLevel(logging.ERROR)
    engine = get_engine()
    sr.ensure_tables(engine)
    results, inputs, t0 = [], {}, time.time()
    for version in sr.VERSIONS:
        inputs[version.name] = sr.version_inputs(engine, version, args.zone_label)
        results.append(sr.fit_version(inputs[version.name], version))
        print(f"  {version.name}: {len(inputs[version.name])} monitors "
              f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    run_id = sr.store_run(engine, args.label, args.zone_label, results, git_commit())
    print(f"stored as spillover run {run_id} (label '{args.label}')\n")

    pd.set_option("display.width", 250, "display.max_columns", 20)
    main_inputs = inputs["main"]
    print("Monitors per zone and ring (main version; effects not shown):")
    print(main_inputs.groupby(["zone_id", "ring"], observed=True).size()
          .unstack(fill_value=0).to_string())  # fmt: skip
    print("\nNoise scale s per ring (main version):")
    print(main_inputs.groupby("ring", observed=True)["s_interval"].describe()[
        ["count", "min", "50%", "max"]].round(2).to_string())  # fmt: skip
    for version in sr.VERSIONS[1:]:
        gone = sorted(set(main_inputs["monitor"]) - set(inputs[version.name]["monitor"]))
        added = sorted(set(inputs[version.name]["monitor"]) - set(main_inputs["monitor"]))
        if gone or added:
            print(f"{version.name}: without {gone or '-'}; with {added or '-'}")

    fits = pd.DataFrame([r["fit"] for r in results])
    show = ["version", "window_name", "rho_city", "n_monitors", "n_zones", "divergences",
            "max_rhat", "min_ess_bulk"]  # fmt: skip
    print("\nSampler diagnostics (4 chains x 4,000 draws; healthy: no or few divergences, "
          "r-hat <= 1.01, ESS in the thousands):")  # fmt: skip
    print(fits[show].round(3).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    fits[show].to_csv(OUT / "diagnostics.csv", index=False)
    print("\nNext: review these, then "
          "`uv run --env-file .env python scripts/report_spillover.py`.")  # fmt: skip


if __name__ == "__main__":
    main()
