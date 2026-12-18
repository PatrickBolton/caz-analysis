"""Validate the pooling model (caz.pooling) before any real pooled result (DECISIONS.md
2026-12-18). Uses the real zones' noise scales s_k and class labels, never their effects.

1. Simulation: nine zone estimates drawn from the model's own assumptions with known
   mu = -2, delta = -1 and sigma_tau 0.5 or 1.5 ug/m3. Pass: the 95% intervals for mu,
   delta and mu + delta cover the truth in 0.92-0.99 of runs.
2. Calibration on fake-zone sets: nine control sites, each a fake zone (from the
   real-data calibration, data/processed/calibration/results.csv) at one real zone's
   start date, all in different cities, with the real zones' class labels. Every true
   effect is zero. Pass (agreed rule): the 95% interval for mu covers zero in at least
   0.92 of sets; delta and mu + delta are reported against the same bar.
Year 1, main specification (augmented), s_k = interval half-width / 1.96.

Run from the project root (needs the database for the zones' s_k; ~15-30 minutes):
    caffeinate -i uv run --env-file .env python scripts/validate_pooling.py [--runs 400]
Results in data/processed/pooling/validation_*.csv.
"""

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from caz import pooling as pl
from caz import zone_panel as zp
from caz.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "data" / "processed" / "calibration" / "results.csv"
OUT = ROOT / "data" / "processed" / "pooling"
SAMPLING = pl.Sampling(draws=1000, tune=1000, chains=4, cores=1)
TRUTHS = [{"mu": -2.0, "delta": -1.0, "sigma_tau": 0.5},
          {"mu": -2.0, "delta": -1.0, "sigma_tau": 1.5}]  # fmt: skip
COVERAGE_RANGE = (0.92, 0.99)
MIN_COVERAGE = 0.92


def _fit(task: tuple) -> dict:
    """One pooled fit; returns interval coverage of the given truths and diagnostics."""
    kind, run, inputs, truth, seed = task
    logging.getLogger("pymc").setLevel(logging.ERROR)
    sampling = pl.Sampling(**{**SAMPLING.__dict__, "seed": seed})
    result = pl.fit(inputs, sampling=sampling)
    summary = pl.summarise(result).set_index("quantity")
    row = {"kind": kind, "run": run, **result.diagnostics}
    truth = truth | {"mu_cars": truth["mu"] + truth["delta"]}
    for name in ("mu", "delta", "mu_cars", "sigma_tau"):
        lo, hi = summary.loc[name, ["lower", "upper"]]
        row |= {f"{name}_mean": summary.loc[name, "mean"], f"{name}_width": hi - lo,
                f"{name}_covered": bool(lo <= truth[name] <= hi)}  # fmt: skip
    return row | {f"true_{k}": v for k, v in truth.items()}


def simulation_tasks(zones: pd.DataFrame, runs: int, rng: np.random.Generator) -> list:
    tasks = []
    s, cars = zones["s_interval"].to_numpy(), zones["cars"].to_numpy()
    for truth in TRUTHS:
        for run in range(runs):
            tau = truth["mu"] + truth["delta"] * cars + truth["sigma_tau"] * rng.normal(size=len(s))
            inputs = zones[["zone_id", "s_interval", "cars"]].assign(
                effect=tau + s * rng.normal(size=len(s))
            )
            tasks.append((f"simulation sigma_tau={truth['sigma_tau']}", run, inputs, truth,
                          int(rng.integers(2**31))))  # fmt: skip
    return tasks


def fake_sets(zones: pd.DataFrame, fake: pd.DataFrame, runs: int,
              rng: np.random.Generator) -> list:  # fmt: skip
    """Sets of nine fake zones, one per real zone at its start week, distinct cities."""
    weeks = zp.calendar()
    week_of = {d: zp.first_week_on_or_after(pd.Timestamp(d).date(), weeks)
               for d in fake["start_date"].unique()}  # fmt: skip
    fake = fake.assign(week=fake["start_date"].map(week_of))
    pools = [fake[fake["week"] == zp.first_week_on_or_after(z.charging_start, weeks)]
             for z in zones.itertuples()]  # fmt: skip
    if any(p.empty for p in pools):
        raise SystemExit("a zone's start week has no fake zones in the calibration results")
    tasks, tries = [], 0
    while len(tasks) < runs:
        tries += 1
        if tries > 100 * runs:
            raise SystemExit("could not draw fake-zone sets from distinct cities")
        rows = _draw_distinct(pools, rng)
        if rows is None:
            continue
        inputs = pd.DataFrame({
            "zone_id": zones["zone_id"].to_numpy(), "cars": zones["cars"].to_numpy(),
            "effect": [r["effect"] for r in rows],
            "s_interval": [(r["upper"] - r["lower"]) / 2 / pl.Z95 for r in rows],
        })  # fmt: skip
        tasks.append(("calibration", len(tasks), inputs, {"mu": 0.0, "delta": 0.0,
                                                          "sigma_tau": 0.0},
                      int(rng.integers(2**31))))  # fmt: skip
    return tasks


def _draw_distinct(pools: list[pd.DataFrame], rng: np.random.Generator) -> list | None:
    """One fake zone per pool, all from different cities: pools in random order, each
    drawing from cities not yet used (None if a pool runs out)."""
    rows, used = [None] * len(pools), set()
    for k in rng.permutation(len(pools)):
        free = pools[k][~pools[k]["city"].isin(used)]
        if free.empty:
            return None
        rows[k] = free.iloc[rng.integers(len(free))]
        used.add(rows[k]["city"])
    return rows


def report(results: pd.DataFrame) -> int:
    failed = 0
    for kind, g in results.groupby("kind", sort=False):
        print(f"\n{kind}: {len(g)} runs; divergent runs {(g['divergences'] > 0).mean():.3f}, "
              f"max r-hat {g['max_rhat'].max():.3f}")  # fmt: skip
        for name in ("mu", "delta", "mu_cars", "sigma_tau"):
            cov = g[f"{name}_covered"].mean()
            bias = (g[f"{name}_mean"] - g[f"true_{name}"]).mean()
            line = (f"  {name:9s} coverage {cov:.3f}  mean bias {bias:+.2f}  "
                    f"median 95% width {g[f'{name}_width'].median():.2f}")  # fmt: skip
            if name == "sigma_tau":
                print(line + "  (no rule)")
                continue
            if kind == "calibration":
                ok = cov >= MIN_COVERAGE
                rule = f">= {MIN_COVERAGE}" + ("" if name == "mu" else ", reported")
            else:
                ok = COVERAGE_RANGE[0] <= cov <= COVERAGE_RANGE[1]
                rule = f"{COVERAGE_RANGE[0]}-{COVERAGE_RANGE[1]}"
            failed += not ok and (kind != "calibration" or name == "mu")
            print(f"{line}  rule {rule}: {'ok' if ok else 'FAIL'}")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=400, help="per simulation case and "
                        "for the calibration")  # fmt: skip
    args = parser.parse_args()
    if not CALIBRATION.exists():
        raise SystemExit(f"{CALIBRATION} missing: run scripts/calibrate_placebos.py first")
    engine = get_engine()
    zones = pl.pooling_inputs(engine)[["zone_id", "s_interval", "cars"]]
    starts = pd.read_sql("SELECT zone_id, charging_start FROM ref.zones", engine)
    zones = zones.merge(starts, on="zone_id")
    print("Zones (s_k = 95% half-width / 1.96; effects not used):")
    print(zones.round(2).to_string(index=False))
    fake = pd.read_csv(CALIBRATION)
    fake = fake[fake["estimated"] & (fake["method"] == "augmented") & (fake["window"] == "year1")]
    # fewer than 19 placebos give an infinite 95% interval; no real zone has fewer than 22
    finite = np.isfinite(fake["upper"] - fake["lower"])
    print(f"\nFake zones: {len(fake)}, of which {(~finite).sum()} with an infinite interval "
          "(too few placebos) left out")  # fmt: skip
    fake = fake[finite]
    rng = np.random.default_rng(20261218)
    tasks = simulation_tasks(zones, args.runs, rng) + fake_sets(zones, fake, args.runs, rng)
    print(f"\n{len(tasks)} pooled fits", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        rows = []
        for k, row in enumerate(pool.map(_fit, tasks, chunksize=4), 1):
            rows.append(row)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    results = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "validation_runs.csv", index=False)
    failed = report(results)
    print(f"\n{'All rules pass.' if failed == 0 else f'{failed} rule(s) FAILED.'}")


if __name__ == "__main__":
    main()
