"""Validate the monitor-level spillover model (caz.spillover) before any pooled spillover
result (DECISIONS.md 2026-12-18). Uses the real monitors' zones, rings and noise scales,
never their effects. Year 1; model error correlation rho_city = 0.1 (the agreed value).

1. Simulation on the real structure (40 monitors in 9 zones): known ring means (inside
   -1.0, edge -0.5, outside -0.5 ug/m3), zone and monitor spreads, errors correlated
   0.1 within a zone. Two cases: spreads (0.8, 0.5) and (1.5, 1.0). Pass: the 95%
   intervals of the three ring means and the two contrasts cover the truth in
   0.92-0.99 of runs.
2. Fake-zone sets: each real zone gets its own control city at its start date; that
   city's fake zones (from the calibration) take the ring labels of randomly chosen
   monitors of the zone, as many as the city has (so same-city errors enter as in
   reality). Every true effect is zero. Pass: all five cover zero in >= 0.92 of sets.

With --site-term (roadside against background, DECISIONS.md 2026-12-19): the model with
the site-type term beta (not roadside minus roadside). Simulation with the real monitors'
site classes and beta = +1 and 0 (spreads 0.8 / 0.5); fake sets use each control site's own
site class (true beta zero). beta is checked with the same rules, the ring means then being
roadside means. A fake set with only one site type is redrawn.

Run from the project root (needs the database for the structure; ~10-20 minutes):
    caffeinate -i uv run --env-file .env python scripts/validate_spillover.py [--runs 400]
        [--site-term]
Results in data/processed/spillover/validation_runs.csv (validation_runs_site_class.csv).
"""

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from caz import pooling as pl
from caz import spillover as sp
from caz import zone_panel as zp
from caz.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "data" / "processed" / "calibration" / "results.csv"
OUT = ROOT / "data" / "processed" / "spillover"
SAMPLING = pl.Sampling(draws=1000, tune=1000, chains=4, target_accept=0.95, cores=1)
RHO = sp.RHO_CITY["year1"]
TRUTH_MEANS = {"inside": -1.0, "edge": -0.5, "outside": -0.5}
SPREADS = [(0.8, 0.5), (1.5, 1.0)]  # (sigma_zone, sigma_monitor)
CHECKED = ["mu_inside", "mu_edge", "mu_outside", "edge_minus_inside", "outside_minus_inside"]
COVERAGE_RANGE = (0.92, 0.99)
MIN_COVERAGE = 0.92
BETAS = (1.0, 0.0)  # site-type differences simulated with --site-term
SITE_SPREADS = (0.8, 0.5)
CONTROL_CLASSES = text("""SELECT DISTINCT network || ' ' || site_id AS site, site_class
                          FROM aq.site_areas WHERE area_type = 'control'""")


def _fit(task: tuple) -> dict:
    kind, run, inputs, truth, seed, site_term = task
    logging.getLogger("pymc").setLevel(logging.ERROR)
    sampling = pl.Sampling(**{**SAMPLING.__dict__, "seed": seed})
    result = sp.fit(inputs, RHO, sampling=sampling, site_term=site_term)
    summary = sp.summarise(result).set_index("quantity")
    row = {"kind": kind, "run": run, "n_monitors": len(inputs), **result.diagnostics}
    for name in checked(site_term):
        if name not in summary.index:  # a ring absent from this fake set
            continue
        lo, hi = summary.loc[name, ["lower", "upper"]]
        row |= {f"{name}_mean": summary.loc[name, "mean"], f"{name}_width": hi - lo,
                f"{name}_covered": bool(lo <= truth[name] <= hi),
                f"true_{name}": truth[name]}  # fmt: skip
    return row


def checked(site_term: bool) -> list[str]:
    return CHECKED + (["background_minus_roadside"] if site_term else [])


def truths(means: dict) -> dict:
    out = {f"mu_{r}": v for r, v in means.items()}
    return out | {"edge_minus_inside": means["edge"] - means["inside"],
                  "outside_minus_inside": means["outside"] - means["inside"]}  # fmt: skip


def simulation_tasks(monitors: pd.DataFrame, runs: int, rng: np.random.Generator,
                     site_term: bool = False) -> list:  # fmt: skip
    zones, rings = monitors["zone_id"].to_numpy(), monitors["ring"].astype(str).to_numpy()
    s = monitors["s_interval"].to_numpy()
    cov = np.outer(s, s) * sp.error_correlation(zones, RHO)
    zone_names, zone_idx = np.unique(zones, return_inverse=True)
    base = np.array([TRUTH_MEANS[r] for r in rings])
    other = sp.not_roadside(monitors["site_class"]) if site_term else np.zeros(len(s))
    cases = ([(SITE_SPREADS, beta) for beta in BETAS] if site_term
             else [(spreads, 0.0) for spreads in SPREADS])  # fmt: skip
    tasks = []
    for (sigma_zone, sigma_monitor), beta in cases:
        truth = truths(TRUTH_MEANS) | ({"background_minus_roadside": beta} if site_term else {})
        kind = (f"simulation beta {beta:+.0f}" if site_term
                else f"simulation spreads {sigma_zone}/{sigma_monitor}")  # fmt: skip
        for run in range(runs):
            tau = (base + beta * other + sigma_zone * rng.normal(size=len(zone_names))[zone_idx]
                   + sigma_monitor * rng.normal(size=len(s)))  # fmt: skip
            inputs = monitors[["zone_id", "monitor", "ring", "s_interval", "site_class"]].assign(
                effect=rng.multivariate_normal(tau, cov)
            )
            tasks.append((kind, run, inputs, truth, int(rng.integers(2**31)), site_term))
    return tasks


def fake_sets(monitors: pd.DataFrame, starts: pd.Series, fake: pd.DataFrame, runs: int,
              rng: np.random.Generator, classes: pd.Series | None = None) -> list:  # fmt: skip
    """`classes` (control site -> site class): with it, the site-type term is fitted."""
    site_term = classes is not None

    def site_class(site: str) -> str | None:
        return classes.get(site) if site_term else None

    weeks = zp.calendar()
    fake = fake.assign(week=fake["start_date"].map(
        lambda d: zp.first_week_on_or_after(pd.Timestamp(d).date(), weeks)))  # fmt: skip
    zone_week = {z: zp.first_week_on_or_after(d, weeks) for z, d in starts.items()}
    zero = truths(dict.fromkeys(TRUTH_MEANS, 0.0))
    if site_term:
        zero["background_minus_roadside"] = 0.0
    tasks, tries = [], 0
    while len(tasks) < runs:
        tries += 1
        if tries > 100 * runs:
            raise SystemExit("could not draw fake sets with a different city per zone")
        rows, used, ok = [], set(), True
        for zone in rng.permutation(monitors["zone_id"].unique()):
            pool = fake[(fake["week"] == zone_week[zone]) & ~fake["city"].isin(used)]
            if pool.empty:
                ok = False
                break
            city = rng.choice(pool["city"].unique())
            used.add(city)
            sites = pool[pool["city"] == city].sample(frac=1, random_state=rng)
            roles = monitors[monitors["zone_id"] == zone].sample(frac=1, random_state=rng)
            for site, role in zip(sites.itertuples(), roles.itertuples(), strict=False):
                rows.append({"zone_id": zone, "monitor": f"{zone}:{site.site}",
                             "ring": role.ring, "effect": site.effect,
                             "s_interval": (site.upper - site.lower) / 2 / pl.Z95,
                             "site_class": site_class(site.site)})  # fmt: skip
        inputs = pd.DataFrame(rows)
        if not ok or "inside" not in set(inputs["ring"].astype(str)):
            continue
        if site_term and (inputs["site_class"].isna().any()
                          or len(set(sp.not_roadside(inputs["site_class"]))) < 2):  # fmt: skip
            continue
        tasks.append(("calibration", len(tasks), inputs, zero, int(rng.integers(2**31)),
                      site_term))  # fmt: skip
    return tasks


def report(results: pd.DataFrame, site_term: bool = False) -> int:
    failed = 0
    for kind, g in results.groupby("kind", sort=False):
        print(f"\n{kind}: {len(g)} runs, {g['n_monitors'].mean():.0f} monitors on average; "
              f"divergent runs {(g['divergences'] > 0).mean():.3f}, "
              f"max r-hat {g['max_rhat'].max():.3f}")  # fmt: skip
        for name in checked(site_term):
            col = g[f"{name}_covered"].dropna().astype(bool)
            cov = col.mean()
            bias = (g[f"{name}_mean"] - g[f"true_{name}"]).mean()
            if kind == "calibration":
                ok, rule = cov >= MIN_COVERAGE, f">= {MIN_COVERAGE}"
            else:
                ok = COVERAGE_RANGE[0] <= cov <= COVERAGE_RANGE[1]
                rule = f"{COVERAGE_RANGE[0]}-{COVERAGE_RANGE[1]}"
            failed += not ok
            print(f"  {name:21s} coverage {cov:.3f} ({len(col)} runs)  mean bias {bias:+.2f}  "
                  f"median width {g[f'{name}_width'].median():.2f}  rule {rule}: "
                  f"{'ok' if ok else 'FAIL'}")  # fmt: skip
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--site-term", action="store_true",
                        help="validate the roadside-against-background model")  # fmt: skip
    args = parser.parse_args()
    if not CALIBRATION.exists():
        raise SystemExit(f"{CALIBRATION} missing: run scripts/calibrate_placebos.py first")
    engine = get_engine()
    monitors = sp.monitor_inputs(engine, window="year1")
    starts = pd.read_sql("SELECT zone_id, charging_start FROM ref.zones", engine)
    starts = starts.set_index("zone_id")["charging_start"]
    counts = monitors.groupby(["zone_id", "ring"], observed=True).size().unstack(fill_value=0)
    print("Structure (monitors per zone and ring; effects not used):")
    print(counts.to_string())
    classes = None
    if args.site_term:
        print("\nSite classes:", monitors["site_class"].value_counts().to_dict())
        with engine.connect() as conn:
            classes = pd.read_sql(CONTROL_CLASSES, conn).drop_duplicates("site")
        classes = classes.set_index("site")["site_class"]
    fake = pd.read_csv(CALIBRATION)
    fake = fake[fake["estimated"] & (fake["method"] == "augmented") & (fake["window"] == "year1")
                & np.isfinite(fake["upper"] - fake["lower"])]  # fmt: skip
    rng = np.random.default_rng(20261219)
    tasks = (simulation_tasks(monitors, args.runs, rng, args.site_term)
             + fake_sets(monitors, starts, fake, args.runs, rng, classes))  # fmt: skip
    print(f"\n{len(tasks)} fits", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as pool:
        for k, row in enumerate(pool.map(_fit, tasks, chunksize=4), 1):
            rows.append(row)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    results = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "validation_runs_site_class.csv" if args.site_term else "validation_runs.csv"
    results.to_csv(OUT / name, index=False)
    failed = report(results, args.site_term)
    print(f"\n{'All rules pass.' if failed == 0 else f'{failed} rule(s) FAILED.'}")


if __name__ == "__main__":
    main()
