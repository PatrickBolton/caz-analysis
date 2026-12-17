"""Weather-normalise hourly NO2 at every study instrument and store it in the database.

Run from the project root, after scripts/load_hourly.py:
    uv run --env-file .env python scripts/deweather_sites.py              # what is missing
    uv run --env-file .env python scripts/deweather_sites.py --limit 2    # try a few first
    uv run --env-file .env python scripts/deweather_sites.py --redo       # everything again
    uv run --env-file .env python scripts/deweather_sites.py --label seed1 --seed 1  # a check

Steps (caz.normalisation):
0. Each instrument's ERA5 cell: the nearest mostly-land grid cell Open-Meteo serves
   for its coordinates (one cheap request each, stored in obs.era5_site_cells).
1. ERA5 weather for 2016-2025 is fetched once per grid cell (cached in
   data/raw/era5/cells/), validated and loaded into obs.era5_hourly.
2. Each instrument in the study areas (aq.site_era5_cell) gets one random forest
   over its 2016-2025 record and 500 weather resamples per hour (caz.deweather);
   about a minute each. Instruments with under a year of complete hours are
   recorded as skipped.
3. Results go to model.deweather_runs and model.deweathered_hourly; the daily and
   weekly normalised panels are refreshed at the end.
Each instrument is stored in its own transaction, so an interrupted run can be
started again and continues where it stopped. A full run takes about 1.5 hours:
prefix the command with `caffeinate -i` so the Mac does not sleep meanwhile (on
battery, idle sleep paused earlier runs for many minutes).
"""

import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd

from caz import deweather
from caz.database import refresh_panels
from caz.db import get_engine
from caz.normalisation import (
    STUDY_WINDOW,
    Window,
    cells_to_load,
    instruments_without_cell,
    load_era5_cell,
    normalise_site,
    sites_to_normalise,
    store_site_cell,
)
from caz.weather import cell_table, fetch_era5, land_cell

ROOT = Path(__file__).resolve().parents[1]
ERA5_CACHE = ROOT / "data" / "raw" / "era5" / "cells"
PAUSE_S = 1.0  # between weather downloads, to be polite to the free API

SUMMARY = """
    SELECT label, status, count(*) AS sites, sum(n_train) AS hours,
           round(min(r2_oob)::numeric, 3) AS r2_min,
           round(percentile_cont(0.5) WITHIN GROUP (ORDER BY r2_oob)::numeric, 3) AS r2_median,
           round(max(r2_oob)::numeric, 3) AS r2_max
    FROM model.deweather_runs GROUP BY label, status ORDER BY label, status
"""


def git_commit() -> str | None:
    """Short commit hash of the code, with '-dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         text=True).strip()  # fmt: skip
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def load_cell(engine, cell_lat: float, cell_lon: float, window: Window) -> None:
    """Fetch (or read from the cache), validate and load one cell's weather."""
    cache = ERA5_CACHE / f"{cell_lat:.2f}_{cell_lon:.2f}_{window.start}_{window.end}.json"
    cached = cache.exists()
    raw = fetch_era5(cell_lat, cell_lon, window.start, window.end, cache)
    table = cell_table(raw, cell_lat, cell_lon, window.start, window.end)
    load_era5_cell(engine, cell_lat, cell_lon, table, window)
    print(f"  ERA5 cell ({cell_lat}, {cell_lon}) loaded: {len(table)} hours", flush=True)
    if not cached:
        time.sleep(PAUSE_S)


def probe_cells(engine) -> None:
    """Find the ERA5 cell of every study instrument that has none yet (cheap requests)."""
    todo = instruments_without_cell(engine)
    print(f"{len(todo)} instruments to find an ERA5 cell for")
    for site in todo.itertuples(index=False):
        cell = land_cell(site.lat, site.lon)
        store_site_cell(engine, site.network, site.site_id, site.lat, site.lon, cell)
        time.sleep(0.25)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main", help="run label (default: main)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="normalise at most this many instruments")
    parser.add_argument("--redo", action="store_true", help="redo instruments already stored")
    args = parser.parse_args()

    engine = get_engine()
    window = STUDY_WINDOW
    probe_cells(engine)
    todo = sites_to_normalise(engine, args.label, redo=args.redo)
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(todo)} instruments to normalise ({window.start} to {window.end}), "
          f"label '{args.label}', seed {args.seed}")  # fmt: skip
    # Weather is loaded when the first instrument in a cell needs it, so downloads
    # are spread out between model fits (the API limits calls per minute and hour).
    missing = {tuple(c) for c in cells_to_load(engine, todo, window).itertuples(index=False)}
    print(f"{len(missing)} ERA5 grid cells to load")

    commit = git_commit()
    for i, site in enumerate(todo.to_dict("records"), start=1):
        cell = (site["cell_lat"], site["cell_lon"])
        if cell in missing:
            load_cell(engine, *cell, window)
            missing.discard(cell)
        t0 = time.time()
        out = normalise_site(engine, pd.Series(site), args.label, window, seed=args.seed,
                             n_trees=deweather.N_TREES, n_samples=deweather.N_SAMPLES,
                             git_commit=commit)  # fmt: skip
        r2 = f"R2_oob {out['r2_oob']:.3f}" if out["status"] == "done" else out["detail"]
        print(f"  {i}/{len(todo)}  {site['network']} {site['site_id']}: {out['status']}, "
              f"{out['n_train']} hours, {r2} ({time.time() - t0:.0f} s)", flush=True)  # fmt: skip

    if len(todo):
        print("Refreshing the stored panels ...")
        refresh_panels(engine)
    with engine.connect() as conn:
        print("\nmodel.deweather_runs:")
        print(pd.read_sql(SUMMARY, conn).to_string(index=False))


if __name__ == "__main__":
    main()
