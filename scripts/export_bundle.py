"""Export the results bundle for the public app (caz.bundle) to data/bundle/.

Run from the project root (needs the database and the stored zone, pooled and spillover
runs; ~1 minute, mostly refitting the pooling model's main and log versions for their
posterior draws):
    uv run --env-file .env python scripts/export_bundle.py

The draws are checked against the stored summaries before anything is written. The bundle
is committed: the app reads only these files.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from pool_zones import git_commit  # scripts/pool_zones.py

from caz import bundle
from caz import pooling as pl
from caz import pooling_run as pr
from caz.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bundle"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zone-label", default="main")
    parser.add_argument("--pooled-label", default="main")
    args = parser.parse_args()
    logging.getLogger("pymc").setLevel(logging.ERROR)
    engine = get_engine()
    tables = bundle.read_tables(engine, args.zone_label, args.pooled_label)
    for name, frame in tables.items():
        if frame.empty:
            raise SystemExit(f"{name} is empty: run the zone, pooling and spillover fits first")

    versions = {v.name: v for v in pr.VERSIONS}
    draws = []
    for name in bundle.DRAW_VERSIONS:
        v = versions[name]
        inputs = pr.version_inputs(engine, v, args.zone_label)
        result = pl.fit(inputs, v.s_column, v.likelihood, v.rho, v.priors, pr.SAMPLING)
        draws.append(bundle.draws_frame(result.idata.posterior, name))
        print(f"  refitted {name}: {result.diagnostics}", flush=True)
    draws = pd.concat(draws, ignore_index=True)
    check = bundle.check_draws(draws, tables["pooled_estimates"])
    print("\nDraws against the stored summaries (difference in posterior sds):")
    print(check.round(4).to_string(index=False))

    manifest = bundle.write(tables, draws, OUT, {
        "zone_label": args.zone_label, "pooled_label": args.pooled_label,
        "spillover_labels": ["main", "site_class"], "draw_versions": list(bundle.DRAW_VERSIONS),
        "sampling": pr.SAMPLING.__dict__, "git_commit": git_commit(),
    })  # fmt: skip
    print(f"\nwrote {OUT}:")
    for name, n in manifest["rows"].items():
        print(f"  {name:20s} {n:>7,} rows")
    sizes = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"  total {sizes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
