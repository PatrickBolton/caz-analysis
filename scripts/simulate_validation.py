"""Validate the zone design by simulation: coverage, false positives, bias, jackknife+.

Run from the project root (no database needed):
    uv run python scripts/simulate_validation.py               # 1,000 runs per case
    uv run python scripts/simulate_validation.py --runs 100    # a quicker look

Each run simulates a zone and its controls with noise sized from the real control
series (data/reference/simulation_noise.json; caz.simulate) and passes them through
the code used for the real zones. Cases: 4 scenarios x true effect 0 and -2 ug/m3.
Results: data/processed/simulation/results.csv and summary.csv. The pass/fail rules
were fixed before running (docs/DECISIONS.md 2026-12-17).
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from caz.simulate import SCENARIOS, NoiseModel, run_once, summarise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "simulation"
EFFECTS = (0.0, -2.0)
RULES = {  # DECISIONS.md 2026-12-17
    "coverage 92-98%": lambda r: 0.92 <= r["coverage"] <= 0.98,
    "false positives 2-8% (effect 0)": lambda r: (
        r["true_effect"] != 0 or 0.02 <= r["rejection_rate"] <= 0.08
    ),
}
JK_RULE = 0.85  # jackknife+ coverage must be below this in the hard (realistic) scenario

_model: NoiseModel | None = None


def _run(task: tuple[str, float, int]) -> dict:
    global _model
    if _model is None:
        _model = NoiseModel.from_json()
    return run_once(_model, *task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1000, help="runs per case")
    args = parser.parse_args()
    tasks = [
        (scenario, effect, 1_000_000 * s + 100_000 * e + i)  # independent seeds per case
        for s, scenario in enumerate(SCENARIOS)
        for e, effect in enumerate(EFFECTS)
        for i in range(args.runs)
    ]
    print(f"{len(tasks)} runs ({args.runs} per case)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        results = pd.DataFrame(pool.map(_run, tasks, chunksize=20))
    print(f"done in {time.time() - t0:.0f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    summary = summarise(results)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))

    print("\nPass/fail (rules fixed before running):")
    for _, row in summary.iterrows():
        for name, rule in RULES.items():
            if not rule(row):
                print(f"  FAIL {row['scenario']}, effect {row['true_effect']}: {name}")
    realistic = summary.query("scenario == 'realistic'")
    for column, setting in (("jk_coverage", "5-year pre-periods"),
                            ("jk20_coverage", "the replication's 20 pre weeks")):  # fmt: skip
        jk = realistic[column]
        status = "ok" if (jk < JK_RULE).all() else "FAIL"
        print(f"  jackknife+ coverage, realistic scenario, {setting}: {list(jk.round(3))} "
              f"(must be < {JK_RULE}): {status}")  # fmt: skip


if __name__ == "__main__":
    main()
