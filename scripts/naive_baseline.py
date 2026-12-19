"""Naive before/after baseline against the causal estimate, for every zone (caz.naive).

Run from the project root (needs the database and a stored zone run):
    uv run --env-file .env python scripts/naive_baseline.py [--label main]

For each zone and window: (a) raw before/after, (b) weather-normalised before/after,
(c) a simple 2x2 difference-in-differences against the donors' average, and (d) the main
causal estimate of the stored zone run. Then the placebo check: (a)-(c) at every donor
site at each zone's dates, where there was no zone. The naive intervals ignore
autocorrelation on purpose (they are what a simple analysis would quote).

Writes data/processed/naive/results.csv, placebos.csv and figures/naive.png
(git-ignored).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from sqlalchemy import text

from caz import naive as nv
from caz import zone_panel as zp
from caz.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "naive"

ZONES = text("SELECT zone_id, charging_start FROM ref.zones ORDER BY charging_start")
CAUSAL = text("""
    SELECT zone_id, window_name, effect AS change, lower_95, upper_95, p_value
    FROM model.zone_results
    WHERE label = :label AND unit = 'zone' AND specification = 'main'
      AND location = 'inside' AND status = 'done'
""")
STEP_NAMES = {
    "raw": "(a) Raw before/after",
    "normalised": "(b) Weather-normalised before/after",
    "did": "(c) Simple 2x2 vs donors",
    "causal": "(d) Synthetic control (main)",
}
WINDOW_NAMES = {"year1": "Year 1", "year2": "Year 2", "all": "All weeks"}

BLUE, GREY, INK, INK_2, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#ececec"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})  # fmt: skip


def control_data(engine) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    with engine.connect() as conn:
        cities = pd.read_sql(zp.CONTROL_CITIES, conn).set_index("name")["city"]
    per_city = [nv.weekly_both(engine, city, "control") for city in sorted(set(cities))]
    return {m: pd.concat([c[m] for c in per_city], axis=1) for m in nv.MEASURES}, cities


def figure(results: pd.DataFrame) -> plt.Figure:
    year1 = results[results["window_name"] == "year1"]
    zones = list(dict.fromkeys(year1["zone_id"]))
    steps = list(STEP_NAMES)
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.2), sharex=True)
    for ax, zone in zip(axes.flat, zones, strict=True):
        rows = year1[year1["zone_id"] == zone].set_index("step")
        for i, step in enumerate(steps):
            r = rows.loc[step]
            y = len(steps) - 1 - i
            colour = BLUE if step == "causal" else GREY
            ax.plot([r["lower_95"], r["upper_95"]], [y, y], color=colour, lw=2,
                    solid_capstyle="round", zorder=2)  # fmt: skip
            ax.plot(r["change"], y, "o", ms=5.5, color=colour, mec="white", mew=1, zorder=3)
        ax.axvline(0, color=INK, lw=0.8, zorder=1.6)
        ax.set_yticks(range(len(steps) - 1, -1, -1), ["(a) raw", "(b) normalised", "(c) 2x2",
                                                       "(d) causal"])  # fmt: skip
        ax.set_ylim(-0.6, len(steps) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(zone.capitalize(), loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Change in NO$_2$, year 1 (µg/m³)")
    fig.suptitle("From a naive before/after to the causal estimate (year 1)", x=0.01,
                 ha="left", fontweight="bold", fontsize=11)  # fmt: skip
    handles = [Line2D([], [], color=GREY, marker="o", mec="white", lw=2,
                      label="Naive (interval ignores autocorrelation)"),
               Line2D([], [], color=BLUE, marker="o", mec="white", lw=2,
                      label="Synthetic control (95% placebo interval)")]  # fmt: skip
    fig.legend(handles=handles, loc="upper left", ncols=2, bbox_to_anchor=(0.01, 0.97))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    note = (
        "(a) and (b): mean of the 52 weeks before charging against year 1, inside monitors. "
        "(c): (b) minus the same change in the\nequal-weight average of the zone's donor "
        "sites. (d): de-meaned ridge-augmented synthetic control, as in the zone results."
    )
    fig.text(0.01, -0.03, note, color=INK_2, fontsize=8)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main", help="the stored zone run for step (d)")
    args = parser.parse_args()
    engine = get_engine()
    controls, cities = control_data(engine)
    with engine.connect() as conn:
        zones = conn.execute(ZONES).mappings().all()
        causal = pd.read_sql(CAUSAL, conn, params={"label": args.label})
    if causal.empty:
        raise SystemExit(f"no zone run labelled '{args.label}'; run scripts/run_zones.py")
    rows, placebos = [], []
    for z in zones:
        inside = nv.weekly_both(engine, z["zone_id"], "inside")
        if inside["normalised"].shape[1] == 0:
            continue
        p = nv.panels(z["zone_id"], z["charging_start"], inside, controls, cities)
        if list(p["observed"].donors.columns) != list(p["normalised"].donors.columns):
            raise SystemExit(f"{z['zone_id']}: observed and normalised donors differ")
        rows += nv.zone_rows(p["observed"], p["normalised"])
        placebos += nv.placebo_rows(p["observed"], p["normalised"], controls)
    results = pd.DataFrame(rows)
    levels = results[results["step"] == "normalised"][["zone_id", "window_name", "before_mean"]]
    causal = causal.merge(levels, on=["zone_id", "window_name"]).assign(step="causal")
    causal["percent"] = 100 * causal["change"] / causal["before_mean"]
    results = pd.concat([results, causal], ignore_index=True)
    order = {z["zone_id"]: i for i, z in enumerate(zones)}
    results = results.sort_values(
        ["zone_id", "window_name", "step"],
        key=lambda c: c.map(order) if c.name == "zone_id" else c,
    )
    placebos = pd.DataFrame(placebos)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    placebos.to_csv(OUT / "placebos.csv", index=False)

    pd.set_option("display.width", 250)
    for window in ("year1", "all"):
        sub = results[results["window_name"] == window]
        cell = sub.apply(
            lambda r: f"{r['change']:+.2f} ({r['percent']:+.0f}%) p {r['p_value']:.2f}", axis=1
        )
        table = sub.assign(cell=cell).pivot(index="zone_id", columns="step", values="cell")
        table = table.reindex(index=[z for z in order if z in table.index],
                              columns=list(STEP_NAMES))  # fmt: skip
        print(f"\n{WINDOW_NAMES[window]}: change in µg/m³ (% of the before level), p-value")
        print(table.to_string())

    print("\nPlacebo check: the same naive calculations at donor sites (no zone), at each zone's"
          " dates")  # fmt: skip
    flagged = placebos.assign(
        p_below_005=placebos["p_value"] < 0.05,
        significant_fall=(placebos["p_value"] < 0.05) & (placebos["change"] < 0),
    )
    summary = flagged.groupby(["window_name", "step"]).agg(
        n=("change", "size"), mean_change=("change", "mean"), sd=("change", "std"),
        share_p_below_005=("p_below_005", "mean"),
        share_significant_fall=("significant_fall", "mean"),
    )  # fmt: skip
    print(summary.round(3).to_string())

    fig = figure(results)
    path = OUT / "figures" / "naive.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {OUT / 'results.csv'}, {OUT / 'placebos.csv'} and {path}")


if __name__ == "__main__":
    main()
