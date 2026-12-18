"""Figures of a stored spillover run (scripts/spillover_fit.py): two PNGs.

Run from the project root (needs the database), after the stage 2 report:
    uv run --env-file .env python scripts/spillover_figures.py [--label main]

1. spillover.png           each monitor's own estimate and its shrunken effect against its
                           distance from the zone boundary, with the three ring means
2. spillover_versions.png  the two contrasts (edge - inside, outside - inside) under every
                           version (robustness)

Written to data/processed/spillover/figures/ (git-ignored: no results are public until
reviewed). Colours: the validated default palette of the data-viz guidelines. The ring is
shown by position, not colour, because blue and orange already mean commercial-only and
cars in the pooling figures.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sqlalchemy import text

from caz.db import get_engine
from caz.pooling import Z95
from caz.spillover_run import VERSIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "spillover" / "figures"

BLUE, AQUA = "#257de0", "#00b894"  # categorical slots 1 and 3: the two contrasts
SHRUNK, BAND = "#1b64be", "#cce3fd"  # blue ramp steps 550 and 100
GREY = "#8a8a8a"
INK, INK_2, GRID = "#191919", "#666666", "#ececec"
UNIT = "NO$_2$ effect in year 1 (µg/m³)   (negative = cleaner air)"
INSIDE_SPAN = (-1.25, -0.15)  # km: inside monitors spread here, ordered by zone
Y_LIMITS = (-9.5, 6.5)
LABELLED = {"AURN NEWC", "SAQN GLA6", "AURN ABD8", "SAQN ED5", "AQE NTC01"}
VERSION_NAMES = {"main": "Main (same-city correlation 0.1)",
                 "all_weeks": "All weeks (not year 1; 0.15)",
                 "rho_high": "Same-city correlation 0.3",
                 "without_flagged": "Without flagged monitors (NEWC, GL9, GLA5)"}  # fmt: skip

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})  # fmt: skip

ESTIMATES = text("""
    SELECT f.version, e.quantity, e.mean, e.lower_95, e.upper_95, e.p_negative, e.p_positive
    FROM model.spillover_runs r JOIN model.spillover_fits f USING (run_id)
    JOIN model.spillover_estimates e USING (fit_id) WHERE r.label = :label
""")
INPUTS = text("""
    SELECT i.zone_id, i.monitor, i.ring, i.effect, i.s, i.distance_m
    FROM model.spillover_runs r JOIN model.spillover_fits f USING (run_id)
    JOIN model.spillover_inputs i USING (fit_id)
    WHERE r.label = :label AND f.version = 'main'
""")
RINGS = {"inside": (INSIDE_SPAN, "Inside the zone"), "edge": ((0.0, 1.0), "Edge (≤ 1 km)"),
         "outside": ((1.0, 5.0), "Outside (1-5 km)")}  # fmt: skip


def positions(inputs: pd.DataFrame) -> pd.Series:
    """x in km: distance outside the boundary; inside monitors spread evenly by zone."""
    x = inputs["distance_m"].astype(float) / 1000
    inside = inputs.index[inputs["ring"] == "inside"]
    order = inputs.loc[inside].sort_values(["zone_id", "monitor"]).index
    lo, hi = INSIDE_SPAN
    step = (hi - lo) / len(order)
    x.loc[order] = [lo + step * (i + 0.5) for i in range(len(order))]
    return x


def spillover_figure(est: pd.DataFrame, inputs: pd.DataFrame) -> plt.Figure:
    main = est[est["version"] == "main"].set_index("quantity")
    inputs = inputs.assign(x=positions(inputs))
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for ring, ((x0, x1), name) in RINGS.items():
        row = main.loc[f"mu_{ring}"]
        ax.fill_between([x0, x1], row["lower_95"], row["upper_95"], color=BAND, lw=0, zorder=0.5)
        ax.plot([x0, x1], [row["mean"]] * 2, color=SHRUNK, lw=2.5, zorder=2.5)
        ax.text((x0 + x1) / 2, Y_LIMITS[1] - 0.3, name, ha="center", va="top",
                fontweight="bold", color=INK)  # fmt: skip
        ax.text((x0 + x1) / 2, Y_LIMITS[1] - 1.0,
                f"mean {row['mean']:+.2f}\n[{row['lower_95']:+.2f}, {row['upper_95']:+.2f}]",
                ha="center", va="top", fontsize=7.5, color=INK_2)  # fmt: skip
    for x in (0.0, 1.0):
        ax.axvline(x, color=INK_2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.axhline(0, color=INK, lw=0.8, zorder=1.6)  # above the grid
    for m in inputs.itertuples():
        lo, hi = m.effect - Z95 * m.s, m.effect + Z95 * m.s
        ax.plot([m.x, m.x], [lo, hi], color=GREY, lw=1.0, alpha=0.7, zorder=2)
        ax.plot(m.x, m.effect, "o", ms=5, mfc="white", mec=GREY, mew=1.2, zorder=3)
        shrunk = main.loc[f"tau[{m.monitor}]"]
        ax.plot(m.x, shrunk["mean"], "o", ms=5.5, color=SHRUNK, mec="white", mew=1.0,
                zorder=4)  # fmt: skip
        if m.monitor in LABELLED:
            ax.annotate(f"{m.monitor.split()[-1]} ({m.zone_id.capitalize()})", (m.x, m.effect),
                        xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=INK_2,
                        zorder=5, bbox={"boxstyle": "square,pad=0.1", "fc": "white",
                                        "ec": "none"})  # fmt: skip
    ax.set_xlim(INSIDE_SPAN[0] - 0.1, 5.0)
    ax.set_ylim(*Y_LIMITS)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Distance outside the zone boundary (km)")
    ax.set_ylabel(UNIT)
    ax.grid(axis="x", visible=False)
    ax.set_title("Spillover: monitors inside, at the edge of, and outside the zones",
                 loc="left", pad=22)  # fmt: skip
    handles = [
        Line2D([], [], color=GREY, marker="o", mfc="white", mec=GREY, lw=1.0,
               label="Monitor's own estimate (±1.96 s)"),
        Line2D([], [], color=SHRUNK, marker="o", mec="white", lw=0, label="Shrunken by pooling"),
        Patch(facecolor=BAND, edgecolor=SHRUNK, linewidth=0, label="Ring mean, 95% interval"),
    ]  # fmt: skip
    ax.legend(handles=handles, loc="lower left", ncols=3, fontsize=8, bbox_to_anchor=(0, 1.0))
    edge, out = main.loc["edge_minus_inside"], main.loc["outside_minus_inside"]
    note = ("Bayesian monitor-level model, main version: year 1, augmented synthetic control. "
            f"Edge - inside {edge['mean']:+.2f} [{edge['lower_95']:+.2f}, "
            f"{edge['upper_95']:+.2f}],\noutside - inside {out['mean']:+.2f} "
            f"[{out['lower_95']:+.2f}, {out['upper_95']:+.2f}]: displaced traffic would make "
            "these positive. Inside monitors are spread out by zone (their x is not a "
            "distance).\nSome own-estimate bars are cut at the plot edge. "
            f"{len(inputs)} monitors in {inputs['zone_id'].nunique()} zones.")  # fmt: skip
    fig.text(0.01, -0.05, note, color=INK_2, fontsize=8)
    return fig


def versions_figure(est: pd.DataFrame) -> plt.Figure:
    names = [v.name for v in VERSIONS]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    n = len(names)
    contrasts = (("edge_minus_inside", BLUE, 0.15, "Edge - inside"),
                 ("outside_minus_inside", AQUA, -0.15, "Outside - inside"))  # fmt: skip
    for i, name in enumerate(names):
        y = n - 1 - i
        rows = est[est["version"] == name].set_index("quantity")
        for q, colour, dy, _ in contrasts:
            r = rows.loc[q]
            ax.plot([r["lower_95"], r["upper_95"]], [y + dy] * 2, color=colour, lw=2.0,
                    solid_capstyle="round", zorder=2)  # fmt: skip
            ax.plot(r["mean"], y + dy, "D", ms=6, color=colour, mec="white", mew=1.2, zorder=3)
        if name == "main":
            ax.axhspan(y - 0.45, y + 0.45, color=GRID, zorder=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=1.6)  # above the grid
    ax.set_yticks(range(n - 1, -1, -1), [VERSION_NAMES[v] for v in names])
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in NO$_2$ effect (µg/m³)   (positive = less benefit than inside)")
    ax.set_title("Spillover contrasts under every version", loc="left", pad=22)
    handles = [Line2D([], [], color=c, marker="D", mec="white", lw=2, label=label)
               for _, c, _, label in contrasts]  # fmt: skip
    ax.legend(handles=handles, loc="lower left", ncols=2, fontsize=8, bbox_to_anchor=(0, 1.0))
    fig.text(0.01, -0.06, "95% intervals. Year 1 except 'All weeks'.", color=INK_2, fontsize=8)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    with get_engine().connect() as conn:
        est = pd.read_sql(ESTIMATES, conn, params={"label": args.label})
        inputs = pd.read_sql(INPUTS, conn, params={"label": args.label})
    if est.empty:
        raise SystemExit(f"no spillover run labelled '{args.label}'; run spillover_fit.py")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fig in (("spillover", spillover_figure(est, inputs)),
                      ("spillover_versions", versions_figure(est))):  # fmt: skip
        path = OUT / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
