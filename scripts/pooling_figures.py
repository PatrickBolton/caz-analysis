"""Figures of a stored pooled run (scripts/pool_zones.py): two PNGs.

Run from the project root (needs the database):
    uv run --env-file .env python scripts/pooling_figures.py [--label main]

1. pooling.png   each zone's own estimate and its shrunken effect, by class, with the
                 class mean and the effect to expect at a new zone (main version)
2. versions.png  the two class means under every version (robustness)

Written to data/processed/pooling/figures/ (git-ignored: no results are public until
reviewed). Colours: the validated default palette of the data-viz guidelines.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sqlalchemy import text

from caz.db import get_engine
from caz.pooling import Z95
from caz.pooling_run import VERSIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "pooling" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2: commercial-only, cars
GREY = "#8a8a8a"
INK, INK_2, GRID = "#191919", "#666666", "#ececec"
CLASS_COLOURS = {False: BLUE, True: ORANGE}
CLASS_NAMES = {False: "Commercial vehicles only (Classes B/C)",
               True: "Also private cars (Class D, Scottish LEZs)"}  # fmt: skip
UNIT = "NO$_2$ effect in year 1 (µg/m³)   (negative = cleaner air)"
VERSION_NAMES = {
    "main": "Main", "all_weeks": "All weeks (not year 1)", "student_t": "Student-t, placebo sd",
    "correlated": "Correlated errors (0.2)", "plain": "Plain SCM estimates",
    "without_tyneside": "Without Tyneside", "without_scottish": "Without Scottish zones",
    "priors_tight": "Tighter priors", "priors_wide": "Wider priors",
}  # fmt: skip

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})  # fmt: skip

ESTIMATES = text("""
    SELECT f.version, e.quantity, e.mean, e.lower_95, e.upper_95, e.p_negative
    FROM model.pooled_runs r JOIN model.pooled_fits f USING (run_id)
    JOIN model.pooled_estimates e USING (fit_id) WHERE r.label = :label
""")
INPUTS = text("""
    SELECT i.zone_id, i.effect, i.s, i.cars FROM model.pooled_runs r
    JOIN model.pooled_fits f USING (run_id) JOIN model.pooled_inputs i USING (fit_id)
    JOIN ref.zones z USING (zone_id)
    WHERE r.label = :label AND f.version = 'main' ORDER BY z.charging_start
""")


POOLED_ROWS = {("mean", False): "mu", ("mean", True): "mu_cars",
               ("new", False): "tau_new", ("new", True): "tau_new_cars"}  # fmt: skip


def title(zone_id: str) -> str:
    return zone_id.capitalize()


def segment(ax, y: float, lo: float, hi: float, mean: float, colour: str, marker: str = "o",
            filled: bool = True, lw: float = 2.0, size: float = 6.5) -> None:  # fmt: skip
    """A 95% interval with its point, the point ringed in the surface colour."""
    ax.plot([lo, hi], [y, y], color=colour, lw=lw, solid_capstyle="round", zorder=2)
    ax.plot(mean, y, marker, ms=size, color=colour if filled else "white", mec=colour if not
            filled else "white", mew=1.5 if not filled else 1.2, zorder=3)  # fmt: skip


def pooling_figure(est: pd.DataFrame, inputs: pd.DataFrame) -> plt.Figure:
    main = est[est["version"] == "main"].set_index("quantity")
    rows = []  # (label, kind, data) from top to bottom
    for cars in (False, True):
        rows.append((CLASS_NAMES[cars], "header", cars))
        for z in inputs[inputs["cars"] == cars].itertuples():
            rows.append((title(z.zone_id), "zone", z))
        rows.append(("Class mean", "mean", cars))
        rows.append(("New zone (prediction)", "new", cars))
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    n = len(rows)
    labels, ticks = [], []
    for i, (label, kind, data) in enumerate(rows):
        y = n - 1 - i
        if kind == "header":
            ax.text(-11.6, y, label, fontweight="bold", va="center", ha="left",
                    color=CLASS_COLOURS[data])  # fmt: skip
            continue
        labels.append(label)
        ticks.append(y)
        if kind == "zone":
            colour = CLASS_COLOURS[bool(data.cars)]
            own_lo, own_hi = data.effect - Z95 * data.s, data.effect + Z95 * data.s
            segment(ax, y + 0.17, own_lo, own_hi, data.effect, GREY, filled=False, lw=1.4,
                    size=5.5)  # fmt: skip
            shrunk = main.loc[f"tau[{data.zone_id}]"]
            segment(ax, y - 0.17, shrunk["lower_95"], shrunk["upper_95"], shrunk["mean"],
                    colour)  # fmt: skip
        else:
            row = main.loc[POOLED_ROWS[(kind, data)]]
            colour = CLASS_COLOURS[data]
            if kind == "mean":
                segment(ax, y, row["lower_95"], row["upper_95"], row["mean"], colour, "D",
                        lw=3.0, size=8)  # fmt: skip
            else:
                segment(ax, y, row["lower_95"], row["upper_95"], row["mean"], colour, "D",
                        filled=False, lw=1.2, size=6.5)  # fmt: skip
            ax.text(12.2, y, f"{row['mean']:+.1f} [{row['lower_95']:+.1f}, "
                    f"{row['upper_95']:+.1f}]   P(cut) {row['p_negative']:.2f}",
                    va="center", ha="right", fontsize=7.5, color=INK_2)  # fmt: skip
    ax.axvline(0, color=INK, lw=0.8, zorder=1.6)  # above the grid
    ax.set_yticks(ticks, labels)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-11.8, 12.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(UNIT)
    ax.set_title("Pooling the zones: own estimates, shrunken effects and class means",
                 loc="left", pad=26)  # fmt: skip
    handles = [
        Line2D([], [], color=GREY, marker="o", mfc="white", mec=GREY, lw=1.4,
               label="Zone's own estimate (±1.96 s)"),
        Line2D([], [], color=INK_2, marker="o", mec="white", lw=2, label="Shrunken by pooling"),
        Line2D([], [], color=INK_2, marker="D", mec="white", lw=3, label="Class mean"),
        Line2D([], [], color=INK_2, marker="D", mfc="white", mec=INK_2, lw=1.2,
               label="New zone"),
    ]  # fmt: skip
    ax.legend(handles=handles, loc="lower left", ncols=4, fontsize=8, bbox_to_anchor=(0, 1.0))
    note = ("Bayesian model, main version: year 1, augmented synthetic control, 95% intervals. "
            "P(cut): posterior probability that the effect is a reduction.\n'Also private "
            "cars' is Bristol and the four Scottish zones, so it cannot be separated from "
            "'Scottish'.")  # fmt: skip
    fig.text(0.01, -0.03, note, color=INK_2, fontsize=8)
    return fig


def versions_figure(est: pd.DataFrame) -> plt.Figure:
    names = [v.name for v in VERSIONS if v.name in VERSION_NAMES]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    n = len(names)
    for i, name in enumerate(names):
        y = n - 1 - i
        rows = est[est["version"] == name].set_index("quantity")
        for q, cars, dy in (("mu", False, 0.15), ("mu_cars", True, -0.15)):
            r = rows.loc[q]
            segment(ax, y + dy, r["lower_95"], r["upper_95"], r["mean"], CLASS_COLOURS[cars],
                    "D", size=6)  # fmt: skip
        if name == "main":
            ax.axhspan(y - 0.45, y + 0.45, color=GRID, zorder=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=1.6)  # above the grid
    ax.set_yticks(range(n - 1, -1, -1), [VERSION_NAMES[v] for v in names])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(UNIT.replace(" in year 1", ""))
    ax.set_title("Class means under every version", loc="left", pad=22)
    handles = [Line2D([], [], color=CLASS_COLOURS[c], marker="D", mec="white", lw=2,
                      label=CLASS_NAMES[c]) for c in (False, True)]  # fmt: skip
    ax.legend(handles=handles, loc="lower left", ncols=2, fontsize=8, bbox_to_anchor=(0, 1.0))
    log = est[est["version"] == "log"].set_index("quantity")["mean"]
    pct = {q: int(round(100 * np.expm1(log[q]))) for q in ("mu", "mu_cars")}  # no "-0"
    note = (f"95% intervals. Year 1 except 'All weeks'. The log version ({pct['mu_cars']:+.0f}% "
            f"for zones charging cars, {pct['mu']:+.0f}% for\ncommercial-only) is not shown: "
            "its units differ.")  # fmt: skip
    fig.text(0.01, -0.04, note, color=INK_2, fontsize=8)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    with get_engine().connect() as conn:
        est = pd.read_sql(ESTIMATES, conn, params={"label": args.label})
        inputs = pd.read_sql(INPUTS, conn, params={"label": args.label})
    if est.empty:
        raise SystemExit(f"no pooled run labelled '{args.label}'; run scripts/pool_zones.py")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fig in (("pooling", pooling_figure(est, inputs)),
                      ("versions", versions_figure(est))):  # fmt: skip
        path = OUT / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
