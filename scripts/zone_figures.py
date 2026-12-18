"""Figures of a stored all-zone run (scripts/run_zones.py): five PNGs.

Run from the project root (needs the database):
    uv run --env-file .env python scripts/zone_figures.py [--label main]

1. twins.png        each zone against its synthetic control, and the gap
2. effects.png      forest plot: year 1, year 2, all weeks per zone
3. sensitivity.png  year-1 effect under each specification, per zone
4. placebos.png     the zone's scaled effect among its placebos (year 1)
5. monitors.png     per-monitor estimates for zones with several monitors

Written to data/processed/zones/figures/ (git-ignored: no results are public until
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
from caz.zone_run import CALIBRATION_FAILED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "zones" / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
GREY, LIGHT_GREY = "#8a8a8a", "#d9d9d9"
INK, INK_2, GRID = "#191919", "#666666", "#ececec"
WINDOW_COLOURS = {"year1": BLUE, "year2": ORANGE, "all": AQUA}
WINDOW_NAMES = {"year1": "Year 1", "year2": "Year 2", "all": "All weeks to 2025"}
SPEC_NAMES = {
    "main": "Main (augmented)", "plain": "Plain SCM", "did": "Diff-in-diff",
    "no_covid": "COVID weeks removed", "anticipation": "Start at decision",
    "without_EDNS": "Without St John's Rd",
}  # fmt: skip
UNIT = "NO$_2$ effect (µg/m³)"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})  # fmt: skip

ESTIMATES = text("""
    SELECT f.fit_id, f.zone_id, f.unit, f.location, f.specification, f.start_date,
           f.first_post_week,
           f.n_post_weeks, f.shift_flagged, e.estimate_id, e.window_name, e.effect,
           e.lower_95, e.upper_95, e.p_value, e.fragile, e.n_placebos, f.rmspe_pre,
           e.method_disagrees
    FROM model.zone_runs r JOIN model.zone_fits f USING (run_id)
    JOIN model.zone_estimates e USING (fit_id)
    WHERE r.label = :label AND e.status = 'done'
""")
WEEKS = text("""
    SELECT w.fit_id, w.week_start, w.treated, w.synthetic, w.gap
    FROM model.zone_fit_weeks w JOIN model.zone_fits f USING (fit_id)
    JOIN model.zone_runs r USING (run_id)
    WHERE r.label = :label AND f.unit = 'zone' AND f.specification = 'main'
""")
PLACEBOS = text("""
    SELECT p.estimate_id, p.kind, p.effect / p.rmspe_pre AS scaled
    FROM model.zone_placebos p JOIN model.zone_estimates e USING (estimate_id)
    JOIN model.zone_fits f USING (fit_id) JOIN model.zone_runs r USING (run_id)
    WHERE r.label = :label AND f.unit = 'zone' AND f.specification = 'main'
      AND e.window_name = 'year1'
""")


def title(zone_id: str) -> str:
    return zone_id.capitalize()


def flags(row: pd.Series) -> str:
    out = ("F" if row["fragile"] else "") + ("S" if row["shift_flagged"] else "")
    out += "M" if row["method_disagrees"] is True else ""
    return out + ("C" if (row["specification"], row["window_name"]) in CALIBRATION_FAILED else "")


def zone_order(est: pd.DataFrame) -> list[str]:
    """Zones by charging start (the main rows; anticipation rows carry decision dates)."""
    main = est[est["specification"] == "main"]
    return list(main.sort_values("start_date")["zone_id"].drop_duplicates())


# ---- 1. twins ---------------------------------------------------------------------------


def twins(est: pd.DataFrame, weeks: pd.DataFrame, zones: list[str]) -> plt.Figure:
    fig = plt.figure(figsize=(13, 11))
    outer = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.22)
    main = est[(est["unit"] == "zone") & (est["specification"] == "main")]
    for k, zone in enumerate(zones):
        inner = outer[k].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
        top, bottom = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        info = main[main["zone_id"] == zone].iloc[0]
        w = weeks[weeks["fit_id"] == info["fit_id"]].sort_values("week_start")
        start = pd.Timestamp(info["first_post_week"])
        top.plot(w["week_start"], w["synthetic"], color=ORANGE, lw=1.1, label="Synthetic control")
        top.plot(w["week_start"], w["treated"], color=BLUE, lw=1.1, label="Zone (inside monitors)")
        bottom.plot(w["week_start"], w["gap"], color=INK_2, lw=0.9)
        bottom.axhline(0, color=INK_2, lw=0.6)
        for ax in (top, bottom):
            ax.axvline(start, color=INK, lw=0.8, ls="--")
        y1 = (start, start + pd.Timedelta(weeks=52))
        bottom.axvspan(*y1, color=BLUE, alpha=0.12, lw=0)
        if info["n_post_weeks"] >= 104:
            bottom.axvspan(y1[1], y1[1] + pd.Timedelta(weeks=52), color=ORANGE, alpha=0.12, lw=0)
        top.set_title(f"{title(zone)} (start {info['start_date']:%b %Y})", loc="left")
        top.tick_params(labelbottom=False)
        top.set_ylabel("µg/m³", color=INK_2)
        bottom.set_ylabel("gap", color=INK_2)
        bottom.tick_params(axis="x", labelsize=8)
        if k == 0:
            fig.legend(*top.get_legend_handles_labels(), loc="upper left", ncols=2,
                       bbox_to_anchor=(0.06, 0.925), fontsize=9)  # fmt: skip
    fig.suptitle("Weather-normalised weekly NO$_2$ inside each zone and its synthetic control",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    fig.text(0.06, 0.94, "Dashed line: charging start. Gap = zone minus synthetic, after "
             "de-meaning; shaded: year 1 (blue), year 2 (orange).", color=INK_2)  # fmt: skip
    return fig


# ---- 2. effects -----------------------------------------------------------------------


def interval_rows(ax, rows: pd.DataFrame, y: np.ndarray, colour: str, label: str) -> None:
    lo = np.maximum(rows["lower_95"], ax.get_xlim()[0])
    ax.hlines(y, lo, rows["upper_95"], color=colour, lw=1.6)
    ax.plot(rows["effect"], y, "o", color=colour, ms=5.5, mec="white", mew=1, label=label)


def effects(est: pd.DataFrame, zones: list[str]) -> plt.Figure:
    main = est[(est["unit"] == "zone") & (est["specification"] == "main")]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    span = max(abs(main["lower_95"]).max(), main["upper_95"].max()) * 1.05
    ax.set_xlim(-span, span)
    offsets = {"year1": -0.22, "year2": 0.0, "all": 0.22}
    base = {z: len(zones) - 1 - i for i, z in enumerate(zones)}
    for window, dy in offsets.items():
        rows = main[main["window_name"] == window]
        y = rows["zone_id"].map(base).to_numpy() + dy
        interval_rows(ax, rows, y, WINDOW_COLOURS[window], WINDOW_NAMES[window])
        for (_, row), yy in zip(rows.iterrows(), y, strict=True):
            note = flags(row)
            if note:
                ax.text(span * 0.98, yy, note, va="center", ha="right", fontsize=7, color=INK_2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(list(base.values()), [title(z) for z in base])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(UNIT + "   (negative = cleaner air)")
    ax.legend(loc="lower left", ncols=3, fontsize=8, bbox_to_anchor=(0, 1.0))
    ax.set_title("Zone effects with 95% placebo intervals (zone average, main specification)",
                 loc="left", pad=28)  # fmt: skip
    note = ("Flags at right: F fragile (rests on one donor site or city), S level shift in "
            "the pre-period, M main and plain\nsynthetic control disagree (beyond the 95th "
            "percentile at control sites). 2024 zones have no year 2.")  # fmt: skip
    fig.text(0.01, -0.02, note, color=INK_2, fontsize=8)
    return fig


# ---- 3. sensitivity -------------------------------------------------------------------


def sensitivity(est: pd.DataFrame, zones: list[str]) -> plt.Figure:
    rows = est[(est["unit"] == "zone") & (est["window_name"] == "year1")]
    specs = [s for s in SPEC_NAMES if s in set(rows["specification"])]
    levels = rows[rows["specification"] != "log"]
    span = max(abs(levels["lower_95"]).max(), levels["upper_95"].max()) * 1.05
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, zone in zip(axes.flat, zones, strict=True):
        z = rows[rows["zone_id"] == zone].set_index("specification")
        present = [s for s in specs if s in z.index]
        y = np.arange(len(present))[::-1]
        for yy, spec in zip(y, present, strict=True):
            r = z.loc[spec]
            colour = BLUE if spec == "main" else INK_2
            ax.hlines(yy, max(r["lower_95"], -span), min(r["upper_95"], span), color=colour, lw=1.6)
            ax.plot(r["effect"], yy, "o", color=colour, ms=5.5, mec="white", mew=1)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(y, [SPEC_NAMES[s] for s in present], fontsize=8)
        ax.set_ylim(-0.6, len(present) + 0.5)  # room at the top for the notes
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-span, span)
        missing = [SPEC_NAMES[s] for s in ("anticipation",) if s not in z.index]
        notes = []
        if "log" in z.index:
            r = z.loc["log"]
            pct = 100 * (np.exp(r[["effect", "lower_95", "upper_95"]].astype(float)) - 1)
            notes.append(f"log: {pct['effect']:+.0f}% [{pct['lower_95']:+.0f}, "
                         f"{pct['upper_95']:+.0f}]")  # fmt: skip
        notes += [f"{m}: not estimable" for m in missing]
        ax.text(0.98, 0.97, "\n".join(notes), transform=ax.transAxes, fontsize=7.5,
                color=INK_2, ha="right", va="top")  # fmt: skip
        ax.set_title(title(zone), loc="left")
    for ax in axes[-1]:
        ax.set_xlabel(UNIT)
    fig.suptitle("Year-1 effect under each specification, with 95% placebo intervals",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    fig.text(0.06, 0.935, "Blue: main specification. The log version (a proportional effect) "
             "is given as text, as it is on another scale.", color=INK_2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


# ---- 4. placebos ----------------------------------------------------------------------


def placebos(est: pd.DataFrame, plc: pd.DataFrame, zones: list[str]) -> plt.Figure:
    main = est[(est["unit"] == "zone") & (est["specification"] == "main")
               & (est["window_name"] == "year1")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    rng = np.random.default_rng(0)
    base = {z: len(zones) - 1 - i for i, z in enumerate(zones)}
    for zone in zones:
        row = main[main["zone_id"] == zone].iloc[0]
        p = plc[plc["estimate_id"] == row["estimate_id"]]
        for kind, marker in (("space", "o"), ("time", "s")):
            q = p[p["kind"] == kind]
            jitter = rng.uniform(-0.18, 0.18, len(q))
            ax.plot(q["scaled"], base[zone] + jitter, marker, color=GREY, ms=4, alpha=0.75,
                    mec="none", ls="none")  # fmt: skip
        s = row["effect"] / row["rmspe_pre"]
        ax.plot(s, base[zone], "D", color=BLUE, ms=8, mec="white", mew=1.2)
        ax.text(1.01, base[zone], f"p = {row['p_value']:.2f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK_2)  # fmt: skip
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(list(base.values()), [title(z) for z in base])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Scaled effect: year-1 effect / pre-period fit error (RMSPE)")
    handles = [
        Line2D([], [], marker="D", color=BLUE, ls="none", ms=7, label="The zone"),
        Line2D([], [], marker="o", color=GREY, ls="none", ms=5, label="Placebo in space (donor)"),
        Line2D([], [], marker="s", color=GREY, ls="none", ms=5,
               label="Placebo in time (fake start)"),
    ]  # fmt: skip
    ax.legend(handles=handles, loc="lower left", ncols=3, fontsize=8, bbox_to_anchor=(0, 1.0))
    ax.set_title("Each zone's year-1 effect among effects where nothing happened", loc="left",
                 pad=28)  # fmt: skip
    fig.text(0.01, -0.02, "p = share of placebos at least as far from zero as the zone (counting "
             "the zone itself).", color=INK_2, fontsize=8)  # fmt: skip
    return fig


# ---- 5. monitors ----------------------------------------------------------------------


def monitors(est: pd.DataFrame) -> plt.Figure:
    main = est[est["specification"] == "main"]
    main = main[main["location"] == "inside"]  # spillover monitors are not inside ones
    multi = sorted(set(main.loc[main["unit"] != "zone", "zone_id"]),
                   key=lambda z: main.loc[main["zone_id"] == z, "start_date"].iloc[0])  # fmt: skip
    rows = main[main["zone_id"].isin(multi) & main["window_name"].isin(["year1", "all"])]
    span = max(abs(rows["lower_95"]).max(), rows["upper_95"].max()) * 1.05
    fig, axes = plt.subplots(1, len(multi), figsize=(13, 4.2), sharex=True)
    for ax, zone in zip(axes, multi, strict=True):
        z = rows[rows["zone_id"] == zone]
        units = ["zone"] + sorted(set(z["unit"]) - {"zone"})
        base = {u: len(units) - 1 - i for i, u in enumerate(units)}
        for window, dy in (("year1", -0.13), ("all", 0.13)):
            r = z[z["window_name"] == window]
            y = r["unit"].map(base).to_numpy() + dy
            ax.hlines(y, r["lower_95"].clip(-span, span), r["upper_95"].clip(-span, span),
                      color=WINDOW_COLOURS[window], lw=1.6)  # fmt: skip
            ax.plot(r["effect"], y, "o", color=WINDOW_COLOURS[window], ms=5.5, mec="white",
                    mew=1, label=WINDOW_NAMES[window])  # fmt: skip
        ax.axvline(0, color=INK, lw=0.8)
        labels = ["Zone average" if u == "zone" else u.split(" ", 1)[1] for u in base]
        ax.set_yticks(list(base.values()), labels)
        ax.set_ylim(-0.6, len(units) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-span, span)
        ax.set_title(title(zone), loc="left")
        ax.set_xlabel(UNIT, fontsize=8)
    fig.suptitle("Zone average and each inside monitor (main specification)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")  # fmt: skip
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncols=2, fontsize=9,
               bbox_to_anchor=(0.01, 0.93))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="main")
    args = parser.parse_args()
    with get_engine().connect() as conn:
        params = {"label": args.label}
        est = pd.read_sql(ESTIMATES, conn, params=params)
        weeks = pd.read_sql(WEEKS, conn, params=params, parse_dates=["week_start"])
        plc = pd.read_sql(PLACEBOS, conn, params=params)
    if est.empty:
        raise SystemExit(f"no run labelled '{args.label}'")
    est["start_date"] = pd.to_datetime(est["start_date"])
    zones = zone_order(est)
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "twins": twins(est, weeks, zones), "effects": effects(est, zones),
        "sensitivity": sensitivity(est, zones), "placebos": placebos(est, plc, zones),
        "monitors": monitors(est),
    }  # fmt: skip
    for name, fig in figures.items():
        fig.savefig(OUT / f"{name}.png", facecolor="white")
        plt.close(fig)
        print(f"wrote {OUT / name}.png")


if __name__ == "__main__":
    main()
