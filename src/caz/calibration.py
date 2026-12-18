"""Real-data placebo calibration of the zone design, and the augmentation rule.

Calibration: each control site in turn plays a zone that did nothing. It is treated
at each real zone's start date, with the control sites of the other cities as donors
(as for a real zone, whose own city supplies no donors), and run through
caz.zone_panel.build_panel and caz.zone_effects.estimate. The true effect is zero, so
the intervals should cover zero at least 92% of the time and the p-values should be
roughly uniform (DECISIONS.md 2026-12-17). Unlike the simulation, nothing here is
modelled: the noise, drift and site changes are the real ones.

Fake zones overlap (one site at nearby dates gives nearly the same estimate; donors
are shared), so the results are not independent: uncertainty is by a bootstrap over
sites.

Augmentation rule: ridge augmentation becomes the default if more than a third of
the zones' average inside series fit their pre-period worse than the 90th percentile
of their placebo sites. Uses pre-period fits only; no effect is returned.

Method-disagreement thresholds: at the fake zones the true effect is zero, so how far
the augmented and plain estimates of the same fake zone fall apart shows how much the
weighting alone can move an estimate. A real zone's estimates are flagged when they
differ by more than the 95th percentile of that (DECISIONS.md 2026-12-18).
"""

import datetime as dt

import numpy as np
import pandas as pd

from caz.inference import placebos_in_space
from caz.synth import fit_demeaned
from caz.zone_effects import NoEstimateError, estimate
from caz.zone_panel import ZonePanel, build_panel, design_weeks

TREATED_MIN_PRE_SHARE = 0.75  # a fake zone's site needs 75% valid pre-period weeks
MIN_COVERAGE = 0.92  # DECISIONS.md 2026-12-17
AUGMENT_PERCENTILE = 0.9
AUGMENT_SHARE = 1 / 3
N_BOOT = 2000
METHOD_GAP_QUANTILE = 0.95


def fake_zone_panel(
    site: str,
    start_date: dt.date,
    controls: pd.DataFrame,
    cities: pd.Series,
    weeks: pd.DatetimeIndex,
) -> ZonePanel:
    """Control `site` as a zone starting on `start_date`; donors from other cities."""
    same_city = [name for name in controls.columns if cities[name] == cities[site]]
    return build_panel(f"fake {site}", "charging_start", start_date, weeks,
                       controls[[site]], controls.drop(columns=same_city), cities)  # fmt: skip


def fake_zones(
    controls: pd.DataFrame, start_dates: list[dt.date], weeks: pd.DatetimeIndex
) -> list[tuple[str, dt.date]]:
    """(site, start date) pairs where the site has enough pre-period data to play a zone
    (like a real zone's usable inside monitor)."""
    out = []
    for start_date in start_dates:
        pre_first, pre_end, _ = design_weeks(start_date, weeks)
        share = controls.iloc[pre_first:pre_end].notna().mean()
        out += [(site, start_date) for site in share.index[share >= TREATED_MIN_PRE_SHARE]]
    return out


def calibrate_one(
    site: str,
    start_date: dt.date,
    controls: pd.DataFrame,
    cities: pd.Series,
    weeks: pd.DatetimeIndex,
    method: str = "scm",
) -> list[dict]:
    """One fake zone, every post window it has: effect, interval, p (true effect 0)."""
    panel = fake_zone_panel(site, start_date, controls, cities, weeks)
    rows = []
    for window in panel.windows():
        row = {"site": site, "city": cities[site], "start_date": start_date,
               "window": window, "method": method}  # fmt: skip
        try:
            est = estimate(panel, window, method, dependence=False)
        except NoEstimateError:
            rows.append(row | {"estimated": False})
            continue
        inf = est.inference
        rows.append(row | {
            "estimated": True, "effect": inf.effect, "lower": inf.lower, "upper": inf.upper,
            "p": inf.p, "rmspe_pre": inf.rmspe_pre, "n_donors": est.n_donors,
            "n_placebos": inf.n_placebos,
        })  # fmt: skip
    return rows


def _site_bootstrap(values: pd.Series, sites: pd.Series, rng: np.random.Generator) -> tuple:
    """95% interval of a mean, resampling whole sites (fake zones of one site are alike)."""
    groups = [g.to_numpy() for _, g in values.groupby(sites.to_numpy())]
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    draws = rng.integers(len(groups), size=(N_BOOT, len(groups)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def summarise(results: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Per method and window: coverage of zero, rejection rates, p-value deciles."""
    rng = np.random.default_rng(seed)
    rows = []
    done = results[results["estimated"]]
    for (method, window), g in done.groupby(["method", "window"], sort=False):
        covered = (g["lower"] <= 0) & (0 <= g["upper"])
        low, high = _site_bootstrap(covered.astype(float), g["site"], rng)
        deciles = np.histogram(g["p"], bins=np.linspace(0, 1, 11))[0] / len(g)
        rows.append({
            "method": method, "window": window, "fake_zones": len(g),
            "sites": g["site"].nunique(), "no_estimate": int((~results["estimated"]
                & (results["method"] == method) & (results["window"] == window)).sum()),
            "coverage": covered.mean(), "coverage_low": low, "coverage_high": high,
            "p_below_0.05": (g["p"] < 0.05).mean(), "p_below_0.10": (g["p"] < 0.10).mean(),
            "mean_p": g["p"].mean(), "p_deciles": " ".join(f"{d:.2f}" for d in deciles),
            "median_width": (g["upper"] - g["lower"]).median(),
            "mean_effect": g["effect"].mean(), "sd_effect": g["effect"].std(),
        })  # fmt: skip
    return pd.DataFrame(rows)


def pre_fit_check(panel: ZonePanel, method: str = "scm") -> dict:
    """The treated unit's pre-period RMSPE against its placebo sites' (in space).

    Returns pre-period quantities only (no effect), for the augmentation rule.
    """
    y1, y0 = panel.design_arrays()
    window = panel.mask(panel.windows()["year1"])
    treated = fit_demeaned(y1, y0, panel.t0, method).rmspe_pre
    labels = list(panel.donors.columns)
    placebo = np.array([p.rmspe_pre for p in placebos_in_space(y0, panel.t0, window, labels,
                                                                method)])  # fmt: skip
    p90 = float(np.quantile(placebo, AUGMENT_PERCENTILE))
    return {
        "zone_id": panel.zone_id, "rmspe_pre": treated,
        "placebo_median": float(np.median(placebo)), "placebo_p90": p90,
        "percentile": float(np.mean(placebo < treated)), "poor_fit": bool(treated > p90),
    }  # fmt: skip


def augmentation_needed(checks: pd.DataFrame) -> bool:
    """The pre-registered rule: more than a third of the zones fit poorly."""
    return bool(checks["poor_fit"].mean() > AUGMENT_SHARE)


def method_gap_thresholds(results: pd.DataFrame) -> dict[str, float]:
    """Per window: the 95th percentile of |augmented - plain| over fake zones where both
    methods gave an estimate (calibration results; true effect zero)."""
    done = results[results["estimated"]]
    paired = done.pivot_table(index=["site", "start_date", "window"], columns="method",
                              values="effect").dropna(subset=["scm", "augmented"])  # fmt: skip
    gap = (paired["augmented"] - paired["scm"]).abs()
    return {w: float(g.quantile(METHOD_GAP_QUANTILE)) for w, g in gap.groupby(level="window")}
