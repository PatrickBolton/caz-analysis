"""Simulation test of the zone design, with noise sized from the real control series.

Why: the first simulation (independent noise) passed while jackknife+ intervals failed
on real data, so it tested the code, not the assumptions (DECISIONS.md 2026-12-15).
Here the panels copy the features of the real weather-normalised control series:
- common factors: the leading principal components of the real series (the national
  pattern: trend, season, COVID), with site loadings drawn like the real ones;
- level differences between sites (de-meaning must cope);
- persistent site noise: AR(1) with each real site's persistence and size
  (weekly correlation about 0.93);
- slow drift beyond AR(1), as estimated (and a stress scenario with more);
- the real gap patterns of the control sites, filled and screened by the same
  donor rules (caz.zone_panel);
- scenarios: realistic; one dominant donor; a 3-monitor average as the treated
  unit; extra drift.
Each simulated panel goes through caz.zone_panel.build_panel and
caz.zone_effects.estimate, the code used for the real zones, and the replication's
jackknife+ is computed on the same data (it must fail: DECISIONS.md 2026-12-17).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from caz import synth
from caz import zone_panel as zp
from caz.zone_effects import NoEstimateError, estimate

K_FACTORS = 3  # explain 98% of the real weekly variation (the first alone 95%)
BLOCK = 52  # weeks per block when measuring slow drift
STRESS_DRIFT_SD = 0.085  # weekly random-walk step: adds ~0.5 ug/m3 sd to yearly changes
N_CONTROLS = 48  # as in the real control cities
N_CITIES = 12
START_RANGE = (300, 460)
TREATED_MIN_SHARE = 0.75
REPLICATION_PRE_WEEKS = 20  # first post week index: real zones start in weeks ~300-440
NOISE_FILE = Path(__file__).resolve().parents[2] / "data" / "reference" / "simulation_noise.json"

SCENARIOS = {
    "realistic": {},
    "dominant_donor": {"dominant": True},
    "inside_average": {"n_inside": 3},
    "drift": {"drift_sd": STRESS_DRIFT_SD},
}


@dataclass
class NoiseModel:
    factors: np.ndarray  # (T, K) common factor series on the zone_panel calendar
    loadings: np.ndarray  # (S, K) the complete real sites' loadings
    levels: np.ndarray  # (S,) their mean levels, ug/m3
    rho: np.ndarray  # (S,) AR(1) persistence of their residuals
    sigma: np.ndarray  # (S,) AR(1) innovation sd, ug/m3
    drift_sd: float  # weekly random-walk step beyond AR(1), ug/m3
    missing: np.ndarray  # (N, T) bool: gap patterns of all real control sites

    def to_json(self, path: Path) -> None:
        data = {
            "about": "Estimated by scripts/simulation_parameters.py from the weather-"
            "normalised weekly control series (caz.simulate.estimate_noise_model).",
            "factors": self.factors.round(4).tolist(),
            "loadings": self.loadings.round(4).tolist(),
            "levels": self.levels.round(3).tolist(),
            "rho": self.rho.round(4).tolist(),
            "sigma": self.sigma.round(4).tolist(),
            "drift_sd": round(self.drift_sd, 5),
            "missing": ["".join("1" if m else "0" for m in row) for row in self.missing],
        }
        path.write_text(json.dumps(data) + "\n")

    @classmethod
    def from_json(cls, path: Path = NOISE_FILE) -> "NoiseModel":
        d = json.loads(path.read_text())
        missing = np.array([[c == "1" for c in row] for row in d["missing"]])
        return cls(np.array(d["factors"]), np.array(d["loadings"]), np.array(d["levels"]),
                   np.array(d["rho"]), np.array(d["sigma"]), d["drift_sd"], missing)  # fmt: skip


def ar1(rho: np.ndarray, sigma: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
    """(n, t) AR(1) series with persistence rho and innovation sd sigma (each (n,)),
    started from the stationary distribution."""
    out = np.empty((len(rho), t))
    out[:, 0] = rng.normal(0, sigma / np.sqrt(1 - rho**2))
    eps = rng.normal(0, 1, (len(rho), t)) * sigma[:, None]
    for k in range(1, t):
        out[:, k] = rho * out[:, k - 1] + eps[:, k]
    return out


def _yearly_change_var(r: np.ndarray) -> np.ndarray:
    """Variance of the change between consecutive 52-week block means, per column."""
    nb = r.shape[0] // BLOCK
    means = r[: nb * BLOCK].reshape(nb, BLOCK, -1).mean(axis=1)
    return np.var(np.diff(means, axis=0), axis=0)


def estimate_noise_model(controls: pd.DataFrame, k: int = K_FACTORS, seed: int = 0) -> NoiseModel:
    """Fit the noise model to weekly control series (weeks x sites, with gaps).

    Sites with >= 90% valid weeks over the whole calendar are filled
    (zp.fill_from_other_donors) and used for factors, loadings and AR(1) noise.
    Drift: the variance of yearly-mean changes beyond what the fitted AR(1) noise
    gives (by simulation), turned into a random-walk step sd; 0 if there is none.
    """
    complete = controls.loc[:, controls.notna().mean() >= zp.MIN_DONOR_SHARE]
    filled, _ = zp.fill_from_other_donors(complete)
    filled = filled.loc[:, ~filled.isna().any()]
    x = filled.to_numpy()
    levels = x.mean(axis=0)
    u, s, vt = np.linalg.svd(x - levels, full_matrices=False)
    factors, loadings = u[:, :k] * s[:k], vt[:k].T
    scale = np.sqrt(np.mean(loadings**2, axis=0))  # loadings of typical size 1
    factors, loadings = factors * scale, loadings / scale
    resid = x - levels - factors @ loadings.T
    rho = np.array([np.corrcoef(r[:-1], r[1:])[0, 1] for r in resid.T])
    sigma = resid.std(axis=0) * np.sqrt(1 - rho**2)
    rng = np.random.default_rng(seed)
    simulated = np.mean([_yearly_change_var(ar1(rho, sigma, len(x), rng).T) for _ in range(50)],
                        axis=0)  # fmt: skip
    excess = np.median(_yearly_change_var(resid) - simulated)
    per_step = (2 * BLOCK**2 + 1) / (3 * BLOCK)  # random walk: var of block-mean changes / d^2
    drift_sd = float(np.sqrt(max(0.0, excess) / per_step))
    return NoiseModel(factors, loadings, levels, rho, sigma, drift_sd,
                      controls.isna().to_numpy().T)  # fmt: skip


def simulate_series(
    model: NoiseModel,
    rng: np.random.Generator,
    effect: float,
    start: int,
    n_inside: int = 1,
    dominant: bool = False,
    drift_sd: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(inside monitors, control sites, control cities) on the zone_panel calendar.

    Controls: N_CONTROLS sites with loadings drawn from a normal fitted to the real
    loadings, real levels, AR(1) noise sized like a random real site, drift, and the
    real control sites' gap patterns (shuffled). Treated: `n_inside` monitors sharing
    one set of loadings (a donor's, if `dominant`), a level above every donor,
    independent noise, gap patterns of random real sites with >= 75% of weeks, and
    `effect` from `start`.
    """
    weeks = zp.calendar()
    t = len(weeks)
    drift_sd = model.drift_sd if drift_sd is None else drift_sd
    mean, cov = model.loadings.mean(axis=0), np.cov(model.loadings.T)

    def noise(n: int) -> np.ndarray:
        pick = rng.integers(len(model.rho), size=n)
        walk = np.cumsum(rng.normal(0, drift_sd, (n, t)), axis=1) if drift_sd > 0 else 0
        return ar1(model.rho[pick], model.sigma[pick], t, rng) + walk

    lam = rng.multivariate_normal(mean, cov, N_CONTROLS)
    levels = rng.choice(model.levels, N_CONTROLS) + rng.normal(0, 2, N_CONTROLS)
    y0 = levels[:, None] + lam @ model.factors.T + noise(N_CONTROLS)
    masks = model.missing[rng.permutation(len(model.missing))[:N_CONTROLS]]
    y0[masks] = np.nan
    names = [f"c{j:02d}" for j in range(N_CONTROLS)]
    controls = pd.DataFrame(y0.T, index=weeks, columns=names)
    cities = pd.Series([f"city{j % N_CITIES}" for j in range(N_CONTROLS)], index=names)

    if dominant:  # copy the loadings of the control site with the fewest gaps
        treated_lam = lam[int(np.argmin(masks.sum(axis=1)))]
    else:
        treated_lam = rng.multivariate_normal(mean, cov)
    level = levels.max() + 5
    y1 = level + treated_lam @ model.factors.T + noise(n_inside)
    y1[:, start:] += effect
    # gap patterns of real sites with >= 75% of weeks (inside monitors are "usable")
    fuller = model.missing[model.missing.mean(axis=1) <= 1 - TREATED_MIN_SHARE]
    y1[fuller[rng.integers(len(fuller), size=n_inside)]] = np.nan
    monitors = pd.DataFrame(y1.T, index=weeks, columns=[f"m{i}" for i in range(n_inside)])
    return monitors, controls, cities


def run_once(model: NoiseModel, scenario: str, effect: float, seed: int) -> dict:
    """One simulated zone through the real pipeline; returns the estimate and jackknife+."""
    rng = np.random.default_rng(seed)
    weeks = zp.calendar()
    start = int(rng.integers(*START_RANGE))
    monitors, controls, cities = simulate_series(model, rng, effect, start,
                                                 **SCENARIOS[scenario])  # fmt: skip
    panel = zp.build_panel("sim", "charging_start", weeks[start].date(), weeks, monitors,
                           controls, cities)  # fmt: skip
    try:
        est = estimate(panel, "year1", "scm", dependence=scenario == "dominant_donor")
    except NoEstimateError:  # the treated monitor's gap pattern hides most of year 1
        return {"scenario": scenario, "true_effect": effect, "seed": seed, "start": start,
                "estimated": False}  # fmt: skip
    # the replication's method on the same data: levels, ridge-augmented, jackknife+
    y1, y0 = panel.design_arrays()
    keep = ~np.isnan(y1)
    t0 = int(keep[: panel.t0].sum())
    mask = panel.mask(panel.windows()["year1"])[keep]
    jk_fit = synth.fit(y1[keep], y0[:, keep], t0)
    jk = synth.average_effect(jk_fit, y1[keep], mask)
    # ... and in the replication's own setting: 20 pre weeks (Liu et al. 2023)
    short = slice(t0 - REPLICATION_PRE_WEEKS, None)
    jk20_fit = synth.fit(y1[keep][short], y0[:, keep][:, short], REPLICATION_PRE_WEEKS)
    jk20 = synth.average_effect(jk20_fit, y1[keep][short], mask[short])
    inf = est.inference
    out = {
        "scenario": scenario, "true_effect": effect, "seed": seed, "start": start,
        "estimated": True, "n_donors": est.n_donors, "n_placebos": inf.n_placebos,
        "effect": inf.effect, "lower": inf.lower, "upper": inf.upper, "p": inf.p,
        "rmspe_pre": inf.rmspe_pre, "jk_effect": jk.absolute, "jk_lower": jk.lower,
        "jk_upper": jk.upper, "jk20_lower": jk20.lower, "jk20_upper": jk20.upper,
    }  # fmt: skip
    if est.dependence is not None:
        out |= {"j_eff": est.dependence.j_eff, "fragile": est.dependence.fragile}
    return out


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Per scenario and true effect: bias, RMSE, coverage, rejection rate, jackknife+.

    Over the runs with an estimate; `no_estimate` counts the others.
    """
    skipped = (~results["estimated"]).groupby([results["scenario"], results["true_effect"]]).sum()
    results = results[results["estimated"]]
    r = results.assign(
        error=results["effect"] - results["true_effect"],
        covered=(results["lower"] <= results["true_effect"])
        & (results["true_effect"] <= results["upper"]),
        rejected=results["p"] < 0.05,
        jk_covered=(results["jk_lower"] <= results["true_effect"])
        & (results["true_effect"] <= results["jk_upper"]),
        jk20_covered=(results["jk20_lower"] <= results["true_effect"])
        & (results["true_effect"] <= results["jk20_upper"]),
        width=results["upper"] - results["lower"],
    )
    g = r.groupby(["scenario", "true_effect"])
    return pd.DataFrame({
        "runs": g.size(),
        "no_estimate": skipped,
        "bias": g["error"].mean(),
        "rmse": g["error"].apply(lambda e: float(np.sqrt(np.mean(e**2)))),
        "coverage": g["covered"].mean(),
        "rejection_rate": g["rejected"].mean(),
        "width": g["width"].median(),
        "jk_coverage": g["jk_covered"].mean(),
        "jk20_coverage": g["jk20_covered"].mean(),
        "donors": g["n_donors"].median(),
        "placebos": g["n_placebos"].median(),
    }).reset_index()  # fmt: skip
