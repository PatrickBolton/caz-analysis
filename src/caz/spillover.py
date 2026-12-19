"""Spillover: pooling monitor-level estimates inside, at the edge and outside the zones
(Phase 3; DECISIONS.md 2026-12-18).

Each monitor m (inside a zone, at its edge within 1 km, or outside at 1-5 km) has an
estimate with its own uncertainty from Phase 2. The model:
    effect ~ MvNormal(tau, S R S),  S = diag(s_m), R = 1 on the diagonal, rho_city for
             two monitors of the same zone, 0 otherwise;
    tau_m = mu[ring_m] + sigma_zone * u[zone_m] + sigma_monitor * e_m.
mu[ring]: the mean effect inside, at the edge and outside; u: what monitors of one zone
share; e: the monitor's own deviation. Contrasts: edge - inside and outside - inside.
Reading fixed in advance: displacement of traffic would make edge - inside positive; a
city-wide benefit would make the edge and outside means negative too.

Roadside against background (DECISIONS.md 2026-12-19): with `site_term`, the model adds
beta * (not roadside)_m to tau_m (background and industrial monitors count as not roadside),
so mu[ring] is the roadside mean of each ring and beta = not roadside - roadside. If a zone
works by cutting traffic, roadside falls more, so beta > 0.

Choices agreed before any pooled spillover result was seen: per-monitor estimates (main
specification), s_m = 95% half-width / 1.96, same-city error correlation 0.1 (year 1) or
0.15 (all weeks) measured from the calibration, 0.3 as a sensitivity; priors mu ~
N(0, 5^2), sigma_zone, sigma_monitor ~ HalfNormal(3); no class split.
"""

from dataclasses import dataclass, field

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from sqlalchemy import Engine, text

from caz import pooling as pl  # also sets PyTensor to compile with numba
from caz import zone_panel as zp

RINGS = ("inside", "edge", "outside")
RHO_CITY = {"year1": 0.1, "all": 0.15}  # DECISIONS.md 2026-12-18 (same-city correlation)
RHO_CITY_SENSITIVITY = 0.3


@dataclass(frozen=True)
class Priors:
    mu_sd: float = 5.0
    sigma_zone_sd: float = 3.0
    sigma_monitor_sd: float = 3.0


@dataclass
class SpilloverFit:
    idata: az.InferenceData
    monitors: list[str]
    rings: list[str]  # rings present, in RINGS order
    diagnostics: dict = field(default_factory=dict)


# ---- inputs ---------------------------------------------------------------------------

INPUTS = text("""
    SELECT f.zone_id, f.unit, f.location AS ring, f.n_monitors, e.estimate_id, e.effect,
           e.lower_95, e.upper_95, f.rmspe_pre, e.method_disagrees, f.shift_flagged
    FROM model.zone_runs r JOIN model.zone_fits f USING (run_id)
    JOIN model.zone_estimates e USING (fit_id)
    WHERE r.label = :label AND f.specification = 'main' AND e.window_name = :window
      AND e.status = 'done'
      AND (f.location <> 'inside' OR f.unit <> 'zone' OR f.n_monitors = 1)
""")
SINGLE_INSIDE = text("""
    SELECT DISTINCT a.area_id AS zone_id, a.network || ' ' || a.site_id AS monitor
    FROM aq.site_areas a JOIN panel.site_weekly_normalised w USING (network, site_id)
    WHERE a.area_type = 'zone' AND a.location = 'inside' AND w.label = 'main'
""")
SITES = text("""
    SELECT DISTINCT a.area_id AS zone_id, a.network || ' ' || a.site_id AS monitor,
           a.site_class, a.distance_m
    FROM aq.site_areas a WHERE a.area_type = 'zone'
""")


def monitor_inputs(engine: Engine, label: str = "main", window: str = "year1") -> pd.DataFrame:
    """One row per monitor: zone, ring, effect, s_interval, s_sd, flags, class, distance.
    Inside monitors of single-monitor zones come from the zone fit (the same series)."""
    with engine.connect() as conn:
        est = pd.read_sql(INPUTS, conn, params={"label": label, "window": window})
        placebos = pd.read_sql(pl.PLACEBOS, conn,
                               params={"ids": est["estimate_id"].tolist()})  # fmt: skip
        single = pd.read_sql(SINGLE_INSIDE, conn)
        sites = pd.read_sql(SITES, conn)
    if est.empty:
        raise ValueError(f"no monitor estimates for run '{label}', window {window}")
    est = pl.noise_scales(est, placebos)
    is_zone = est["unit"] == "zone"
    per_zone = single.groupby("zone_id")["monitor"]
    if (per_zone.size().reindex(est.loc[is_zone, "zone_id"]) != 1).any():
        raise ValueError("a single-monitor zone does not have exactly one inside series")
    names = est.loc[is_zone, "zone_id"].map(per_zone.first())
    est["monitor"] = est["unit"].where(~is_zone, names)
    sites = sites.drop_duplicates(["zone_id", "monitor"])
    out = est.merge(sites, on=["zone_id", "monitor"], how="left")
    out["ring"] = pd.Categorical(out["ring"], RINGS, ordered=True)
    out = out.sort_values(["zone_id", "ring", "monitor"]).reset_index(drop=True)
    return out[["zone_id", "monitor", "ring", "effect", "s_interval", "s_sd", "site_class",
                "distance_m", "method_disagrees", "shift_flagged"]]  # fmt: skip


ZONE_STARTS = text("SELECT zone_id, charging_start FROM ref.zones")


def pre_levels(engine: Engine, inputs: pd.DataFrame) -> pd.Series:
    """Each monitor's mean weather-normalised NO2 over its zone's pre-period (the weeks the
    synthetic control matched), for effects as a percentage of the monitor's own level."""
    weeks = zp.calendar()
    starts = pd.read_sql(ZONE_STARTS, engine).set_index("zone_id")["charging_start"]
    levels = {}
    for (zone, ring), group in inputs.groupby(["zone_id", "ring"], observed=True):
        pre_first, pre_end, _ = zp.design_weeks(starts[zone], weeks)
        wide = zp._weekly(engine, zone, str(ring), weeks)
        for monitor in group["monitor"]:
            levels[(zone, monitor)] = float(wide[monitor].iloc[pre_first:pre_end].mean())
    keys = zip(inputs["zone_id"], inputs["monitor"], strict=True)
    return pd.Series([levels[key] for key in keys], index=inputs.index)


def not_roadside(site_class: pd.Series | np.ndarray) -> np.ndarray:
    """1 for background and industrial monitors, 0 for roadside; every class must be known."""
    classes = pd.Series(site_class)
    if classes.isna().any():
        raise ValueError("every monitor needs a site class for the site-type term")
    return (classes != "roadside").to_numpy(dtype=float)


# ---- model ----------------------------------------------------------------------------


def error_correlation(zones: np.ndarray, rho_city: float) -> np.ndarray:
    """R: 1 on the diagonal, rho_city between monitors of the same zone, 0 otherwise."""
    same = zones[:, None] == zones[None, :]
    return np.where(same, rho_city, 0.0) + (1 - rho_city) * np.eye(len(zones))


def build_model(
    effect: np.ndarray,
    s: np.ndarray,
    zones: np.ndarray,
    rings: np.ndarray,
    rho_city: float,
    priors: Priors = Priors(),  # noqa: B008 (frozen dataclass)
    not_roadside: np.ndarray | None = None,
) -> pm.Model:
    """The monitor-level model (see module docstring); rings are names from RINGS. With
    `not_roadside` (1/0 per monitor), the site-type term beta is added."""
    effect, s = np.asarray(effect, float), np.asarray(s, float)
    zones, rings = np.asarray(zones), np.asarray(rings, dtype=object)
    if not (effect.shape == s.shape == zones.shape == rings.shape) or (s <= 0).any():
        raise ValueError("effect, s, zones and rings must have the same length; s > 0")
    if not 0 <= rho_city < 1:
        raise ValueError("rho_city must be in [0, 1)")
    present = [r for r in RINGS if r in set(rings)]
    if "inside" not in present:
        raise ValueError("the contrasts need inside monitors")
    if not_roadside is not None:
        not_roadside = np.asarray(not_roadside, float)
        if not_roadside.shape != effect.shape or len(set(not_roadside)) != 2:
            raise ValueError("not_roadside must match the monitors and contain both types")
    ring_idx = np.array([present.index(r) for r in rings])
    zone_names, zone_idx = np.unique(zones, return_inverse=True)
    with pm.Model(coords={"ring": present, "zone": zone_names}) as model:
        mu = pm.Normal("mu", 0, priors.mu_sd, dims="ring")
        sigma_zone = pm.HalfNormal("sigma_zone", priors.sigma_zone_sd)
        sigma_monitor = pm.HalfNormal("sigma_monitor", priors.sigma_monitor_sd)
        u = pm.Normal("u", 0, 1, dims="zone")
        e = pm.Normal("e", 0, 1, shape=len(effect))
        mean = mu[ring_idx]
        if not_roadside is not None:
            beta = pm.Normal("beta", 0, priors.mu_sd)
            pm.Deterministic("background_minus_roadside", beta)
            mean = mean + beta * not_roadside
        tau = pm.Deterministic("tau", mean + sigma_zone * u[zone_idx] + sigma_monitor * e)
        for k, ring in enumerate(present):
            pm.Deterministic(f"mu_{ring}", mu[k])
            if ring != "inside":
                pm.Deterministic(f"{ring}_minus_inside", mu[k] - mu[0])
        cov = np.outer(s, s) * error_correlation(zones, rho_city)
        pm.MvNormal("effect", mu=tau, cov=cov, observed=effect)
    return model


def fit(
    inputs: pd.DataFrame,
    rho_city: float,
    s_column: str = "s_interval",
    priors: Priors = Priors(),  # noqa: B008
    sampling: pl.Sampling = pl.Sampling(),  # noqa: B008
    site_term: bool = False,
) -> SpilloverFit:
    """Sample the model for one row per monitor (zone_id, monitor, ring, effect, s, and
    site_class if `site_term`)."""
    rings = inputs["ring"].astype(str).to_numpy()
    types = not_roadside(inputs["site_class"]) if site_term else None
    model = build_model(inputs["effect"].to_numpy(), inputs[s_column].to_numpy(),
                        inputs["zone_id"].to_numpy(), rings, rho_city, priors,
                        types)  # fmt: skip
    with model:
        idata = pm.sample(draws=sampling.draws, tune=sampling.tune, chains=sampling.chains,
                          target_accept=sampling.target_accept, random_seed=sampling.seed,
                          cores=sampling.cores, progressbar=False,
                          compute_convergence_checks=False)  # fmt: skip
    present = [r for r in RINGS if r in set(rings)]
    result = SpilloverFit(idata, inputs["monitor"].tolist(), present)
    names = ["mu", "sigma_zone", "sigma_monitor", "u", "e"] + (["beta"] if site_term else [])
    summary = az.summary(idata, var_names=names, kind="diagnostics")
    result.diagnostics = {
        "divergences": int(idata.sample_stats["diverging"].sum()),
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
    }
    return result


QUANTITIES = {
    "mu_inside": "inside the zone, mean effect",
    "mu_edge": "edge (within 1 km), mean effect",
    "mu_outside": "outside (1-5 km), mean effect",
    "edge_minus_inside": "edge minus inside",
    "outside_minus_inside": "outside minus inside",
    "background_minus_roadside": "not roadside minus roadside",
    "sigma_zone": "sd of what a zone's monitors share",
    "sigma_monitor": "sd of a monitor's own deviation",
}


def summarise(result: SpilloverFit, alpha: float = 0.05) -> pd.DataFrame:
    """Posterior mean, sd, central 95% interval, P(< 0) and P(> 0) of each quantity, then
    of each monitor's shrunken effect."""
    post = result.idata.posterior
    rows = []

    def add(name: str, label: str, draws: np.ndarray) -> None:
        lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        rows.append({"quantity": name, "label": label, "mean": draws.mean(),
                     "sd": draws.std(ddof=1), "lower": lo, "upper": hi,
                     "p_negative": float((draws < 0).mean()),
                     "p_positive": float((draws > 0).mean())})  # fmt: skip

    for name, label in QUANTITIES.items():
        if name in post:
            add(name, label, post[name].values.ravel())
    tau = post["tau"].values.reshape(-1, len(result.monitors))
    for k, monitor in enumerate(result.monitors):
        add(f"tau[{monitor}]", f"{monitor}, shrunken effect", tau[:, k])
    return pd.DataFrame(rows)
