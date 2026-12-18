"""Pooling the zone estimates: a two-level Bayesian model (Phase 3; DECISIONS.md 2026-12-18).

Measurement layer: each zone's estimate is its true effect plus noise,
    tau_hat_k ~ Normal(tau_k, s_k^2),
with s_k the zone's own uncertainty from Phase 2. Zone layer: true effects vary
around a mean that depends on the zone's class,
    tau_k ~ Normal(mu + delta * cars_k, sigma_tau^2),
cars_k = 1 if the zone charges private cars (Class D and the Scottish LEZs).

Outputs: mu (average effect of a zone charging commercial vehicles only), mu + delta
(of one also charging cars), delta (the class contrast), sigma_tau (how much true
effects differ between cities), the zones' shrunken effects, and the effect to expect
for a new zone of each kind, tau_new ~ Normal(mu + delta * cars, sigma_tau^2).

Choices agreed before any pooled result was seen:
- s_k = half-width of the zone's 95% placebo interval / 1.96, so that each zone
  enters with exactly the uncertainty that passed the real-data calibration. The
  placebos are heavy-tailed, so their sd is smaller (0.5-0.75 of this); a Student-t
  likelihood with the sd as its spread is the sensitivity check (NU_T below).
- Errors independent across zones (the calibration found no shared error between fake
  zones at the same date); a common correlation RHO_SENSITIVITY is a sensitivity check.
- Priors: mu, delta ~ Normal(0, 5^2) ug/m3, sigma_tau ~ HalfNormal(3); weakly
  informative for effects of a few ug/m3. Prior sensitivity is reported.
"""

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

# PyTensor (PyMC's backend) compiles C with a linker flag (-ld64) that recent macOS
# toolchains reject; numba compiles the model instead (DECISIONS.md 2026-12-18).
# Must be set before PyMC is imported; an explicit PYTENSOR_FLAGS wins.
os.environ.setdefault("PYTENSOR_FLAGS", "mode=NUMBA,cxx=")

import arviz as az  # noqa: E402
import pymc as pm  # noqa: E402

Z95 = 1.959963984540054
NU_T = 5  # Student-t degrees of freedom for the sensitivity (excess kurtosis 6)
RHO_SENSITIVITY = 0.2


@dataclass(frozen=True)
class Priors:
    mu_sd: float = 5.0
    delta_sd: float = 5.0
    sigma_tau_sd: float = 3.0


@dataclass(frozen=True)
class Sampling:
    draws: int = 2000
    tune: int = 2000
    chains: int = 4
    target_accept: float = 0.95
    seed: int = 0
    cores: int | None = None  # None: PyMC's default; 1 inside worker processes


@dataclass
class PooledFit:
    idata: az.InferenceData
    zones: list[str]
    has_cars: bool  # False if no zone charges cars (delta then left out)
    diagnostics: dict = field(default_factory=dict)


# ---- inputs ---------------------------------------------------------------------------

INPUTS = text("""
    SELECT f.zone_id, e.estimate_id, e.effect, e.lower_95, e.upper_95, f.rmspe_pre,
           z.includes_private_cars AS cars, z.country = 'Scotland' AS scottish
    FROM model.zone_runs r JOIN model.zone_fits f USING (run_id)
    JOIN model.zone_estimates e USING (fit_id) JOIN ref.zones z USING (zone_id)
    WHERE r.label = :label AND f.unit = :unit AND f.specification = :specification
      AND e.window_name = :window AND e.status = 'done'
    ORDER BY z.charging_start
""")
PLACEBOS = text("""
    SELECT estimate_id, effect / rmspe_pre AS scaled FROM model.zone_placebos
    WHERE estimate_id = ANY(:ids)
""")


def noise_scales(estimates: pd.DataFrame, placebos: pd.DataFrame) -> pd.DataFrame:
    """Add s_interval (95% half-width / 1.96) and s_sd (RMSPE_pre x sd of the placebos'
    scaled effects) to one row per estimate; placebos: estimate_id, scaled."""
    sd = placebos.groupby("estimate_id")["scaled"].std(ddof=1)
    out = estimates.copy()
    out["s_interval"] = (out["upper_95"] - out["lower_95"]) / 2 / Z95
    out["s_sd"] = out["rmspe_pre"] * out["estimate_id"].map(sd)
    return out


def pooling_inputs(
    engine: Engine,
    label: str = "main",
    specification: str = "main",
    window: str = "year1",
    unit: str = "zone",
) -> pd.DataFrame:
    """One row per zone: effect, interval, s_interval, s_sd, cars, scottish."""
    params = {"label": label, "specification": specification, "window": window, "unit": unit}
    with engine.connect() as conn:
        estimates = pd.read_sql(INPUTS, conn, params=params)
        placebos = pd.read_sql(PLACEBOS, conn,
                               params={"ids": estimates["estimate_id"].tolist()})  # fmt: skip
    if estimates.empty:
        raise ValueError(f"no estimates for {params}")
    out = noise_scales(estimates, placebos)
    if not np.isfinite(out["s_interval"]).all():
        raise ValueError("an estimate has an infinite interval (too few placebos)")
    return out


# ---- model ----------------------------------------------------------------------------


def build_model(
    effect: np.ndarray,
    s: np.ndarray,
    cars: np.ndarray,
    likelihood: str = "normal",
    rho: float = 0.0,
    priors: Priors = Priors(),  # noqa: B008 (frozen dataclass)
) -> pm.Model:
    """The two-level model for K zone estimates (see module docstring).

    likelihood "normal": tau_hat ~ Normal(tau, s) (with a common error correlation rho
    if rho > 0); "t": Student-t with NU_T degrees of freedom whose sd is s (pass the
    placebo sd as s). Zone effects are non-centred (tau = mean + sigma_tau * z), which
    samples well when sigma_tau is near zero.
    """
    effect, s = np.asarray(effect, float), np.asarray(s, float)
    cars = np.asarray(cars, bool)
    if likelihood not in ("normal", "t"):
        raise ValueError("likelihood must be 'normal' or 't'")
    if rho and likelihood != "normal":
        raise ValueError("a correlation is only supported with the normal likelihood")
    if not (effect.shape == s.shape == cars.shape) or (s <= 0).any():
        raise ValueError("effect, s and cars must have the same length; s > 0")
    has_cars = bool(cars.any())
    with pm.Model() as model:
        mu = pm.Normal("mu", 0, priors.mu_sd)
        sigma_tau = pm.HalfNormal("sigma_tau", priors.sigma_tau_sd)
        mean = mu
        if has_cars:
            delta = pm.Normal("delta", 0, priors.delta_sd)
            pm.Deterministic("mu_cars", mu + delta)
            mean = mu + delta * cars
        z = pm.Normal("z", 0, 1, shape=len(effect))
        tau = pm.Deterministic("tau", mean + sigma_tau * z)
        # the effect to expect at a new zone of each kind (posterior predictive)
        pm.Deterministic("tau_new", mu + sigma_tau * pm.Normal("z_new", 0, 1))
        if has_cars:
            pm.Deterministic("tau_new_cars", mu + delta + sigma_tau * pm.Normal("z_new_cars", 0, 1))
        if likelihood == "t":
            scale = s * np.sqrt((NU_T - 2) / NU_T)  # Student-t sd = scale * sqrt(nu/(nu-2))
            pm.StudentT("effect", nu=NU_T, mu=tau, sigma=scale, observed=effect)
        elif rho:
            corr = np.full((len(s), len(s)), rho) + (1 - rho) * np.eye(len(s))
            pm.MvNormal("effect", mu=tau, cov=np.outer(s, s) * corr, observed=effect)
        else:
            pm.Normal("effect", mu=tau, sigma=s, observed=effect)
    return model


def fit(
    inputs: pd.DataFrame,
    s_column: str = "s_interval",
    likelihood: str = "normal",
    rho: float = 0.0,
    priors: Priors = Priors(),  # noqa: B008
    sampling: Sampling = Sampling(),  # noqa: B008
) -> PooledFit:
    """Sample the model for one row per zone (columns zone_id, effect, cars, s_column)."""
    model = build_model(inputs["effect"].to_numpy(), inputs[s_column].to_numpy(),
                        inputs["cars"].to_numpy(), likelihood, rho, priors)  # fmt: skip
    with model:
        idata = pm.sample(draws=sampling.draws, tune=sampling.tune, chains=sampling.chains,
                          target_accept=sampling.target_accept, random_seed=sampling.seed,
                          cores=sampling.cores, progressbar=False,
                          compute_convergence_checks=False)  # fmt: skip
    result = PooledFit(idata, inputs["zone_id"].tolist(), bool(inputs["cars"].any()))
    result.diagnostics = diagnostics(idata)
    return result


def diagnostics(idata: az.InferenceData) -> dict:
    """Sampler health: divergences, largest r-hat, smallest bulk effective sample size."""
    names = [v for v in ("mu", "delta", "sigma_tau", "z") if v in idata.posterior]
    summary = az.summary(idata, var_names=names, kind="diagnostics")
    return {
        "divergences": int(idata.sample_stats["diverging"].sum()),
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
    }


QUANTITIES = {
    "mu": "commercial-only zone, mean effect",
    "mu_cars": "zone charging cars, mean effect",
    "delta": "cars minus commercial-only",
    "sigma_tau": "between-city sd of true effects",
    "tau_new": "new commercial-only zone (predictive)",
    "tau_new_cars": "new zone charging cars (predictive)",
}


def summarise(result: PooledFit, alpha: float = 0.05) -> pd.DataFrame:
    """Posterior mean, sd, central 95% interval and P(< 0) of each quantity, then of
    each zone's shrunken effect."""
    post = result.idata.posterior
    rows = []

    def add(name: str, label: str, draws: np.ndarray) -> None:
        lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        rows.append({"quantity": name, "label": label, "mean": draws.mean(),
                     "sd": draws.std(ddof=1), "lower": lo, "upper": hi,
                     "p_negative": float((draws < 0).mean())})  # fmt: skip

    for name, label in QUANTITIES.items():
        if name in post:
            add(name, label, post[name].values.ravel())
    tau = post["tau"].values.reshape(-1, len(result.zones))
    for k, zone in enumerate(result.zones):
        add(f"tau[{zone}]", f"{zone}, shrunken effect", tau[:, k])
    return pd.DataFrame(rows)
