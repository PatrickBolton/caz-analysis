"""Cross-check caz.synth against independent packages on two zones (DECISIONS.md 2026-12-18).

Refits Tyneside (where the augmented and plain estimates disagree most) and Bristol
(where they agree) with pysyncon (plain and ridge-augmented synthetic control) and
CausalPy (Bayesian synthetic control, PyMC), on exactly the panel our code uses.
This checks the code, not the design: a weakness of the design (e.g. extrapolation)
would be reproduced by the other packages too.

Every package gets the same input: our de-meaned series (each minus its pre-period
mean), on the weeks where the treated series is observed. Our fit leaves out missing
pre-period weeks and our effect is the mean gap over the observed window weeks, so
this is the same problem.

Pass rules, fixed before running:
- plain SCM (pysyncon Synth, identity V): effects within 0.05 ug/m3, weights within 0.01;
- augmented (pysyncon AugSynth at our lambda): effects within 0.1;
- CausalPy posterior mean effect: within 0.3 of our plain SCM (prior and MCMC noise).
pysyncon's own choice of lambda is reported for information (no pass rule), and so is
the posterior *mode* of the same Bayesian model (PyMC directly; CausalPy's model object
does not support find_MAP). With a flat Dirichlet prior the mode is the plain SCM
solution; the posterior mean is not, because plain SCM puts zero weight on most donors
(the edges of the simplex) and a posterior mean cannot sit on an edge. Result of the
first run (2026-12-18): CausalPy missed its rule in one of six rows (Tyneside year 2,
0.312 against 0.3); the mode agreed within 0.015, so the gap is mean against mode,
not a coding error (DECISIONS.md 2026-12-18).

Run from the project root (needs the database and the crosscheck group; ~5 minutes):
    uv run --group crosscheck --env-file .env python scripts/cross_check.py
Writes data/processed/crosscheck/results.csv.
"""

import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from caz import synth
from caz import zone_panel as zp
from caz.db import get_engine

# PyTensor (PyMC's backend) compiles C with a linker flag (-ld64) that recent macOS
# toolchains reject; numba compiles the model instead (DECISIONS.md 2026-12-18)
os.environ.setdefault("PYTENSOR_FLAGS", "mode=NUMBA,cxx=")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "crosscheck"
ZONES = ["tyneside", "bristol"]
TOL_EFFECT = {"plain": 0.05, "augmented": 0.1, "bayesian": 0.3}
TOL_WEIGHT = 0.01  # plain SCM only (augmented weights are compared by effect)
SAMPLE = {"draws": 1000, "tune": 1000, "chains": 4, "random_seed": 1, "progressbar": False}


def problem(zone_id: str, engine) -> dict:
    """The zone's de-meaned design on the weeks where the treated series is observed."""
    panel = zp.zone_panel(engine, zone_id)
    y1, y0 = panel.design_arrays()
    t0 = panel.t0
    d1, d0 = synth.demean(y1, t0), synth.demean(y0, t0)
    observed = ~np.isnan(d1)
    windows = {w: panel.mask(o)[observed] for w, o in panel.windows().items()}
    return {
        "panel": panel, "y1": y1, "y0": y0, "t0": t0, "d1": d1[observed],
        "d0": d0[:, observed], "n_pre": int(observed[:t0].sum()), "windows": windows,
        "donors": list(panel.donors.columns),
    }  # fmt: skip


def effects(weights: np.ndarray, p: dict) -> dict[str, float]:
    """Mean gap (treated minus weighted donors) over each window."""
    gap = p["d1"] - weights @ p["d0"]
    return {w: float(gap[m].mean()) for w, m in p["windows"].items()}


def ours(p: dict) -> dict:
    out = {}
    for method in ("scm", "augmented"):
        fit = synth.fit_demeaned(p["y1"], p["y0"], p["t0"], method)
        mask_effects = {w: fit.effect(p["panel"].mask(o)) for w, o in p["panel"].windows().items()}
        out[method] = {"weights": fit.weights, "lam": fit.lam, "effects": mask_effects}
    return out


def pysyncon_fits(p: dict, lam: float) -> dict:
    from pysyncon import AugSynth, Dataprep, Synth

    n_pre, donors = p["n_pre"], p["donors"]
    x0 = pd.DataFrame(p["d0"][:, :n_pre].T, columns=donors)  # weeks x donors
    x1 = pd.Series(p["d1"][:n_pre], name="treated")
    # Synth divides each predictor (week) by its sd across units before applying V; V =
    # sd^2 undoes that, so every week counts equally, as in caz.synth
    sd = pd.concat([x0, x1], axis=1).std(axis=1).to_numpy()
    plain = Synth()
    plain.fit(X0=x0, X1=x1, Z0=x0, Z1=x1, custom_V=sd**2)
    w_plain = plain.W.reindex(donors).to_numpy() if hasattr(plain.W, "reindex") else plain.W

    times = np.arange(p["d1"].size)
    wide = pd.DataFrame(p["d0"].T, columns=donors).assign(treated=p["d1"], time=times)
    long = wide.melt(id_vars="time", var_name="unit", value_name="y")
    prep = Dataprep(
        foo=long, predictors=[], predictors_op="mean", dependent="y", unit_variable="unit",
        time_variable="time", treatment_identifier="treated", controls_identifier=donors,
        time_predictors_prior=times[:n_pre], time_optimize_ssr=times[:n_pre],
    )  # fmt: skip
    aug = AugSynth()
    aug.fit(prep, lambda_=lam, use_covariates=False)
    aug_cv = AugSynth()
    aug_cv.fit(prep, use_covariates=False)
    return {
        "plain": np.asarray(w_plain, dtype=float),
        "augmented": np.asarray(aug.W, dtype=float),
        "augmented_own_lambda": (np.asarray(aug_cv.W, dtype=float), float(aug_cv.lambda_)),
        "plain_aug_start": np.asarray(aug.synw, dtype=float),
    }


def causalpy_fit(p: dict) -> tuple:
    """Posterior draws of the weights (draws x donors)."""
    import arviz as az
    import causalpy as cp

    n_pre, donors = p["n_pre"], p["donors"]
    data = pd.DataFrame(p["d0"].T, columns=donors).assign(treated=p["d1"])
    model = cp.pymc_models.WeightedSumFitter(sample_kwargs=SAMPLE)
    result = cp.SyntheticControl(data, treatment_time=n_pre, control_units=donors,
                                 treated_units=["treated"], model=model)  # fmt: skip
    beta = result.model.idata.posterior["beta"]
    beta = beta.stack(sample=("chain", "draw")).transpose("sample", ...).squeeze()
    rhat = float(az.rhat(result.model.idata, var_names=["beta"])["beta"].max())
    return np.asarray(beta.values, dtype=float), rhat


def posterior_mode(p: dict) -> np.ndarray:
    """Weights at the posterior mode of CausalPy's model (Dirichlet(1) weights,
    HalfNormal(1) noise sd, Normal likelihood), fitted with PyMC directly."""
    import pymc as pm

    n_pre, n_donors = p["n_pre"], len(p["donors"])
    with pm.Model():
        beta = pm.Dirichlet("beta", a=np.ones(n_donors))
        sigma = pm.HalfNormal("sigma", 1)
        pm.Normal("y", mu=p["d0"][:, :n_pre].T @ beta, sigma=sigma, observed=p["d1"][:n_pre])
        mode = pm.find_MAP(progressbar=False, maxeval=50000)
    return np.asarray(mode["beta"], dtype=float)


def main() -> None:
    logging.getLogger("pymc").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    engine = get_engine()
    rows, checks = [], []
    for zone_id in ZONES:
        t_start = time.time()
        p = problem(zone_id, engine)
        mine = ours(p)
        lam = mine["augmented"]["lam"]
        # sanity: our effects recomputed on the observed-week problem are the same numbers
        for method in ("scm", "augmented"):
            again = effects(mine[method]["weights"], p)
            assert all(abs(again[w] - mine[method]["effects"][w]) < 1e-9 for w in again)
        ps = pysyncon_fits(p, lam)
        draws, rhat = causalpy_fit(p)
        w_bayes = draws.mean(axis=0)
        effect_draws = np.array([list(effects(w, p).values()) for w in draws[::10]])
        wins = list(p["windows"])
        lo, hi = np.quantile(effect_draws, [0.025, 0.975], axis=0)

        compare = {
            ("plain", "pysyncon Synth"): ("scm", ps["plain"]),
            ("augmented", "pysyncon AugSynth (our lambda)"): ("augmented", ps["augmented"]),
            ("bayesian", "CausalPy WeightedSumFitter"): ("scm", w_bayes),
        }
        for (kind, package), (ref, w) in compare.items():
            theirs = effects(w, p)
            for k, win in enumerate(wins):
                diff = theirs[win] - mine[ref]["effects"][win]
                row = {"zone": zone_id, "check": kind, "package": package, "window": win,
                       "ours": mine[ref]["effects"][win], "theirs": theirs[win], "diff": diff,
                       "tolerance": TOL_EFFECT[kind]}  # fmt: skip
                if kind == "bayesian":
                    row |= {"theirs_low": lo[k], "theirs_high": hi[k]}
                rows.append(row)
        w_mode = posterior_mode(p)
        for win, value in effects(w_mode, p).items():
            rows.append({"zone": zone_id, "check": "info", "package":
                         "PyMC, same Bayesian model, posterior mode", "window": win,
                         "ours": mine["scm"]["effects"][win], "theirs": value,
                         "diff": value - mine["scm"]["effects"][win],
                         "tolerance": np.nan})  # fmt: skip
        w_own, lam_own = ps["augmented_own_lambda"]
        for win, value in effects(w_own, p).items():
            rows.append({"zone": zone_id, "check": "info", "package":
                         f"pysyncon AugSynth (own lambda {lam_own:.3g}; ours {lam:.3g})",
                         "window": win, "ours": mine["augmented"]["effects"][win],
                         "theirs": value, "diff": value - mine["augmented"]["effects"][win],
                         "tolerance": np.nan})  # fmt: skip
        checks.append({
            "zone": zone_id, "n_donors": len(p["donors"]), "n_pre_weeks": p["n_pre"],
            "lambda": lam,
            "max_dw_plain": float(np.abs(ps["plain"] - mine["scm"]["weights"]).max()),
            "max_dw_aug_start": float(np.abs(ps["plain_aug_start"]
                                             - mine["scm"]["weights"]).max()),
            "max_dw_augmented": float(np.abs(ps["augmented"]
                                             - mine["augmented"]["weights"]).max()),
            "max_dw_bayes": float(np.abs(w_bayes - mine["scm"]["weights"]).max()),
            "max_dw_bayes_mode": float(np.abs(w_mode - mine["scm"]["weights"]).max()),
            "bayes_max_rhat": rhat,
            "seconds": time.time() - t_start,
        })  # fmt: skip
        print(f"{zone_id} done ({time.time() - t_start:.0f} s)", flush=True)

    results, weights = pd.DataFrame(rows), pd.DataFrame(checks)
    results["pass"] = np.where(results["check"] == "info", "",
                               np.where(results["diff"].abs() <= results["tolerance"],
                                        "ok", "FAIL"))  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    weights.to_csv(OUT / "weights.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print("\nEffects (ug/m3; ours = caz.synth on the same panel):")
    print(results.round(3).to_string(index=False))
    print("\nLargest weight difference per donor (plain-SCM rule: within "
          f"{TOL_WEIGHT}):")  # fmt: skip
    print(weights.round(4).to_string(index=False))
    failed = (results["pass"] == "FAIL").sum() + (weights["max_dw_plain"] > TOL_WEIGHT).sum()
    print(f"\n{'All checks pass.' if failed == 0 else f'{failed} check(s) FAILED.'}")


if __name__ == "__main__":
    main()
