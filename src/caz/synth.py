"""Ridge-augmented synthetic control (Ben-Michael, Feller & Rothstein 2021, JASA).

One treated unit, J donors, T periods of which the first T0 are before treatment.
1. Synthetic control (SCM) weights w: non-negative, summing to 1, chosen so the
   weighted donors best match the treated unit before treatment.
2. Ridge augmentation: SCM rarely matches exactly. A ridge regression across
   donors, from pre-treatment outcomes, corrects the remaining imbalance:
       w_aug = w + (X1 - X0' w)' (X0c' X0c + lambda I)^-1 X0c'
   where X0c are the donors' pre-treatment outcomes centred across donors.
   The weights may then be slightly negative (mild extrapolation).
3. The counterfactual for the treated unit is sum_j w_aug_j Y_jt; the effect at
   time t is Y_1t minus it.
lambda is chosen by rolling-origin cross-validation over the last pre-treatment
periods. Intervals use the time jackknife+ (as in augsynth's "jackknife+"): refit
leaving out one pre-treatment period at a time, and widen each refit's effect
estimate by its error on the period it left out.

The project's own design (DECISIONS.md 2026-12-15 and 2026-12-17) uses
fit_demeaned: every series minus its pre-treatment mean, then plain SCM weights
(default), equal weights (difference-in-differences, a cross-check) or ridge
augmentation (lambda over the last 52 pre periods). The functions above it
(`fit`, `average_effect`, jackknife+) are the replication's, kept unchanged.

Written here rather than imported: the R package augsynth (used by Liu et al.
2023) has no maintained Python equivalent; see docs/DECISIONS.md.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

N_CV_PERIODS = 5  # last pre-treatment periods used to choose lambda
LAMBDA_GRID_SIZE = 20


def scm_weights(x1: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """SCM weights: argmin ||x1 - x0' w||^2 subject to w >= 0, sum(w) = 1.

    x1: (T0,) treated pre-treatment outcomes; x0: (J, T0) donors'.
    Solved exactly with non-negative least squares (an active-set method, no
    iteration limit to hit); the sum-to-one condition is an extra equation with
    a weight so large that it holds to ~1e-9, then the weights are rescaled.
    """
    a = x0.T  # (T0, J)
    big = 1e4 * max(float(np.abs(a).max()), 1.0)
    a_aug = np.vstack([a, np.full((1, a.shape[1]), big)])
    b_aug = np.append(x1, big)
    w, _ = nnls(a_aug, b_aug, maxiter=50 * a.shape[1])
    if w.sum() <= 0:
        raise RuntimeError("SCM weights: no feasible solution")
    return w / w.sum()


def ridge_augmented_weights(x1: np.ndarray, x0: np.ndarray, lam: float) -> np.ndarray:
    """Ridge ASCM weights (see module docstring); x1: (T0,), x0: (J, T0)."""
    w = scm_weights(x1, x0)
    x0c = x0 - x0.mean(axis=0)  # centre each period across donors
    x1c = x1 - x0.mean(axis=0)
    gram = x0c.T @ x0c + lam * np.eye(x0.shape[1])
    imbalance = x1c - x0c.T @ w
    return w + x0c @ np.linalg.solve(gram, imbalance)


def lambda_grid(x0: np.ndarray) -> np.ndarray:
    """Candidate ridge penalties, scaled to the donors' pre-treatment variation."""
    x0c = x0 - x0.mean(axis=0)
    top = np.linalg.eigvalsh(x0c.T @ x0c).max()
    return top * np.geomspace(1e-4, 10, LAMBDA_GRID_SIZE)


def choose_lambda(x1: np.ndarray, x0: np.ndarray, n_periods: int = N_CV_PERIODS) -> float:
    """lambda with the smallest error predicting each of the last `n_periods`
    pre-treatment periods from the periods before it."""
    t0 = len(x1)
    holdouts = range(max(t0 - n_periods, 2), t0)
    grid = lambda_grid(x0)
    errors = []
    for lam in grid:
        sq = [(x1[k] - ridge_augmented_weights(x1[:k], x0[:, :k], lam) @ x0[:, k]) ** 2
              for k in holdouts]  # fmt: skip
        errors.append(np.mean(sq))
    return float(grid[int(np.argmin(errors))])


@dataclass
class SynthResult:
    weights: np.ndarray  # (J,) ridge-augmented donor weights
    scm_weights: np.ndarray  # (J,) plain SCM weights, for reporting
    lam: float
    synthetic: np.ndarray  # (T,) counterfactual for the treated unit
    gap: np.ndarray  # (T,) treated minus synthetic
    loo_synthetic: np.ndarray  # (T0, T) counterfactuals refitted without each pre period
    loo_residual: np.ndarray  # (T0,) |error| on the left-out pre period
    t0: int


def fit(y1: np.ndarray, y0: np.ndarray, t0: int, lam: float | None = None) -> SynthResult:
    """Ridge ASCM for treated series y1 (T,) and donors y0 (J, T); the first t0 are pre."""
    x1, x0 = y1[:t0], y0[:, :t0]
    if np.isnan(y1).any() or np.isnan(y0).any():
        raise ValueError("series must have no missing values (impute or drop units first)")
    lam = choose_lambda(x1, x0) if lam is None else lam
    weights = ridge_augmented_weights(x1, x0, lam)
    synthetic = weights @ y0

    loo_synthetic = np.empty((t0, len(y1)))
    loo_residual = np.empty(t0)
    for t in range(t0):  # time jackknife+: leave one pre period out
        keep = np.arange(t0) != t
        w_t = ridge_augmented_weights(x1[keep], x0[:, keep], lam)
        loo_synthetic[t] = w_t @ y0
        loo_residual[t] = abs(y1[t] - loo_synthetic[t, t])
    return SynthResult(
        weights=weights,
        scm_weights=scm_weights(x1, x0),
        lam=lam,
        synthetic=synthetic,
        gap=y1 - synthetic,
        loo_synthetic=loo_synthetic,
        loo_residual=loo_residual,
        t0=t0,
    )


@dataclass
class Effect:
    absolute: float  # mean of treated - synthetic over the window (units of y)
    lower: float  # 95% jackknife+ interval
    upper: float
    percent: float  # absolute / mean synthetic * 100, as in Liu et al. (2023)
    percent_lower: float
    percent_upper: float


def average_effect(result: SynthResult, y1: np.ndarray, window: np.ndarray, alpha: float = 0.05):
    """Average effect over the periods selected by boolean `window` (post-treatment)."""
    effect = float(result.gap[window].mean())
    base = float(result.synthetic[window].mean())
    # each leave-one-out refit gives an effect; widen it by that refit's held-out error
    loo_effects = (y1[window] - result.loo_synthetic[:, window]).mean(axis=1)
    lower = float(np.quantile(loo_effects - result.loo_residual, alpha / 2))
    upper = float(np.quantile(loo_effects + result.loo_residual, 1 - alpha / 2))
    return Effect(
        absolute=effect,
        lower=lower,
        upper=upper,
        percent=100 * effect / base,
        percent_lower=100 * lower / base,
        percent_upper=100 * upper / base,
    )


# --- The project's design: de-meaned series ---------------------------------

METHODS = ("scm", "did", "augmented")
N_CV_PERIODS_PROJECT = 52  # lambda chosen over the last year of weeks (augmented only)


def demean(y: np.ndarray, t0: int) -> np.ndarray:
    """Each series (last axis = time) minus its mean over the first t0 periods (NaN ignored)."""
    return y - np.nanmean(y[..., :t0], axis=-1, keepdims=True)


@dataclass
class DemeanedFit:
    method: str  # "scm", "did" or "augmented"
    weights: np.ndarray  # (J,) donor weights
    gap: np.ndarray  # (T,) de-meaned treated minus weighted de-meaned donors; NaN where
    # the treated series is missing
    t0: int
    lam: float | None  # ridge penalty (augmented only)

    @property
    def rmspe_pre(self) -> float:
        """Root mean squared gap before treatment: how well the donors track the treated unit."""
        return float(np.sqrt(np.nanmean(self.gap[: self.t0] ** 2)))

    def effect(self, window: np.ndarray) -> float:
        """Mean gap over the periods selected by boolean `window` (units of y)."""
        return float(np.nanmean(self.gap[window]))


def fit_demeaned(
    y1: np.ndarray,
    y0: np.ndarray,
    t0: int,
    method: str = "scm",
    lam: float | None = None,
    n_cv: int = N_CV_PERIODS_PROJECT,
) -> DemeanedFit:
    """Synthetic control on de-meaned series. y1 (T,) may have missing periods; y0 (J, T) not.

    Each series has its pre-treatment mean subtracted, so the weights match changes
    (season, shocks, trends), not levels. method:
      - "scm": non-negative weights summing to 1 (the default);
      - "did": equal weights 1/J, i.e. difference-in-differences against all donors;
      - "augmented": SCM plus ridge correction, lambda by rolling prediction of the
        last `n_cv` pre periods (unless given).
    Pre periods where y1 is missing are left out of the fit.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if np.isnan(y0).any():
        raise ValueError("donor series must have no missing values (fill or drop donors first)")
    d1, d0 = demean(y1, t0), demean(y0, t0)
    observed = ~np.isnan(d1[:t0])
    if observed.sum() < 2:
        raise ValueError("treated series has fewer than 2 pre-treatment values")
    x1, x0 = d1[:t0][observed], d0[:, :t0][:, observed]
    if method == "did":
        weights = np.full(y0.shape[0], 1 / y0.shape[0])
    elif method == "scm":
        weights = scm_weights(x1, x0)
    else:
        lam = choose_lambda(x1, x0, n_cv) if lam is None else lam
        weights = ridge_augmented_weights(x1, x0, lam)
    return DemeanedFit(method=method, weights=weights, gap=d1 - weights @ d0, t0=t0,
                       lam=lam if method == "augmented" else None)  # fmt: skip


def fill_donor_gaps(
    panel: pd.DataFrame, max_gap: int = 4, max_edge_gap: int = 1
) -> tuple[pd.DataFrame, list[str]]:
    """Fill short gaps in donor series (periods x donors); drop donors with longer ones.

    Interior gaps of at most `max_gap` periods are filled by linear interpolation;
    a gap at the start or end of at most `max_edge_gap` periods takes the nearest
    value. A donor with any longer gap is dropped (not partly filled). Returns
    (filled panel of the kept donors, names of dropped donors).
    """
    kept, dropped = {}, []
    for name, series in panel.items():
        missing = series.isna().to_numpy()
        runs = _missing_runs(missing)
        n = len(series)
        too_long = any(
            (length > max_edge_gap) if (start == 0 or start + length == n) else (length > max_gap)
            for start, length in runs
        )
        if too_long or missing.all():
            dropped.append(name)
            continue
        kept[name] = series.interpolate(limit_area="inside").ffill().bfill()
    return pd.DataFrame(kept, index=panel.index), dropped


def _missing_runs(missing: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True values."""
    runs, start = [], None
    for i, m in enumerate(missing):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(missing) - start))
    return runs
