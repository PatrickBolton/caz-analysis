"""Scenario calculations for a city considering a zone (Phase 4; DECISIONS.md 2026-12-19).

Pure functions on posterior draws from the pooling model (caz.pooling), so the app needs no
database and no PyMC. Two outputs, for a new zone of each class:
- the expected year-1 change in NO2 (µg/m³) and the probability of a cut larger than a
  threshold, from the predictive draws tau_new (commercial vehicles only) and tau_new_cars
  (also private cars) of the main version;
- for a chosen city, each monitor's expected annual mean and change after the zone, and the
  probability that it ends below a target (TARGETS: the legal limit and the WHO 2021
  levels), applying the predicted *percentage* change (log version) to the monitor's own
  recent annual mean. A percentage carries over between cities with different levels
  better than a fixed µg/m³ change. (Only 3 of the 39 network monitors in the scenario
  cities were above 40 in 2025, so lower targets keep the question meaningful; DECISIONS.md
  2026-12-19.)

Both are statements about a typical new zone, as the pooling estimates it; they inherit
its caveats (nine zones; "charges cars" coincides with "Scottish").
"""

import numpy as np
import pandas as pd

LEGAL_LIMIT = 40.0  # µg/m³, annual mean (Air Quality Standards Regulations 2010)
TARGETS = {  # annual mean NO2, µg/m³: WHO global air quality guidelines (2021)
    40.0: "UK legal limit (also WHO interim target 1)",
    30.0: "WHO interim target 2",
    20.0: "WHO interim target 3",
    10.0: "WHO guideline",
}
CLASSES = {"commercial": "tau_new", "cars": "tau_new_cars"}  # predictive draws by class
CLASS_NAMES = {"commercial": "Commercial vehicles only (Classes B/C)",
               "cars": "Also private cars (Class D)"}  # fmt: skip


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Central credible interval."""
    tail = (1 - level) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return float(lo), float(hi)


def summarise_change(draws: np.ndarray) -> dict:
    """Mean, 95% interval and P(reduction) of a predictive distribution of changes."""
    lo, hi = interval(draws)
    return {"mean": float(np.mean(draws)), "lower_95": lo, "upper_95": hi,
            "p_reduction": float(np.mean(draws < 0))}  # fmt: skip


def p_cut_larger_than(draws: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """P(change < -t) for each threshold t >= 0: the chance of a cut larger than t."""
    draws = np.asarray(draws, float)
    thresholds = np.atleast_1d(np.asarray(thresholds, float))
    return (draws[None, :] < -thresholds[:, None]).mean(axis=1)


def percent_from_log(log_draws: np.ndarray) -> np.ndarray:
    """Draws of a log-scale effect as percentage changes: 100 (exp(x) - 1)."""
    return 100 * np.expm1(np.asarray(log_draws, float))


def monitor_outlook(levels: pd.DataFrame, percent_draws: np.ndarray,
                    target: float = LEGAL_LIMIT) -> pd.DataFrame:  # fmt: skip
    """For monitors with a recent annual mean (`level` column), the expected level after a
    zone and the expected change, each with a 95% interval, and P(below `target`), given
    draws of the percentage change.

    Returns the input columns plus expected, lower_95, upper_95, change, change_lower_95,
    change_upper_95, above_target_now and p_below_target.
    """
    if (levels["level"] <= 0).any():
        raise ValueError("annual means must be positive")
    if target <= 0:
        raise ValueError("the target must be positive")
    level = levels["level"].to_numpy()
    factor = 1 + np.asarray(percent_draws, float) / 100
    after = level[:, None] * factor[None, :]
    lo, hi = np.quantile(after, [0.025, 0.975], axis=1)
    return levels.assign(
        expected=after.mean(axis=1), lower_95=lo, upper_95=hi,
        change=after.mean(axis=1) - level, change_lower_95=lo - level,
        change_upper_95=hi - level, above_target_now=level > target,
        p_below_target=(after < target).mean(axis=1),
    )  # fmt: skip
