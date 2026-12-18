"""Uncertainty for a synthetic control estimate: placebos and donor dependence.

Design (docs/DECISIONS.md 2026-12-15 and 2026-12-17):
- One statistic for everything: the effect scaled by the pre-treatment fit,
  s = effect / RMSPE_pre, so a unit that the donors track poorly needs a larger
  gap to count as unusual.
- Placebos: the same method applied where nothing happened, giving s values
  that are pure noise:
    in space: each donor in turn as the treated unit, the other donors as its pool;
    in time: the treated unit itself, with fake start dates before the real one
    (same pre-period rules, fake post-period ending before the real start).
- p-value: share of placebos with |s_k| >= |s| (counting the real one).
  Interval: effect +- RMSPE_pre * q, with q the ceil((n+1)(1-alpha))-th smallest
  |s_k| of the n placebos: the effects this test would not reject (valid when the
  placebos and the real unit are exchangeable; infinite if n < 1/alpha - 1).
  A first version used interpolated 2.5/97.5% quantiles of the signed s; it was
  inconsistent with the p-value and covered only 88-91% in the simulation
  (2026-12-17).
- Donor dependence: leave-one-site-out and leave-one-city-out ranges, largest
  weight, effective number of donors 1/sum(w^2), and a "fragile" flag.
- Level-shift diagnostic (2026-12-18): the largest lasting shift in the pre-period
  gap, against the same for the placebos in space. A flag only: the pre-period is
  not trimmed, because shifts before a zone can be anticipation (DECISIONS.md).
All functions work on arrays: periods on the last axis, donors on the first.
"""

from dataclasses import dataclass, field

import numpy as np

from caz.synth import fit_demeaned

ALPHA = 0.05
TIME_PLACEBO_STEP = 13  # weeks between fake start dates: about one per quarter
FRAGILE_SHIFT = 0.5  # fragile if one site or city moves the effect by > this x interval width
FRAGILE_J_EFF = 3.0  # ... or fewer effective donors than this
SHIFT_MIN_SIDE = 52  # periods each side of a candidate level shift
SHIFT_QUANTILE = 0.95  # flag a shift larger than this quantile of the placebos'


@dataclass
class Placebo:
    kind: str  # "space" or "time"
    label: str  # donor name (space) or fake start index (time)
    effect: float
    rmspe_pre: float
    pre_shift: float = float("nan")  # largest lasting pre-period gap shift (space only)

    @property
    def scaled(self) -> float:
        return self.effect / self.rmspe_pre


@dataclass
class LevelShift:
    size: float  # mean pre-period gap after the shift minus before, units of y
    at: int  # index (in the design span) of the first period after the shift
    threshold: float  # SHIFT_QUANTILE quantile of the placebos' |size|
    n_placebos: int

    @property
    def flagged(self) -> bool:
        return abs(self.size) > self.threshold


def pre_gap_shift(gap: np.ndarray, t0: int, min_side: int = SHIFT_MIN_SIDE) -> tuple[float, int]:
    """Largest lasting level shift in the pre-period gap: over candidate periods b with
    at least `min_side` periods each side, the mean gap from b to t0 minus the mean
    before b (missing periods skipped; each side needs half its periods). Returns
    (shift, b); (0.0, 0) if the pre-period is too short."""
    d = gap[:t0]
    ok = ~np.isnan(d)
    b = np.arange(min_side, t0 - min_side + 1)
    if len(b) == 0:
        return 0.0, 0
    cs, cn = np.cumsum(np.where(ok, d, 0.0)), np.cumsum(ok)
    n_before, n_after = cn[b - 1], cn[-1] - cn[b - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = (cs[-1] - cs[b - 1]) / n_after - cs[b - 1] / n_before
    shift[(n_before < min_side // 2) | (n_after < min_side // 2)] = 0.0
    k = int(np.argmax(np.abs(shift)))
    return float(shift[k]), int(b[k])


def level_shift(gap: np.ndarray, t0: int, placebos: list["Placebo"]) -> LevelShift:
    """The treated unit's pre-period gap shift against its placebos in space."""
    size, at = pre_gap_shift(gap, t0)
    null = np.abs([p.pre_shift for p in placebos if p.kind == "space"])
    null = null[~np.isnan(null)]
    threshold = float(np.quantile(null, SHIFT_QUANTILE)) if len(null) else np.inf
    return LevelShift(size, at, threshold, len(null))


@dataclass
class Inference:
    effect: float  # mean gap over the window, units of y
    rmspe_pre: float
    p: float  # two-sided placebo p-value
    lower: float  # 1 - alpha interval for the effect
    upper: float
    n_placebos: int

    @property
    def scaled(self) -> float:
        return self.effect / self.rmspe_pre


def placebos_in_space(
    y0: np.ndarray, t0: int, window: np.ndarray, labels: list[str], method: str = "scm"
) -> list[Placebo]:
    """Each donor (rows of y0, complete series) as if treated, against the other donors."""
    out = []
    for j, label in enumerate(labels):
        fit = fit_demeaned(y0[j], np.delete(y0, j, axis=0), t0, method)
        shift = pre_gap_shift(fit.gap, t0)[0]
        out.append(Placebo("space", label, fit.effect(window), fit.rmspe_pre, shift))
    return out


def placebos_in_time(
    y1: np.ndarray,
    y0: np.ndarray,
    start: int,
    window: tuple[int, int],
    min_pre: int,
    max_pre: int,
    method: str = "scm",
    step: int = TIME_PLACEBO_STEP,
    exclude: np.ndarray | None = None,
) -> list[Placebo]:
    """The treated unit with fake start dates, on the whole calendar.

    y1 (T,), y0 (J, T): all periods available (y1 may have gaps; donors with a gap
    inside a placebo's span are left out of that placebo). start: index of the real
    first treated period. window: (first, last) post periods counted from the start,
    e.g. (0, 51) for year 1. A fake start f needs at least `min_pre` periods before it
    (at most `max_pre` are used) and its window must end before the real start.
    Fake starts are `step` periods apart, counting back from the latest possible.
    `exclude` (T,) bool: fake starts whose window overlaps these periods are skipped
    (e.g. the COVID lockdown, which no real window contains; 2026-12-18).
    """
    first, last = window
    out = []
    latest = start - (last + 1)  # the fake window ends just before the real start
    for f in range(latest, min_pre - 1, -step):
        if exclude is not None and exclude[f + first : f + last + 1].any():
            continue
        lo = max(0, f - max_pre)
        span = slice(lo, f + last + 1)
        donors = y0[:, span]
        donors = donors[~np.isnan(donors).any(axis=1)]
        if len(donors) < 2:
            continue
        t0 = f - lo
        mask = np.zeros(span.stop - lo, dtype=bool)
        mask[t0 + first : t0 + last + 1] = True
        treated = y1[span]
        if np.isnan(treated[mask]).all() or (~np.isnan(treated[:t0])).sum() < 2:
            continue
        fit = fit_demeaned(treated, donors, t0, method)
        out.append(Placebo("time", str(f), fit.effect(mask), fit.rmspe_pre))
    return out


def placebo_inference(
    effect: float, rmspe_pre: float, placebos: list[Placebo], alpha: float = ALPHA
) -> Inference:
    """p-value and symmetric interval from the placebos' |scaled effects| (see module
    docstring)."""
    if not placebos:
        raise ValueError("no placebos")
    size = np.sort(np.abs([p.scaled for p in placebos]))
    n = len(size)
    p_value = (1 + int(np.sum(size >= abs(effect / rmspe_pre)))) / (n + 1)
    # the ceil((n+1)(1-alpha))-th smallest |s|: the test's cut-off, no interpolation
    k = int(np.ceil((n + 1) * (1 - alpha)))
    half = rmspe_pre * (float(size[k - 1]) if k <= n else np.inf)
    return Inference(effect, rmspe_pre, p_value, effect - half, effect + half, n)


@dataclass
class DonorDependence:
    max_weight: float
    max_weight_donor: str
    j_eff: float  # 1 / sum(w^2): equal weights on J donors give J
    loo_site: dict[str, float] = field(default_factory=dict)  # effect without each donor
    loo_city: dict[str, float] = field(default_factory=dict)  # effect without each city
    max_shift: float = 0.0  # largest |effect without one site or city - effect|
    most_influential: str = ""
    fragile: bool = False


def donor_dependence(
    y1: np.ndarray,
    y0: np.ndarray,
    t0: int,
    window: np.ndarray,
    labels: list[str],
    cities: list[str],
    interval_width: float,
    method: str = "scm",
) -> DonorDependence:
    """How much the estimate rests on single donors or donor cities.

    Leave-one-site-out drops each donor with a weight (all donors for "did");
    leave-one-city-out drops all donors of a city. Fragile: dropping one site or
    city moves the effect by more than FRAGILE_SHIFT x the interval width, or the
    effective number of donors is below FRAGILE_J_EFF.

    For "augmented", J_eff is that of the plain SCM weights the correction starts from
    (negative weights make 1/sum(w^2) meaningless), and fragility rests on the
    leave-one-out shift only (2026-12-18).
    """
    fit = fit_demeaned(y1, y0, t0, method)
    base = fit.effect(window)
    w = fit.weights
    top = int(np.argmax(np.abs(w)))
    w_conc = fit_demeaned(y1, y0, t0, "scm").weights if method == "augmented" else w
    out = DonorDependence(max_weight=float(w[top]), max_weight_donor=labels[top],
                          j_eff=float(1 / np.sum(w_conc**2)))  # fmt: skip

    def without(drop: np.ndarray) -> float:
        keep = ~drop
        return fit_demeaned(y1, y0[keep], t0, method).effect(window)

    for j, label in enumerate(labels):
        if method == "scm" and w[j] < 1e-6:
            continue  # a donor with no weight does not change the fit when dropped
        out.loo_site[label] = without(np.arange(len(labels)) == j)
    city_array = np.array(cities)
    for city in sorted(set(cities)):
        drop = city_array == city
        if drop.all():
            continue
        out.loo_city[city] = without(drop)
    shifts = {f"site {k}": abs(v - base) for k, v in out.loo_site.items()}
    shifts |= {f"city {k}": abs(v - base) for k, v in out.loo_city.items()}
    if shifts:
        out.most_influential = max(shifts, key=shifts.get)
        out.max_shift = shifts[out.most_influential]
    concentrated = method != "augmented" and out.j_eff < FRAGILE_J_EFF
    out.fragile = out.max_shift > FRAGILE_SHIFT * interval_width or concentrated
    return out
