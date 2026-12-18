"""One zone's effect estimate with its placebo inference and donor-dependence report.

Used for the real zones and, unchanged, for the simulation (caz.simulate), so the
validation tests exactly the code that produces the results.
"""

from dataclasses import dataclass

import numpy as np

from caz import inference as inf
from caz.synth import DemeanedFit, fit_demeaned
from caz.zone_panel import MAX_PRE_WEEKS, MIN_PRE_WEEKS, ZonePanel, covid_mask

DEFAULT_METHOD = "augmented"  # by the augmentation rule (DECISIONS.md 2026-12-18)
MIN_WINDOW_SHARE = 0.5  # an estimate needs the treated series in half the window's weeks


class NoEstimateError(ValueError):
    """Too little treated data in the window for an estimate."""


@dataclass
class ZoneEstimate:
    zone_id: str
    method: str
    window: str
    fit: DemeanedFit
    inference: inf.Inference
    placebos: list[inf.Placebo]
    dependence: inf.DonorDependence | None
    n_donors: int
    level_shift: inf.LevelShift  # diagnostic only; the pre-period is not trimmed

    @property
    def effect(self) -> float:
        return self.inference.effect


def estimate(
    panel: ZonePanel,
    window: str = "year1",
    method: str = DEFAULT_METHOD,
    dependence: bool = True,
) -> ZoneEstimate:
    """Effect over a post window, with placebos in space and time, the level-shift
    diagnostic and (optionally) the donor-dependence report."""
    offsets = panel.windows()[window]
    mask = panel.mask(offsets)
    y1, y0 = panel.design_arrays()
    share = np.mean(~np.isnan(y1[mask]))
    if share < MIN_WINDOW_SHARE:
        raise NoEstimateError(f"{panel.zone_id}: treated series has {share:.0%} of the "
                         f"{window} weeks, fewer than {MIN_WINDOW_SHARE:.0%}")  # fmt: skip
    fit = fit_demeaned(y1, y0, panel.t0, method)
    labels = list(panel.donors.columns)
    placebos = inf.placebos_in_space(y0, panel.t0, mask, labels, method)
    placebos += inf.placebos_in_time(
        panel.treated, panel.donors.to_numpy().T, panel.start, offsets,
        min_pre=MIN_PRE_WEEKS, max_pre=MAX_PRE_WEEKS, method=method,
        exclude=covid_mask(panel.weeks),
    )  # fmt: skip
    result = inf.placebo_inference(fit.effect(mask), fit.rmspe_pre, placebos)
    dep = None
    if dependence:
        dep = inf.donor_dependence(y1, y0, panel.t0, mask, labels, panel.donor_cities,
                                   result.upper - result.lower, method)  # fmt: skip
    shift = inf.level_shift(fit.gap, panel.t0, placebos)
    return ZoneEstimate(panel.zone_id, method, window, fit, result, placebos, dep, len(labels),
                        shift)  # fmt: skip


def pre_fit_percentile(est: ZoneEstimate) -> float:
    """Share of in-space placebos whose pre-period RMSPE is below the treated unit's
    (for the augmentation rule: above 0.9 means a poor fit). Uses pre-period fits only."""
    space = np.array([p.rmspe_pre for p in est.placebos if p.kind == "space"])
    return float(np.mean(space < est.fit.rmspe_pre))
