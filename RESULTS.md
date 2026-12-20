# Results: did the UK's Clean Air Zones clean the air?

Results for all nine zones with a usable monitor inside, as of December 2026. The methods are summarised in the [README](README.md#methods-in-brief). Everything below was produced by the code in this repository. Each model was checked on simulated data and on control sites playing zones before it was run on the real zones.

All values are weather-normalised weekly NO₂ in µg/m³; **negative means cleaner air**. Intervals are 95%: placebo intervals for single zones, posterior intervals for the pooled models.

The same results can be explored interactively, with a scenario tool for cities without a zone, in the [dashboard](https://caz-analysis.streamlit.app/).

## Summary

- **Single zones.** None of the nine zones has a year-1 effect distinguishable from zero at the 5% level. The two largest reductions, Bristol (−2.3 µg/m³, p = 0.08) and Tyneside (−3.9, p = 0.12), are not significant, and Tyneside's depends on the weighting method.
- **Pooled.** A zone charging only commercial vehicles: −0.3 µg/m³ [−2.5, +2.0]. A zone also charging private cars: −1.1 [−2.9, +0.7], with a posterior probability of a reduction of 0.89. That is about 4-5% of a typical 29 µg/m³, and "charges cars" cannot be separated from "Scottish".
- **Spillover.** No sign that pollution moved to the zones' edges: monitors within 1 km outside fell as much as those inside (edge minus inside +0.13 [−1.13, +1.38]).
- **Roadside against background.** Roadside monitors fell 0.5 µg/m³ more than background ones [−0.5, +1.4], as a traffic mechanism would predict, but not significantly. As a percentage of each monitor's own level, the difference vanishes.
- **Naive comparison.** Raw NO₂ inside the zones fell by a median 15% from the year before charging to the end of 2025; the causal estimate is a median 5%. At sites with no zone, a naive before/after test with a control group is "significant" half the time or more.
- **Overall.** The zones probably reduced NO₂ by around 1 µg/m³ in their first year, an amount these monitors cannot confirm. Effects larger than about 2.5 µg/m³ for an average commercial-only zone are unlikely.

## Contents

1. [What was estimated](#1-what-was-estimated)
2. [Single zones](#2-single-zones)
3. [What a naive analysis would say](#3-what-a-naive-analysis-would-say)
4. [Pooling the zones, and the class question](#4-pooling-the-zones-and-the-class-question)
5. [Spillover: did pollution move to the edge?](#5-spillover-did-pollution-move-to-the-edge)
6. [Roadside against background: a mechanism check](#6-roadside-against-background-a-mechanism-check)
7. [Limitations](#7-limitations)
8. [Reproducing these results](#8-reproducing-these-results)

## 1. What was estimated

Nine zones with at least one usable monitor inside (Bath and Birmingham have none, so they are excluded):

| Zone | Class | Charges cars | Charging start | Inside monitors | Post weeks to 2025 |
|---|---|---|---|---|---|
| Portsmouth | B | no | 29 Nov 2021 | 1 | 213 |
| Bradford | C | no | 26 Sep 2022 | 1 | 170 |
| Bristol | D | yes | 28 Nov 2022 | 1 | 161 |
| Tyneside | C | no | 30 Jan 2023 | 3 | 152 |
| Sheffield | C | no | 27 Feb 2023 | 1 | 148 |
| Glasgow | LEZ | yes | 1 Jun 2023 | 3 | 134 |
| Dundee | LEZ | yes | 30 May 2024 | 2 | 82 |
| Edinburgh | LEZ | yes | 1 Jun 2024 | 2 | 82 |
| Aberdeen | LEZ | yes | 1 Jun 2024 | 1 | 82 |

For each zone, the treated series is the average of its inside monitors. The counterfactual is a ridge-augmented synthetic control built from 19-22 monitors in 10 cities without a zone, matched on up to 5 years of de-meaned weekly data. Uncertainty comes from placebos: each control monitor treated as if it had a zone, and the zone itself at fake earlier dates.

Before any zone was estimated, the method passed a simulation with noise copied from real monitors (95% intervals covered the truth 97-98% of the time) and a calibration on real control sites (94-98% of intervals contained zero). Each real fit was run in two stages: diagnostics reviewed first, effects shown second.

## 2. Single zones

### Each zone and its synthetic control

Before charging, each zone and its synthetic control track each other closely (pre-period fit error 0.4-1.2 µg/m³ per week), including the COVID drop. After charging, a gap opens clearly only in Bristol and Tyneside.

![Weekly NO2 inside each zone and its synthetic control, with the gap below](assets/results/twins.png)

*Weather-normalised weekly NO₂ inside each zone (blue) and its synthetic control (orange); below, the gap after de-meaning. Dashed line: charging start.*

### Effects with placebo intervals

| Zone | Year 1 | Year 2 | All weeks to 2025 | Flags |
|---|---|---|---|---|
| Portsmouth | +0.73 [−7.1, +8.5] | +1.13 [−6.1, +8.4] | +1.14 [−6.9, +9.2] | S |
| Bradford | −0.30 [−3.2, +2.6] | −0.20 [−7.0, +6.6] | −0.51 [−6.5, +5.5] | M (all weeks) |
| Bristol | −2.25 [−6.5, +2.0] | −3.65 [−10.5, +3.2] | −2.97 [−9.3, +3.4] | |
| Tyneside | −3.88 [−11.4, +3.7] | −6.07 [−15.9, +3.7] | −5.26 [−14.8, +4.2] | M |
| Sheffield | +0.51 [−2.9, +3.9] | +0.30 [−3.8, +4.4] | +0.12 [−3.9, +4.1] | |
| Glasgow | −1.29 [−4.8, +2.2] | −1.38 [−4.7, +2.0] | −1.20 [−4.4, +2.0] | |
| Dundee | −1.19 [−4.5, +2.1] | - | −1.61 [−5.6, +2.4] | S |
| Edinburgh | −1.03 [−7.0, +4.9] | - | −1.02 [−4.0, +2.0] | |
| Aberdeen | −0.41 [−3.2, +2.4] | - | −0.29 [−3.7, +3.1] | S |

Year-1 p-values: Bristol 0.08, Tyneside 0.12, Glasgow 0.21, Edinburgh 0.28, Dundee 0.34, Sheffield 0.56, Portsmouth 0.57, Aberdeen 0.69, Bradford 0.76.

Flags:
- **S:** a lasting level shift in the pre-period, larger than at 95% of the placebos.
- **M:** the main (augmented) and plain synthetic control disagree by more than they do at 95% of control sites playing zones.
- No main estimate is fragile: none rests on one control site or city.

The 2024 zones have no year 2 yet.

![Zone effects with 95% placebo intervals in three windows](assets/results/effects.png)

> **Reading.** Seven of the nine year-1 estimates are negative, but every interval contains zero. That is expected: the calibration showed that a single zone detects only effects of about 4 µg/m³ or more. Single-zone non-significance is not evidence of no effect, which is why the zones are pooled in [Section 4](#4-pooling-the-zones-and-the-class-question). The figure below shows where each zone sits among its placebos: Bristol and Tyneside are in the tails, the others in the bulk.

![Each zone's scaled year-1 effect among its placebos](assets/results/placebos.png)

*Each zone's scaled year-1 effect (diamond) among its placebos in space (circles) and in time (squares).*

### Tyneside: an effect that depends on the weighting

Tyneside has the largest estimate, and the least trustworthy one.
- Every control monitor's NO₂ fell after 2023, but the augmented synthetic control stayed flat: the ridge correction extrapolates, with absolute weights summing to 7.1.
- Plain synthetic control and difference-in-differences give about −1.5 in year 1, against −3.9. An independent package choosing its own penalty gives −3.0.
- At control sites, where the true effect is zero, the augmented version has the smaller error (year-1 RMS 1.04 against 1.40). So neither version is simply wrong, but Tyneside's size is not robust.
- Within Tyneside, the reduction comes from Newcastle Centre (NEWC: −7.0 [−11.6, −2.4], p = 0.04, also flagged M). The two roadside monitors are near zero, with very wide intervals. With 10 inside monitors estimated, one p < 0.05 is about what chance gives.

![Zone average and each inside monitor for the zones with several inside monitors](assets/results/monitors.png)

### Sensitivity

Year-1 effect under each specification (µg/m³; log version in %):

| Zone | Main | Plain SCM | DiD | No COVID weeks | Start at decision | Log (%) |
|---|---|---|---|---|---|---|
| Portsmouth | +0.73 | +1.27 | +1.71 | +0.01 | +1.16 | +4 |
| Bradford | −0.30 | −2.15 | −2.68 | −0.30 | −1.42 | +2 |
| Bristol | −2.25 | −3.09 | −3.27 | −1.40 | +0.36 | −9 |
| Tyneside | −3.88 | −1.51 | −1.50 | −2.13 | −1.32 | −13 |
| Sheffield | +0.51 | +0.75 | +0.10 | +0.68 | - | +1 |
| Glasgow | −1.29 | −1.63 | −2.12 | −1.25 | −0.85 | −4 |
| Dundee | −1.19 | −1.10 | −1.70 | +0.14 | −0.68 | −6 |
| Edinburgh | −1.03 | −1.79 | −2.34 | +0.46 | −1.93 | −4 |
| Aberdeen | −0.41 | −0.16 | −0.85 | −0.27 | +0.92 | −3 |

Edinburgh without St John's Road: +0.03. Sheffield's council decision came too early to leave the minimum 3-year pre-period for the anticipation check.

> **Reading.** The sign is stable for most zones; the size is not. Difference-in-differences is usually the most negative: with equal weights it relies on parallel trends, which fitted weights do not need. Starting the pre-period at the council decision does not make the effects larger, so there is no clear sign of anticipation (fleets upgrading early) being missed. Bristol's effect vanishes when its pre-period ends at the decision: either part of its fall started before charging, or the shorter pre-period fits worse.

![Year-1 effect under each specification](assets/results/sensitivity.png)

### Code cross-check

The independent package `pysyncon` reproduces the plain and augmented estimates for Tyneside and Bristol to within 0.0005 µg/m³. `CausalPy`'s Bayesian synthetic control agrees at its posterior mode (within 0.015). Its posterior mean differs by 0.13-0.31 (one value just misses the 0.3 tolerance set in advance), as expected when most control weights are zero and a posterior mean must spread weight onto every control.

## 3. What a naive analysis would say

For comparison, three simple estimates on the same treated series:
- **(a) Raw:** the change in observed NO₂ from the 52 weeks before charging to the post window.
- **(b) Normalised:** the same with weather-normalised NO₂.
- **(c) 2×2:** a simple difference-in-differences, (b) minus the same change in the equal-weight average of the zone's control monitors.

Each comes with the interval a simple analysis would quote (Welch, treating weeks as independent).

| Zone (year 1) | (a) Raw | (b) Normalised | (c) 2×2 | (d) Synthetic control |
|---|---|---|---|---|
| Portsmouth | −0.48 (−2%) | −0.12 (−1%) | +0.11 | +0.73 |
| Bradford | −0.31 (−1%) | −2.07 (−6%) | −1.39 | −0.30 |
| Bristol | −4.49 (−14%) | −2.20 (−7%) | −1.41 | −2.25 |
| Tyneside | −4.44 (−13%) | −3.26 (−9%) | −2.45 | −3.88 |
| Sheffield | −2.21 (−12%) | −0.83 (−4%) | +0.27 | +0.51 |
| Glasgow | −0.86 (−3%) | −1.16 (−4%) | −0.43 | −1.29 |
| Dundee | −2.16 (−9%) | −0.80 (−3%) | −0.34 | −1.19 |
| Aberdeen | −2.71 (−11%) | −0.90 (−3%) | −0.45 | −0.41 |
| Edinburgh | −1.24 (−7%) | −0.77 (−4%) | −0.75 | −1.03 |

Over all weeks to 2025, the raw falls are −1.8 to −6.5 µg/m³ (−8% to −18%, median −15%), against a causal median of −5%.

**The same calculations where there was no zone.** At every control monitor, at each zone's dates (188 site-dates), the raw before/after shows a mean fall of 1.0 µg/m³ in year 1 and 2.1 over all weeks; weather-normalised, 0.6 and 1.2. The naive intervals call the change significant at:

| Share with p < 0.05 (should be 5%) | (a) Raw | (b) Normalised | (c) 2×2 |
|---|---|---|---|
| Year 1 | 12% | 20% | 51% |
| All weeks | 39% | 54% | 71% |

![The three naive estimates and the synthetic control for each zone, year 1](assets/results/naive.png)

> **Reading.** A council reporting "NO₂ fell by 15% since the zone started" would be counting the national fall, which shows up equally where there was no zone. Adding a control group (c) removes most of that bias, and its point estimates are often close to the synthetic control's. What it does not fix is the uncertainty: weekly NO₂ is strongly autocorrelated, so an interval that treats weeks as independent is several times too narrow, and the 2×2 declares an effect at half or more of the sites where nothing happened. The main gain of the causal method here is honest uncertainty, not a different centre. Raw changes are not always larger than the causal estimate: year-to-year weather moves them both ways (Portsmouth).

## 4. Pooling the zones, and the class question

A Bayesian model (PyMC) combines the year-1 estimates. Each zone's true effect is drawn from a distribution whose mean depends on whether the zone charges private cars:

```math
\hat\tau_z \sim \mathcal N(\tau_z, s_z^2), \qquad \tau_z \sim \mathcal N(\mu + \delta D_z,\ \sigma_\tau^2)
```

Here $s_z$ is the half-width of zone $z$'s placebo interval divided by 1.96, and $D_z = 1$ for zones charging cars (Bristol and the four Scottish zones). The model was validated first on simulated zones and on sets of control sites playing zones (99.5% of intervals for $\mu$ contained zero; median width 2.7 µg/m³).

| Quantity (main version, year 1) | Mean [95% interval] | P(reduction) |
|---|---|---|
| Commercial-only zone, $\mu$ | −0.27 [−2.54, +1.99] | 0.59 |
| Zone also charging cars, $\mu + \delta$ | −1.10 [−2.92, +0.74] | 0.89 |
| Difference, $\delta$ | −0.83 [−3.67, +2.04] | 0.72 |
| Between-zone sd, $\sigma_\tau$ | 0.79 [0.03, 2.51] | |
| New commercial-only zone (prediction) | −0.27 [−3.39, +2.72] | 0.58 |
| New zone charging cars (prediction) | −1.10 [−3.89, +1.64] | 0.83 |

![Each zone's own estimate, its shrunken effect, the class means and the prediction for a new zone](assets/results/pooling.png)

Pooling shrinks the noisiest estimates the most: Tyneside from −3.88 to −0.47, Portsmouth from +0.73 to −0.21, Bristol from −2.25 to −1.26. The data allow the zones to share one effect per class ($\sigma_\tau$ could be near zero), but with nine zones the spread is weakly identified.

**Robustness.**
- Across ten versions, $\mu$ stays between −0.50 and +0.03 and $\mu + \delta$ between −0.92 and −1.85, with P(reduction) 0.76-0.98.
- Only the Student-t version, whose inputs understate each zone's uncertainty, has an interval for $\mu + \delta$ that excludes zero (−1.20 [−2.31, −0.10]).
- On the log scale: zones charging cars −5% [−12%, +2%]; commercial-only 0% [−9%, +7%].
- Without the Scottish zones, "charges cars" is Bristol alone: −1.85 [−6.43, +2.80].

![Class means under every version of the pooling model](assets/results/versions.png)

> **Reading.** No pooled effect is distinguishable from zero at 95%. The data favour small effects: an average commercial-only zone is unlikely to have cut year-1 NO₂ by more than about 2.5 µg/m³ (8% of a typical 29 µg/m³). Zones charging cars show a suggestive cut of about 1 µg/m³ (4-5%). But this comparison is between cities, not within them, and "charges cars" coincides with "Scottish" for four of the five zones: a different country, later dates, grace periods, and English control cities only.

## 5. Spillover: did pollution move to the edge?

If drivers avoid a zone by driving round it, NO₂ just outside could rise. 25 monitors around the zones have enough data to be estimated on their own (10 within 1 km outside the boundary in 5 zones, 15 at 1-5 km in 7), with the same method as inside. A second Bayesian model, over these and the 15 inside monitors,

```math
\tau_m = \mu_{\text{ring}(m)} + \sigma_{\text{zone}}\,u_{\text{zone}(m)} + \sigma_{\text{mon}}\,e_m
```

estimates the mean effect in each ring. Errors of monitors in the same zone are correlated (0.1 in year 1, measured from control sites in the same city). The reading was fixed in advance: displacement makes edge minus inside positive; a city-wide benefit makes the edge and outside means negative too. The model was validated first (coverage 0.95-1.00).

| Quantity (main version, year 1) | Mean [95% interval] | P(reduction) |
|---|---|---|
| Inside, mean | −0.82 [−1.85, +0.23] | 0.94 |
| Edge (≤ 1 km), mean | −0.69 [−1.58, +0.24] | 0.93 |
| Outside (1-5 km), mean | −0.74 [−1.51, +0.01] | 0.97 |
| Edge minus inside | +0.13 [−1.13, +1.38] | 0.42 |
| Outside minus inside | +0.07 [−1.09, +1.22] | 0.45 |

![Each monitor's own estimate and shrunken effect against distance outside the zone boundary](assets/results/spillover.png)

![The two spillover contrasts under each version](assets/results/spillover_versions.png)

> **Reading.** No sign of displacement: the edge and outside rings fell as much as inside. Displacement or extra benefit of up to about 1 µg/m³ is not ruled out. The result holds with a same-city correlation of 0.3 and over all weeks. Without the three monitors flagged for method disagreement (NEWC, GL9, GLA5), the inside mean weakens to −0.52 and both contrasts turn slightly negative, still well inside their intervals. Equal effects inside and out have two explanations: the benefit spreads beyond the boundary (fleet upgrades are city-wide), or there is little zone effect in any ring. The inside mean here (−0.82) differs from the pooled $\mu$ above because this model averages monitors, not zones, and has no class split.

## 6. Roadside against background: a mechanism check

Zones charge vehicles, so if they work by cutting traffic, monitors at the roadside should fall more than background monitors away from roads. The spillover model gets one more term,

```math
\tau_m = \mu_{\text{ring}(m)} + \beta\,(\text{not roadside})_m + \sigma_{\text{zone}}\,u_{\text{zone}(m)} + \sigma_{\text{mon}}\,e_m
```

so $\beta$ is the difference between background (plus two industrial monitors) and roadside, and the ring means become roadside means. A traffic mechanism predicts $\beta > 0$. Of the 40 monitors, 30 are roadside, 8 background (4 inside: Edinburgh ED3, Glasgow GLKP, Sheffield SHDG, Tyneside NEWC) and 2 industrial. The model was validated first (coverage 0.95-1.00; median width of $\beta$ 2.3 µg/m³).

Roadside monitors start higher (median pre-period level 28.9 µg/m³, against 20.4 for background), so the same percentage cut is larger in µg/m³ at the roadside. A percent version, with each monitor's effect and uncertainty as a share of its own level, separates a traffic effect from this level effect.

| Version (year 1) | Not roadside minus roadside, $\beta$ | P($\beta$ > 0) |
|---|---|---|
| Main | +0.47 [−0.49, +1.43] | 0.83 |
| All weeks | +0.58 [−0.55, +1.69] | 0.85 |
| Without flagged monitors (NEWC, GL9, GLA5) | +0.62 [−0.46, +1.66] | 0.88 |
| Without industrial monitors | +0.50 [−0.50, +1.50] | 0.84 |
| Percent of own level | +0.09% [−4.2%, +4.2%] | 0.52 |

In the main version, the roadside inside mean is −1.07 [−2.21, +0.06] (−3.5% in the percent version), and the spillover contrasts are unchanged (edge minus inside +0.22, outside minus inside +0.04). Within the three zones with both types inside (each monitor's own estimate), background minus roadside is +2.2 in Edinburgh and +0.9 in Glasgow, but −6.2 in Tyneside, where the background monitor NEWC (−7.0) is flagged for method disagreement.

> **Reading.** The direction matches a traffic mechanism, but the difference is not significant and is no larger than the higher roadside level explains: in percent, both site types fell by about 3.5%. The check is inconclusive. It does not rule out a traffic effect; it shows that these monitors cannot separate one from a uniform proportional fall.

## 7. Limitations

- **Power.** Year-1 single-zone intervals are about ±3 to ±8 µg/m³; pooled, about ±2 µg/m³. Effects of 1 µg/m³ cannot be confirmed with these monitors.
- **Few monitors.** Five zones have one usable monitor inside. Councils' own monitors and diffusion tubes are not yet included.
- **The class comparison** is observational and confounded with country.
- **Short post-periods** for the 2024 zones (82 weeks; no year 2).
- **Weighting dependence** for Tyneside (flag M). Pooling shrinks it, but its own estimate should not be quoted without the plain synthetic control figure.
- **Dates.** Charging start dates are verified against official sources, as are the dates used to interpret pre-period level shifts (the Scottish grace periods from the end of May 2022; Glasgow's bus-only phase from 31 December 2018). Sources differ by one day on when the Scottish zones were introduced (30 or 31 May 2022), which does not matter for weekly data.

## 8. Reproducing these results

With the database built and weather normalisation run (see the [README](README.md#running-locally)), each command prefixed by `uv run --env-file .env python`:

| Script | Does |
|---|---|
| `scripts/run_zones.py`, then `scripts/report_zones.py` | all zones: diagnostics, then effects |
| `scripts/zone_figures.py` | the single-zone figures |
| `scripts/naive_baseline.py` | the naive comparison and its placebo check |
| `scripts/validate_pooling.py` | validation of the pooling model |
| `scripts/pool_zones.py`, then `scripts/report_pooling.py` | the pooled fit: diagnostics, then results |
| `scripts/pooling_figures.py` | the pooling figures |
| `scripts/validate_spillover.py [--site-term]` | validation of the spillover (and roadside) model |
| `scripts/spillover_fit.py [--model site_class]`, then `scripts/report_spillover.py [--model site_class]` | spillover and roadside fits |
| `scripts/spillover_figures.py` | the spillover figures |

Figures are written to the git-ignored `data/processed/`; the copies shown here are in `assets/results/`.
