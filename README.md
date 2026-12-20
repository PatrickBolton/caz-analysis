# CAZ-analysis

[![CI](https://github.com/PatrickBolton/caz-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/PatrickBolton/caz-analysis/actions/workflows/ci.yml)

**Did the UK's Clean Air Zones clean the air, and which design works best?**

> **Status: complete (December 2026).** All nine zones with a usable monitor inside are estimated, pooled and checked for spillover; the results are in [RESULTS.md](RESULTS.md). **Try the dashboard: [caz-analysis.streamlit.app](https://caz-analysis.streamlit.app/)** - a map of the zones, each zone's estimate, the pooled class question and a scenario tool for cities still deciding (it can also run locally, see [Try the app](#try-the-app)).

Since 2021, seven English cities have introduced charging Clean Air Zones (Class B, C or D) and four Scottish cities Low Emission Zones. Existing evaluations study one city at a time, each with its own method, so their results cannot be compared. This project estimates every zone with one pipeline, and turns the results into a [decision tool](https://caz-analysis.streamlit.app/) for cities still considering a zone.

![The 11 zones at the same scale, with the NO2 monitors in, at the edge of and around each](assets/zone_monitors.png)

## Scope

| Phase | Status |
|---|---|
| 0. Feasibility: monitors per zone, zone boundaries | ✅ |
| 1. Data pipeline: PostGIS, 10 million hourly values, validated and cleaned | ✅ |
| 2. Causal analysis: Birmingham replication ✅ and robustness ✅; weather normalisation of all 96 study monitors ✅; method tested on simulated data with realistic noise ✅ and on real control sites ✅; all 9 zones ✅; code cross-checked ✅ | ✅ |
| 3. Pooling across zones and Class C vs D ✅; spillover around zones ✅; both validated before the real fits | ✅ |
| 4. Results bundle ✅, scenario tool ✅, model service (FastAPI) ✅, dashboard (Streamlit) ✅, `docker compose up` ✅; [public dashboard](https://caz-analysis.streamlit.app/) ✅ | ✅ |
| 5. Council monitoring data and an AI assistant over the results | not pursued; see [future work](#limitations-and-future-work) |

## What is in the repository
- `scripts/build_database.py` and `scripts/load_hourly.py` build the database and load the hourly data (resumable).
- About 340 tests run in CI, including 25 database tests against a throwaway Postgres and a build of the app image.
- `scripts/replicate_liu2023.py` and `scripts/robustness_liu2023.py` repeat a published study and stress-test the result.
- `scripts/deweather_sites.py` weather-normalises every study monitor (2016-2025) and stores the series in the database.
- `scripts/run_zones.py`, `scripts/pool_zones.py` and `scripts/spillover_fit.py` estimate every zone, pool them and check for spillover, storing every fit and its diagnostics in the database.
- `scripts/naive_baseline.py` compares the causal estimates with what a naive before/after analysis would report.
- `scripts/export_bundle.py` exports the results bundle; `caz.api` (FastAPI) and the Streamlit dashboard serve it.

## Findings
Full results, tables and figures: **[RESULTS.md](RESULTS.md)**. In brief (year 1 after charging, weather-normalised NO2, 95% intervals):
- **No single zone has an effect distinguishable from zero.** Seven of nine estimates are reductions, but a single zone can only detect cuts of about 4 µg/m³ or more.
- **Pooled across zones, the effects are small.** A zone charging only commercial vehicles: −0.3 µg/m³ [−2.5, +2.0]. A zone also charging private cars: −1.1 [−2.9, +0.7], about 4-5% of a typical level, with a 0.89 probability of being a reduction; "charges cars" cannot be separated from "Scottish".
- **No sign that pollution moved to the zones' edges**, and no clear sign that roadside monitors fell more than background ones beyond what their higher levels explain.
- **A naive before/after would overstate the effect about threefold** (median −15% against −5% over all weeks since charging) and finds "significant" changes at half or more of the places with no zone.

### Checks of the method
- **The data are right.** Annual means recomputed from our 10 million hourly values match the networks' published statistics exactly.
- **The published Birmingham result is reproducible, and fragile.** Liu et al. (2023) used synthetic control. Repeated at the two of their sites in the national network, our estimates have the same sign but are 0.4-0.8 µg/m³ larger reductions (A4540, first 7 months: -1.29 vs -0.84). The robustness checks show:
  - the A4540 estimate hinges on one control site (-0.1 to -4.4 µg/m³ depending on the controls);
  - placebo sites with no zone show "effects" as large, so neither site's effect is significant;
  - one of the paper's control sites (Portsmouth) started its own zone during the study.
- **Standard intervals are too narrow on real data.** They passed in simulation but excluded zero at 50-70% of placebo sites. So the uncertainty comes from placebo tests instead.

## Limitations and future work
Limitations:
- Most zones have only 1-3 monitors inside. Bath and Birmingham have none usable, so they are excluded; Bristol is the only English Class D zone analysed.
- A single zone reliably detects only cuts of about 4 µg/m³ or more (calibration above); pooling narrows this but does not remove it.
- In this sample, charging private cars goes with being in Scotland (all four Scottish zones charge cars; of the English zones only Bristol does), so the class difference may partly be a country difference.
- The analysis uses the national monitoring networks only. Councils' own monitors and diffusion tubes are not included.
- Control cities were chosen for having no charging zone, but several took other measures, recorded with their dates in `data/reference/control_cities.csv` (checked against council and government documents where they could be found). The largest is Greater Manchester's bus franchising (September 2023 to January 2025); if such measures cut NO2 in the control cities, the zone effects are underestimated. The leave-one-city-out checks (flag F) show which estimates rest on one control city.

Natural next steps, deliberately left out of this project's scope:
- **Council monitoring data.** Diffusion tubes are far more numerous than monitors, and many sit inside the zones. They are published only as tables in council reports (PDF/DOCX), so adding them means an extraction step (an LLM, checked against a hand-verified sample) and a monthly version of the method. This would add the most power, and could bring Bath and Birmingham into the analysis.
- **More years.** Each year of data narrows the intervals, and shows whether the effects last as fleets modernise everywhere.
- **An assistant over the results**, answering questions with tool calls to the model service and never stating a number it did not get from a tool, with an evaluation suite.
- **Richer scenarios**, such as population exposure and the cost to drivers.

## Questions
1. How much did each zone reduce NO2, after removing the effects of weather and national trends?
2. Does the effect last, or fade as fleets modernise everywhere? Did it start once the council decided, before charging?
3. Does charging private cars (Class D, Scottish LEZs) reduce NO2 more than charging only commercial vehicles (Classes B/C)?
4. For a city considering a zone, what reduction should it expect, with what uncertainty?

## Methods in brief
- **Data.** Hourly NO2, PM2.5 and modelled weather from the UK monitoring networks (openair files), in PostGIS.
  - Monitors are labelled inside, at the edge (≤ 1 km out) or outside each zone boundary.
  - Cleaning: NO2 below -5 µg/m³ is treated as missing; a day needs 18 of 24 hours; a week needs 5 of 7 days.
- **Weather normalisation.** Per monitor, a random forest predicts NO2 from time and ERA5 weather. Predicting again with the weather resampled gives NO2 under average weather.
- **Counterfactual.** Synthetic control: a weighted mix of monitors in cities without a zone that tracks the zone's monitors over up to 5 years before it, matching changes rather than levels, with a ridge correction where the fit is imperfect.
- **Uncertainty.** Placebos: the same method at control sites and at fake earlier dates, where nothing happened, sets the p-value and interval.
- **Checks.** Simulation with a known effect, placebo sites and dates, leave-one-control-out, and the published Birmingham study.
- **Method test.** 8,000 simulated zones with noise copied from real monitors (persistent, shared national patterns, real data gaps), run through the same code as the real zones: estimates unbiased, 95% intervals cover the true effect 97-98% of the time, false alarms 2-3%. A single zone can reliably detect cuts of about 3 µg/m³ or more.
- **Calibration on real data.** Each control site in turn played a zone that did nothing, at the real zones' start dates: 94-98% of the 95% intervals contain zero. Real data are noisier than the simulation, so a single zone reliably detects only cuts of about 4 µg/m³ or more; pooling across zones matters.
- **Code cross-check.** On two zones, the plain and ridge-augmented synthetic control estimates are reproduced exactly by an independent package (pysyncon). A Bayesian version (CausalPy, PyMC) agrees at its posterior mode; its posterior mean differs by up to 0.3 µg/m³, as expected when most donor weights are zero.
- **Pooling.** A Bayesian model (PyMC) combines the zones, each with its own calibrated uncertainty, and estimates whether zones that also charge cars do better. It was checked on simulated zones and on sets of control sites playing zones before being run on the real ones.
- **Spillover.** Monitors up to 5 km outside each zone are estimated the same way, to see whether traffic, and pollution, moved to the zone's edge.

## Try the app
The dashboard is live at **https://caz-analysis.streamlit.app/** (it sleeps after 12 hours without visitors and takes about a minute to wake).

The dashboard and the model service read a small results bundle committed in `data/bundle/` (exported from the database by `scripts/export_bundle.py`), so they need neither the database nor the raw data. Every number they show comes from the bundle, with its 95% interval. To run them yourself:

```bash
docker compose up -d --wait --build dashboard api   # needs only Docker (and a .env, see below)
# dashboard: http://localhost:8501    API docs: http://localhost:8000/docs
```

or, with uv:

```bash
uv run streamlit run app/streamlit_app.py           # dashboard
uv run uvicorn caz.api:app --reload                 # model service, docs at /docs
```

Pages: a map of the zones and monitors; each zone against its synthetic control; all zones pooled and the class question (commercial vehicles only, or private cars too); a scenario tool for cities without a zone (predicted change for each class, and each monitor's expected level against the legal limit and the WHO 2021 levels); and a page on the methods and limits.

## Running locally
Needs [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync                                   # Python 3.12 and dependencies, as pinned in uv.lock
uv run pytest                             # tests
cp .env.example .env                      # then set POSTGRES_PASSWORD in .env
docker compose up -d --wait               # Postgres 18 + PostGIS + pgvector on localhost:5432
uv run --env-file .env python scripts/build_database.py      # reference tables, sites, views
uv run --env-file .env python scripts/load_hourly.py         # hourly data (~300 MB; resumable)
uv run --env-file .env python scripts/check_hourly.py        # vs openair's annual statistics
uv run --env-file .env python scripts/replicate_liu2023.py   # Birmingham check
uv run --env-file .env python scripts/robustness_liu2023.py  # its robustness checks
uv run --env-file .env python scripts/make_figures.py        # the map above
uv run --env-file .env python scripts/deweather_sites.py     # weather normalisation (~1.5 h)
uv run python scripts/simulate_validation.py                 # simulation test of the method
uv run --env-file .env python scripts/calibrate_placebos.py  # real-data calibration (~15 min)
uv run --group crosscheck --env-file .env python scripts/cross_check.py  # vs pysyncon, CausalPy
uv run --env-file .env python scripts/run_zones.py           # all zones (~10-20 min)
uv run --env-file .env python scripts/pool_zones.py          # pooled across zones
uv run --env-file .env python scripts/spillover_fit.py       # spillover around zones
uv run --env-file .env python scripts/naive_baseline.py      # naive before/after comparison
uv run --env-file .env python scripts/export_bundle.py       # results bundle for the app
uv run --env-file .env pytest -m db       # database tests (throwaway caz_test database)
docker compose down                       # stop (data kept in a Docker volume)
```

## Licences
Code: MIT (see `LICENSE`). Data:
- Air quality © Crown copyright (DEFRA), OGL v3.0; cite openair (Carslaw & Ropkins, 2012).
- Weather: ERA5 (Copernicus Climate Change Service) via Open-Meteo (CC BY 4.0).
- Zone boundaries: OpenStreetMap (© OpenStreetMap contributors, ODbL 1.0) for eight zones; Sheffield City Council (OGL v3.0); Bradford and Portsmouth from the councils' own maps, which state no licence (OpenStreetMap has neither zone). They are included only to make the analysis reproducible and will be removed at the council's request. `data/reference/zone_boundaries.geojson` is under the ODbL.
