"""The model service: a read-only HTTP API over the results bundle (Phase 4).

A thin layer over caz.app, so the API and the Streamlit dashboard give the same numbers.
The response models (Pydantic) make the contract explicit: every effect field comes with
its 95% interval, and the interactive documentation at /docs is generated from them.
The Phase 5 assistant will call these endpoints as tools, so it can only quote numbers
that come from the bundle.

Run locally (from the project root):
    uv run uvicorn caz.api:app --reload
then open http://127.0.0.1:8000/docs
"""

import datetime as dt
from enum import IntEnum
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from caz import app as ca
from caz import scenario as sc

ZoneClass = Literal["commercial", "cars"]
Window = Literal["year1", "year2", "all"]
Threshold = Annotated[float, Field(ge=0, le=20)]  # µg/m³


class TargetValue(IntEnum):
    """Annual-mean targets offered (µg/m³): scenario.TARGETS."""

    legal_limit = 40
    who_interim_2 = 30
    who_interim_3 = 20
    who_guideline = 10


class Zone(BaseModel):
    zone_id: str
    city: str
    country: str
    zone_class: str
    charges_cars: bool
    charging_start: dt.date
    decision_date: dt.date | None
    lat: float
    lon: float


class ZoneEffect(BaseModel):
    """A main estimate: zone-average weather-normalised NO2, augmented synthetic control,
    95% placebo interval."""

    window: Window
    effect: float
    lower_95: float
    upper_95: float
    p_value: float | None
    n_placebos: int | None
    flags: list[str]


class ZoneDetail(BaseModel):
    zone: Zone
    unit: str
    effects: list[ZoneEffect]


class ZoneSummary(Zone):
    year1: ZoneEffect | None


class Week(BaseModel):
    """One week; treated and gap are missing in weeks without enough monitor data."""

    week_start: dt.date
    treated: float | None
    synthetic: float
    gap: float | None


class Estimate(BaseModel):
    """Any stored zone estimate (also per monitor and ring, and other specifications)."""

    unit: str
    location: str
    specification: str
    method: str
    start_kind: str
    window_name: str | None
    status: str
    detail: str | None
    effect: float | None
    lower_95: float | None
    upper_95: float | None
    p_value: float | None
    flags: list[str]


class Posterior(BaseModel):
    """Posterior summary: mean, sd, 95% credible interval, P(reduction)."""

    quantity: str
    label: str
    mean: float
    sd: float
    lower_95: float
    upper_95: float
    p_reduction: float


class SpilloverPosterior(Posterior):
    p_positive: float


class CurvePoint(BaseModel):
    threshold: float
    p_cut_larger: float


class ClassChange(BaseModel):
    """Predicted year-1 change for a new zone of one class (µg/m³)."""

    zone_class: ZoneClass
    name: str
    mean: float
    lower_95: float
    upper_95: float
    p_reduction: float
    curve: list[CurvePoint]


class Change(BaseModel):
    mean: float
    lower_95: float
    upper_95: float
    p_reduction: float


class Target(BaseModel):
    value: float
    name: str


class City(BaseModel):
    city_id: str
    city: str
    country: str
    role: str
    lat: float
    lon: float
    n_monitors: int
    max_level: float | None


class MonitorOutlook(BaseModel):
    monitor: str
    site_name: str
    site_class: str
    lat: float
    lon: float
    valid_days: int
    level: float
    expected: float
    lower_95: float
    upper_95: float
    change: float
    change_lower_95: float
    change_upper_95: float
    above_target_now: bool
    p_below_target: float


class CityOutlook(BaseModel):
    city_id: str
    city: str
    role: str
    zone_class: ZoneClass
    class_name: str
    target: float
    target_name: str
    level_year: int | None
    unit: str
    percent_change: Change
    monitors: list[MonitorOutlook]
    note: str


def zone_model(row: dict) -> Zone:
    return Zone(**{k: v for k, v in row.items() if k != "class"}, zone_class=row["class"])


def effect_model(row: dict) -> ZoneEffect:
    return ZoneEffect(window=row["window_name"], **row)


def create_app(bundle: ca.Bundle | None = None) -> FastAPI:
    """The API over one bundle (default: data/bundle, or $CAZ_BUNDLE)."""
    b = bundle or ca.Bundle()
    api = FastAPI(
        title="CAZ-analysis model service",
        description="Effects of UK Clean Air Zones and Scottish Low Emission Zones on NO2, "
        "and a scenario tool, read from the results bundle. Effects are in µg/m³ of "
        "weather-normalised NO2, each with a 95% interval.",
        version=b.manifest.get("git_commit") or "dev",
    )

    def found(call, *args):
        """Run a bundle lookup; unknown ids become 404."""
        try:
            return call(*args)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err.args[0])) from None

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.get("/manifest")
    def manifest() -> dict:
        """When and from which runs and commit the bundle was exported."""
        return b.manifest

    @api.get("/zones")
    def zones() -> list[ZoneSummary]:
        """The nine zones with their year-1 main estimate."""
        year1 = {r["zone_id"]: effect_model(r) for r in ca.records(b.headline())
                 if r["window_name"] == "year1"}  # fmt: skip
        return [ZoneSummary(**zone_model(r).model_dump(), year1=year1.get(r["zone_id"]))
                for r in ca.records(b.zones())]  # fmt: skip

    @api.get("/zones/{zone_id}")
    def zone(zone_id: str) -> ZoneDetail:
        """One zone's main estimates in each window, with flags (S, M, F)."""
        effects = found(b.headline, zone_id)
        row = ca.records(b.zones().query("zone_id == @zone_id"))[0]
        return ZoneDetail(zone=zone_model(row), unit=ca.UNIT,
                          effects=[effect_model(r) for r in ca.records(effects)])  # fmt: skip

    @api.get("/zones/{zone_id}/weeks")
    def zone_weeks(zone_id: str) -> list[Week]:
        """Weekly NO2 inside the zone and its synthetic control (main specification)."""
        return [Week(**r) for r in ca.records(found(b.zone_weeks, zone_id))]

    @api.get("/zones/{zone_id}/estimates")
    def zone_estimates(zone_id: str) -> list[Estimate]:
        """Every stored estimate for the zone: other specifications, monitors and rings."""
        return [Estimate(**r) for r in ca.records(found(b.zone_estimates, zone_id))]

    @api.get("/pooled")
    def pooled(version: str = "main") -> list[Posterior]:
        """Pooling model summaries (zone means by class, shrunken zone effects, predictions
        for a new zone). Versions: see /pooled/versions."""
        return [Posterior(**r) for r in ca.records(found(b.pooled, version))]

    @api.get("/pooled/versions")
    def pooled_versions() -> list[str]:
        return b.pooled_versions()

    @api.get("/class-question")
    def class_question(version: str = "main") -> list[Posterior]:
        """Commercial-only against car-charging zones: means, difference, between-zone sd,
        predictions for a new zone."""
        return [Posterior(**r) for r in ca.records(found(b.class_question, version))]

    @api.get("/spillover")
    def spillover(
        model: Literal["main", "site_class"] = "main", version: str = "main"
    ) -> list[SpilloverPosterior]:
        """Spillover model summaries: rings (main) or with the roadside term (site_class)."""
        return [SpilloverPosterior(**r) for r in ca.records(found(b.spillover, model, version))]

    @api.get("/scenario/change")
    def scenario_change(
        threshold: Annotated[list[Threshold] | None, Query()] = None,
    ) -> list[ClassChange]:
        """Predicted year-1 change for a new zone of each class, with P(cut > threshold).
        Default thresholds 0 to 5 µg/m³ in steps of 0.25."""
        thresholds = ca.THRESHOLDS if not threshold else sorted(threshold)
        return [ClassChange(**r) for r in ca.records(b.change_by_class(thresholds))]

    @api.get("/scenario/targets")
    def targets() -> list[Target]:
        """The annual-mean targets offered: the legal limit and the WHO 2021 levels."""
        return [Target(value=v, name=n) for v, n in sc.TARGETS.items()]

    @api.get("/cities")
    def cities() -> list[City]:
        """Cities without a charging zone, for the scenario tool."""
        return [City(**r) for r in ca.records(b.cities())]

    @api.get("/scenario/cities/{city_id}")
    def city_outlook(
        city_id: str,
        zone_class: ZoneClass = "cars",
        target: TargetValue = TargetValue.legal_limit,
    ) -> CityOutlook:
        """Each monitor's expected annual mean and change after a zone of the chosen class,
        with 95% intervals and P(below target)."""
        out = found(b.city_outlook, city_id, zone_class, float(target))
        return CityOutlook(**out | {"unit": ca.UNIT, "monitors": ca.records(out["monitors"])})

    return api


app = create_app()
