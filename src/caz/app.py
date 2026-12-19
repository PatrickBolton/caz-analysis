"""Read the results bundle (caz.bundle) for the app: one module that the FastAPI service
(caz.api) and the Streamlit dashboard both call, so they always show the same numbers
(Phase 4; DECISIONS.md 2026-12-19).

Every number the app shows comes from here, read from the bundle files, and every effect
comes with its 95% interval. Nothing here touches the database or PyMC.
"""

import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from caz import scenario as sc

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = Path(os.environ.get("CAZ_BUNDLE", ROOT / "data" / "bundle"))
UNIT = "µg/m³"
WINDOWS = {"year1": "Year 1", "year2": "Year 2", "all": "All weeks to 2025"}
HEADLINE = {"unit": "zone", "location": "inside", "specification": "main",
            "method": "augmented", "start_kind": "charging_start"}  # fmt: skip
FLAGS = {  # zone_results column -> flag letter (RESULTS.md, "Flags")
    "shift_flagged": "S",  # lasting pre-period level shift, beyond 95% of placebos
    "method_disagrees": "M",  # augmented and plain synthetic control disagree
    "fragile": "F",  # rests on one control site or city
}
CLASS_QUANTITIES = ("mu", "mu_cars", "delta", "sigma_tau", "tau_new", "tau_new_cars")
THRESHOLDS = np.round(np.arange(0.0, 5.01, 0.25), 2)  # µg/m³, for P(cut > t)
CITY_NOTE = (
    "Levels are national-network monitors (AURN and regional networks), not council "
    "diffusion tubes, so they miss most roadside hotspots. The change applies the pooled "
    "prediction for a typical new zone, as a percentage, to each monitor's 2025 mean."
)


def flags(row: pd.Series) -> list[str]:
    """The flag letters of one zone_results row."""
    return [letter for column, letter in FLAGS.items() if bool(row.get(column))]


class Bundle:
    """The results bundle in a folder (default data/bundle, or $CAZ_BUNDLE). Files are read
    on first use and kept."""

    def __init__(self, path: Path | str = BUNDLE_DIR) -> None:
        self.path = Path(path)
        self._tables: dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        """One bundle table (callers must not modify it)."""
        if name not in self._tables:
            file = self.path / f"{name}.parquet"
            if not file.exists():
                raise FileNotFoundError(f"{file} missing: run scripts/export_bundle.py")
            self._tables[name] = pd.read_parquet(file)
        return self._tables[name]

    @cached_property
    def manifest(self) -> dict:
        return json.loads((self.path / "manifest.json").read_text())

    @cached_property
    def boundaries(self) -> dict:
        """Zone boundaries as a GeoJSON FeatureCollection."""
        return json.loads((self.path / "boundaries.geojson").read_text())

    # zones ------------------------------------------------------------------------
    def zones(self) -> pd.DataFrame:
        """The nine zones, by charging start."""
        return self.table("zones")

    def zone(self, zone_id: str) -> pd.Series:
        z = self.zones()
        if zone_id not in set(z["zone_id"]):
            raise KeyError(f"unknown zone {zone_id!r}")
        return z.set_index("zone_id").loc[zone_id]

    def headline(self, zone_id: str | None = None) -> pd.DataFrame:
        """Main estimates (zone average, augmented synthetic control, charging start) in each
        window, with placebo intervals and flags."""
        e = self.table("zone_estimates")
        keep = np.logical_and.reduce([e[c] == v for c, v in HEADLINE.items()])
        e = e[keep & e["window_name"].isin(list(WINDOWS)) & (e["status"] == "done")]
        if zone_id is not None:
            self.zone(zone_id)
            e = e[e["zone_id"] == zone_id]
        order = {w: i for i, w in enumerate(WINDOWS)}
        e = e.assign(flags=e.apply(flags, axis=1), _o=e["window_name"].map(order))
        cols = ["zone_id", "window_name", "effect", "lower_95", "upper_95", "p_value",
                "n_placebos", "rmspe_pre", "flags"]  # fmt: skip
        return e.sort_values(["zone_id", "_o"])[cols].reset_index(drop=True)

    def zone_estimates(self, zone_id: str) -> pd.DataFrame:
        """Every stored estimate for one zone: specifications, monitors, rings, windows."""
        self.zone(zone_id)
        e = self.table("zone_estimates")
        e = e[e["zone_id"] == zone_id]
        return e.assign(flags=e.apply(flags, axis=1)).reset_index(drop=True)

    def zone_weeks(self, zone_id: str) -> pd.DataFrame:
        """Weekly weather-normalised NO2 inside the zone and its synthetic control."""
        self.zone(zone_id)
        w = self.table("zone_weeks")
        return w[w["zone_id"] == zone_id].reset_index(drop=True)

    def monitors(self, area_id: str | None = None) -> pd.DataFrame:
        """Monitors used in the study (zones: inside, edge, outside; control cities)."""
        m = self.table("monitors")
        return m if area_id is None else m[m["area_id"] == area_id].reset_index(drop=True)

    # pooled and spillover ------------------------------------------------------------
    def pooled(self, version: str = "main") -> pd.DataFrame:
        """Posterior summaries of the pooling model for one version."""
        p = self.table("pooled_estimates")
        if version not in set(p["version"]):
            raise KeyError(f"unknown pooled version {version!r}")
        return p[p["version"] == version].rename(columns={"p_negative": "p_reduction"})

    def class_question(self, version: str = "main") -> pd.DataFrame:
        """The class comparison: commercial-only and car-charging means, their difference,
        the between-zone sd and the predictions for a new zone of each class."""
        p = self.pooled(version).set_index("quantity")
        return p.loc[list(CLASS_QUANTITIES)].reset_index()

    def pooled_versions(self) -> list[str]:
        return sorted(self.table("pooled_estimates")["version"].unique())

    def spillover(self, model: str = "main", version: str = "main") -> pd.DataFrame:
        """Posterior summaries of the spillover model ("main": rings; "site_class": with the
        roadside-against-background term)."""
        s = self.table("spillover_estimates")
        s = s[(s["model"] == model) & (s["version"] == version)]
        if s.empty:
            raise KeyError(f"unknown spillover model/version {model!r}/{version!r}")
        return s.rename(columns={"p_negative": "p_reduction"}).reset_index(drop=True)

    # scenario ---------------------------------------------------------------------
    def draws(self, version: str, quantity: str) -> np.ndarray:
        d = self.table("pooled_draws")
        d = d[d["version"] == version]
        if d.empty or quantity not in d:
            raise KeyError(f"no draws of {quantity!r} in version {version!r}")
        return d[quantity].to_numpy(dtype=float)  # stored as float32

    def change_by_class(self, thresholds: np.ndarray = THRESHOLDS) -> pd.DataFrame:
        """For a new zone of each class: the predicted year-1 change (µg/m³) with its 95%
        interval and P(reduction), and P(cut > t) at each threshold (list column `curve`)."""
        rows = []
        for cls, quantity in sc.CLASSES.items():
            draws = self.draws("main", quantity)
            probs = sc.p_cut_larger_than(draws, thresholds)
            rows.append({"zone_class": cls, "name": sc.CLASS_NAMES[cls],
                         **sc.summarise_change(draws),
                         "curve": [{"threshold": float(t), "p_cut_larger": float(p)}
                                   for t, p in zip(thresholds, probs, strict=True)]})  # fmt: skip
        return pd.DataFrame(rows)

    def cities(self) -> pd.DataFrame:
        """Control cities (no charging zone), with the number of monitors that have a 2025
        annual mean and the highest of those means."""
        levels = self.table("city_levels").groupby("city_id")["level"]
        stats = pd.DataFrame({"n_monitors": levels.size(), "max_level": levels.max()})
        c = self.table("cities").join(stats, on="city_id")
        return c.assign(n_monitors=c["n_monitors"].fillna(0).astype(int))

    def city_outlook(self, city_id: str, zone_class: str = "cars",
                     target: float = sc.LEGAL_LIMIT) -> dict:  # fmt: skip
        """Each monitor's expected 2025-level annual mean and change after a zone of the
        given class, with 95% intervals and P(below target), from the log version."""
        cities = self.cities().set_index("city_id")
        if city_id not in cities.index:
            raise KeyError(f"unknown city {city_id!r}")
        if zone_class not in sc.CLASSES:
            raise KeyError(f"unknown zone class {zone_class!r}")
        percent = sc.percent_from_log(self.draws("log", sc.CLASSES[zone_class]))
        levels = self.table("city_levels")
        levels = levels[levels["city_id"] == city_id].reset_index(drop=True)
        monitors = sc.monitor_outlook(levels, percent, target) if len(levels) else levels
        return {
            "city_id": city_id, "city": cities.loc[city_id, "city"],
            "role": cities.loc[city_id, "role"], "zone_class": zone_class,
            "class_name": sc.CLASS_NAMES[zone_class], "target": float(target),
            "target_name": sc.TARGETS.get(float(target), "custom target"),
            "level_year": self.manifest.get("level_year"),
            "percent_change": sc.summarise_change(percent), "monitors": monitors,
            "note": CITY_NOTE,
        }  # fmt: skip


def records(frame: pd.DataFrame) -> list[dict]:
    """DataFrame rows as dicts with NaN as None (JSON has no NaN)."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")
