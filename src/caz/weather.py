"""Hourly ERA5 reanalysis weather for a location, from the Open-Meteo archive API.

ERA5 (ECMWF) is on a 0.25 degree grid (~25 km); Open-Meteo serves it for any
coordinates, free and without an account. Data licence: ERA5 under the
Copernicus licence; Open-Meteo CC BY 4.0 (see docs/DATA_SOURCES.md).

Timing: openair concentrations are hour-beginning (00:00 = mean over 00:00-01:00).
Open-Meteo gives most variables at the instant of the hour, but radiation and
precipitation as the total or mean over the *preceding* hour, so those two are
moved back one hour to cover the same interval as the concentration.
"""

import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT_S = 120
# The free API limits weighted calls per minute, hour and day; a 10-year request
# for 9 variables weighs a few hundred calls. On HTTP 429, wait and try again.
RATE_LIMIT_WAITS_S = (65, 300, 900, 1800, 3600)

# Open-Meteo variable -> our column (names as in Liu et al. 2023, Fig. 6, where they exist)
VARIABLES = {
    "wind_speed_10m": "ws",  # m/s
    "wind_direction_10m": "wd",  # degrees
    "temperature_2m": "temp",  # degrees C
    "relative_humidity_2m": "rh",  # %
    "surface_pressure": "sp",  # hPa
    "boundary_layer_height": "blh",  # m
    "shortwave_radiation": "ssr",  # W/m2, preceding-hour mean
    "cloud_cover": "tcc",  # %
    "precipitation": "tp",  # mm, preceding-hour sum
}
PRECEDING_HOUR = ["ssr", "tp"]  # shifted back one hour (see module docstring)
CELL_DEG = 0.25  # ERA5 grid spacing


def _bounded(low: float, high: float, nullable: bool = False) -> pa.Column:
    """A weather column within physical bounds; missing only where allowed."""
    return pa.Column(float, pa.Check.in_range(low, high), coerce=True, nullable=nullable)


# Bounds catch broken responses (wrong units, fill values), not unusual weather.
ERA5_SCHEMA = pa.DataFrameSchema(
    {
        "measured_at": pa.Column(
            "datetime64[ns, UTC]",
            pa.Check(lambda t: (t.dt.minute == 0) & (t.dt.second == 0), error="not on the hour"),
            unique=True,
        ),
        "ws": _bounded(0, 75),
        "wd": _bounded(0, 360),
        "temp": _bounded(-40, 45),
        "rh": _bounded(0, 100),
        "sp": _bounded(800, 1100),
        "blh": _bounded(0, 6000, nullable=True),  # missing Jan-Jun 2024 at Open-Meteo
        "ssr": _bounded(0, 1400),
        "tcc": _bounded(0, 100),
        "tp": _bounded(0, 200),
    },
    strict=True,
)


def _get(params: dict) -> dict:
    """GET from the archive API, waiting and retrying on HTTP 429 (rate limit)."""
    for wait in (*RATE_LIMIT_WAITS_S, None):
        response = requests.get(ARCHIVE_URL, params=params, timeout=TIMEOUT_S)
        if response.status_code != 429 or wait is None:
            break
        reason = response.text[:200]
        print(f"  Open-Meteo rate limit ({reason}); waiting {wait} s", flush=True)
        time.sleep(wait)
    response.raise_for_status()
    return response.json()


def land_cell(lat: float, lon: float) -> tuple[float, float]:
    """The ERA5 grid point Open-Meteo serves for a location (a cheap one-day request).

    cell_selection=land: the nearest cell that is mostly land. For a monitor on the
    coast the strictly nearest cell can be mostly sea (Aberdeen, Plymouth,
    Portsmouth), whose weather is not the monitor's (wind, temperature, mixing).
    Asking with the monitor's own coordinates matters: asked for a sea cell's
    centre, the API can pick a farther land cell than for the monitor itself.
    """
    data = _get({"latitude": lat, "longitude": lon, "start_date": "2020-01-01",
                 "end_date": "2020-01-01", "hourly": "temperature_2m", "models": "era5",
                 "cell_selection": "land"})  # fmt: skip
    return served_cell(data)


def fetch_era5(
    lat: float, lon: float, start: dt.date, end: dt.date, cache: Path, refresh: bool = False
) -> dict:
    """Raw Open-Meteo response for one location and period, cached as JSON."""
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        # one extra day, so the last hours can take their shifted values
        "end_date": (end + dt.timedelta(days=1)).isoformat(),
        "hourly": ",".join(VARIABLES),
        "models": "era5",
        "cell_selection": "land",  # the API default, stated (see land_cell)
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    data = _get(params)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def era5_table(data: dict, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Hourly weather from fetch_era5 as a table: measured_at (UTC, hour-beginning) + VARIABLES."""
    hourly = data["hourly"]
    df = pd.DataFrame({ours: hourly[theirs] for theirs, ours in VARIABLES.items()})
    df.insert(0, "measured_at", pd.to_datetime(hourly["time"]).tz_localize("UTC"))
    for column in PRECEDING_HOUR:
        df[column] = df[column].shift(-1)  # value labelled 11:00 covers 10:00-11:00
    first = pd.Timestamp(start, tz="UTC")
    last = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    df = df[df["measured_at"].between(first, last)].reset_index(drop=True)
    if df["measured_at"].duplicated().any() or len(df) != (end - start).days * 24 + 24:
        raise ValueError("ERA5 table does not have exactly one row per hour")
    return df


def served_cell(data: dict) -> tuple[float, float]:
    """The grid point Open-Meteo actually served (latitude, longitude)."""
    return float(data["latitude"]), float(data["longitude"])


def cell_table(
    data: dict, cell_lat: float, cell_lon: float, start: dt.date, end: dt.date
) -> pd.DataFrame:
    """era5_table for a grid cell, checked: the response is for exactly that cell and
    passes ERA5_SCHEMA.

    Cells come from land_cell, so they are land cells and the API serves them as
    asked; any other grid point means the request did not mean what we think.
    """
    lat, lon = served_cell(data)
    if abs(lat - cell_lat) > 0.01 or abs(lon - cell_lon) > 0.01:
        raise ValueError(f"asked for cell ({cell_lat}, {cell_lon}), got ({lat}, {lon})")
    table = era5_table(data, start, end)
    table["measured_at"] = table["measured_at"].astype("datetime64[ns, UTC]")
    return ERA5_SCHEMA.validate(table)
