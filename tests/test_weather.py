"""ERA5 weather from Open-Meteo: tidying and validation (no downloads)."""

import datetime as dt

import pandera.errors
import pytest

from caz import weather
from caz.weather import VARIABLES, cell_table

DAY = dt.date(2023, 1, 1)


def response(lat: float = 51.5, lon: float = -2.5, **override: float) -> dict:
    """An Open-Meteo-like response for 1 January 2023 plus the extra day it is asked for."""
    hours = 48
    values = {"wind_speed_10m": 3.0, "wind_direction_10m": 200.0, "temperature_2m": 6.0,
              "relative_humidity_2m": 85.0, "surface_pressure": 1010.0,
              "boundary_layer_height": 400.0, "shortwave_radiation": 0.0, "cloud_cover": 90.0,
              "precipitation": 0.1} | override  # fmt: skip
    hourly = {"time": [f"2023-01-{1 + h // 24:02d}T{h % 24:02d}:00" for h in range(hours)]}
    hourly |= {name: [values[name]] * hours for name in VARIABLES}
    return {"latitude": lat, "longitude": lon, "hourly": hourly}


def test_a_valid_cell_gives_one_row_per_hour() -> None:
    table = cell_table(response(), 51.5, -2.5, DAY, DAY)
    assert len(table) == 24
    assert list(table.columns) == ["measured_at", *VARIABLES.values()]
    assert str(table["measured_at"].dt.tz) == "UTC"


def test_a_response_for_another_grid_point_is_refused() -> None:
    with pytest.raises(ValueError, match="asked for cell"):
        cell_table(response(lat=51.75), 51.5, -2.5, DAY, DAY)


def test_land_cell_asks_for_the_location_with_land_selection(monkeypatch) -> None:
    """land_cell returns the grid point the API served, waiting once on a rate limit."""
    asked, statuses = [], [429, 200]

    class Reply:
        def __init__(self, status: int) -> None:
            self.status_code, self.text = status, "limit"

        def raise_for_status(self) -> None:
            assert self.status_code == 200

        def json(self) -> dict:
            return {"latitude": 57.25, "longitude": -2.25}

    def fake_get(url, params, timeout):
        asked.append(params)
        return Reply(statuses.pop(0))

    monkeypatch.setattr(weather.requests, "get", fake_get)
    monkeypatch.setattr(weather.time, "sleep", lambda s: None)
    assert weather.land_cell(57.15, -2.09) == (57.25, -2.25)
    assert len(asked) == 2  # retried after the 429
    assert asked[0]["cell_selection"] == "land" and asked[0]["latitude"] == 57.15


@pytest.mark.parametrize(
    "override",
    [
        {"relative_humidity_2m": 140.0},
        {"surface_pressure": 101000.0},
        {"wind_speed_10m": -1.0},
    ],  # fmt: skip
)
def test_values_outside_physical_bounds_are_refused(override: dict) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        cell_table(response(**override), 51.5, -2.5, DAY, DAY)


def test_missing_boundary_layer_height_is_allowed() -> None:
    """Open-Meteo's ERA5 has no boundary-layer height for January-June 2024."""
    table = cell_table(response(boundary_layer_height=None), 51.5, -2.5, DAY, DAY)
    assert table["blh"].isna().all()
    with pytest.raises(pandera.errors.SchemaError):
        cell_table(response(temperature_2m=None), 51.5, -2.5, DAY, DAY)
