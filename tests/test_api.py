"""The model service (caz.api), on a made-up bundle (conftest.py)."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from caz import api  # noqa: E402
from caz import app as ca  # noqa: E402
from caz import scenario as sc  # noqa: E402


@pytest.fixture(scope="module")
def client(fake_bundle_dir) -> TestClient:
    return TestClient(api.create_app(ca.Bundle(fake_bundle_dir)))


def test_zones_and_one_zone(client) -> None:
    zones = client.get("/zones").json()
    assert [z["zone_id"] for z in zones] == ["a", "b"]
    assert zones[0]["zone_class"] == "C" and zones[0]["year1"]["flags"] == ["S"]
    detail = client.get("/zones/b").json()
    assert detail["unit"] == ca.UNIT
    assert [e["window"] for e in detail["effects"]] == ["year1", "year2"]
    assert detail["zone"]["decision_date"] is None


def test_every_effect_comes_with_its_interval(client) -> None:
    for e in client.get("/zones/a").json()["effects"]:
        assert e["lower_95"] < e["effect"] < e["upper_95"]
    for url in ("/pooled", "/class-question", "/spillover", "/scenario/change"):
        for row in client.get(url).json():
            assert row["lower_95"] < row["mean"] < row["upper_95"], url


def test_weeks_and_estimates_allow_missing_values(client) -> None:
    weeks = client.get("/zones/a/weeks").json()
    assert weeks[1]["treated"] is None and weeks[1]["synthetic"] == 29.5
    skipped = [e for e in client.get("/zones/a/estimates").json() if e["status"] == "skipped"]
    assert skipped[0]["effect"] is None and skipped[0]["detail"] == "no year 2 yet"


def test_scenario_change_and_thresholds(client) -> None:
    rows = client.get("/scenario/change", params={"threshold": [2, 1]}).json()
    assert [r["zone_class"] for r in rows] == ["commercial", "cars"]
    assert [p["threshold"] for p in rows[0]["curve"]] == [1.0, 2.0]
    assert len(client.get("/scenario/change").json()[0]["curve"]) == len(ca.THRESHOLDS)
    assert client.get("/scenario/change", params={"threshold": -1}).status_code == 422


def test_targets_and_city_outlook(client) -> None:
    targets = client.get("/scenario/targets").json()
    assert {t["value"] for t in targets} == set(sc.TARGETS)
    assert {float(t) for t in api.TargetValue} == set(sc.TARGETS)
    out = client.get("/scenario/cities/x", params={"zone_class": "commercial", "target": 30})
    assert out.status_code == 200
    body = out.json()
    assert body["target"] == 30.0 and body["target_name"] == "WHO interim target 2"
    assert [m["monitor"] for m in body["monitors"]] == ["AURN X1", "AURN X2"]
    assert body["note"] == ca.CITY_NOTE
    assert client.get("/scenario/cities/y").json()["monitors"] == []


@pytest.mark.parametrize(("url", "status"), [
    ("/zones/nowhere", 404), ("/zones/nowhere/weeks", 404), ("/pooled?version=nope", 404),
    ("/spillover?version=nope", 404), ("/spillover?model=nope", 422),
    ("/scenario/cities/nowhere", 404), ("/scenario/cities/x?target=35", 422),
    ("/scenario/cities/x?zone_class=lorries", 422),
])  # fmt: skip
def test_bad_requests(client, url, status) -> None:
    assert client.get(url).status_code == status


def test_health_manifest_and_docs(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/manifest").json()["git_commit"] == "test"
    assert "/scenario/cities/{city_id}" in client.get("/openapi.json").json()["paths"]
