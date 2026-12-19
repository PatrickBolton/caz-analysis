"""The Streamlit dashboard (caz.dashboard): every page renders without an error, on the
made-up bundle (conftest.py) and on the committed one, using Streamlit's test harness."""

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from caz import app as ca  # noqa: E402
from caz import dashboard  # noqa: E402

PAGES = list(dashboard.PAGES)
HAS_BUNDLE = (ca.BUNDLE_DIR / "manifest.json").exists()


def page_script(key: str, bundle_dir: str | None) -> None:
    """Run inside AppTest (its own script), so it imports what it needs."""
    from caz.dashboard import run_page

    run_page(key, bundle_dir)


def render(key: str, bundle_dir: str | None) -> AppTest:
    at = AppTest.from_function(page_script, args=(key, bundle_dir), default_timeout=60)
    return at.run()


@pytest.mark.parametrize("key", PAGES)
def test_every_page_renders_on_the_fake_bundle(key, fake_bundle_dir) -> None:
    at = render(key, str(fake_bundle_dir))
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not HAS_BUNDLE, reason="no committed bundle")
@pytest.mark.parametrize("key", PAGES)
def test_every_page_renders_on_the_committed_bundle(key) -> None:
    at = render(key, None)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not HAS_BUNDLE, reason="no committed bundle")
def test_scenario_widgets_change_the_city_outlook() -> None:
    at = render("scenario", None)
    at.selectbox[0].select("leicester").run()
    at.selectbox[1].select(30.0).run()
    at.radio[0].set_value("commercial").run()
    assert not at.exception
    table = at.dataframe[-1].value
    assert "P(below 30)" in table.columns and len(table) > 0


@pytest.mark.skipif(not HAS_BUNDLE, reason="no committed bundle")
def test_zone_page_switches_zone() -> None:
    at = render("zone", None)
    at.selectbox[0].select("tyneside").run()
    assert not at.exception
    assert at.metric[0].value == ca.Bundle().zone("tyneside")["class"]


def test_interval_formatting() -> None:
    assert dashboard.with_interval(-1.1, -2.92, 0.74) == "−1.10 [−2.92, +0.74]"
    assert dashboard.with_interval(float("nan"), 0, 0) == "-"
