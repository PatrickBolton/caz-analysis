"""The Streamlit dashboard (Phase 4): five pages over the results bundle, via caz.app.

Pages: map of zones and monitors; one zone against its synthetic control; the pooled
estimates and the class question; the scenario tool; about. Run from the project root:
    uv run streamlit run app/streamlit_app.py

Wording rule (DECISIONS.md 2026-12-19): every number shown is read from the bundle through
caz.app (none is typed into the text), and every effect is shown with its 95% interval.
Colours are the validated categorical slots used in the RESULTS.md figures.
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from caz import app as ca
from caz import scenario as sc

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK_2 = "#666666"
AXIS_WIDTH = 45  # px, so stacked time charts line up
AXIS_HEIGHT = 70  # px: Streamlit sizes the whole chart, axis and legend included
CLASS_COLOURS = {"commercial": BLUE, "cars": ORANGE}
LOCATION_COLOURS = {"inside": BLUE, "edge": ORANGE, "outside": GREY, "control": AQUA}
SPEC_NAMES = {
    "main": "Main: augmented synthetic control",
    "plain": "Plain synthetic control",
    "did": "Difference-in-differences",
    "log": "Log scale (difference in ln NO2, not µg/m³)",
    "no_covid": "Without the COVID weeks",
    "anticipation": "From the decision date (anticipation)",
}
GITHUB = "https://github.com/PatrickBolton/caz-analysis"


# formatting -------------------------------------------------------------------------
def signed(x: float, digits: int = 2) -> str:
    """+1.23 / −1.23 (with a true minus sign)."""
    return f"{x:+.{digits}f}".replace("-", "−")


def with_interval(est: float, lo: float, hi: float, digits: int = 2) -> str:
    """'−1.10 [−2.92, +0.74]'; a dash if the estimate is missing."""
    if pd.isna(est):
        return "-"
    return f"{signed(est, digits)} [{signed(lo, digits)}, {signed(hi, digits)}]"


def hex_rgb(colour: str) -> list[int]:
    return [int(colour[i : i + 2], 16) for i in (1, 3, 5)]


@st.cache_resource
def load_bundle(path: str | None) -> ca.Bundle:
    return ca.Bundle(path) if path else ca.Bundle()


def forest(frame: pd.DataFrame, y: str, colour: str | None = None,
           domain: list | None = None, palette: list | None = None,
           title: str = f"Effect ({ca.UNIT})", sort: list | None = None,
           offset: str | None = None, hollow: tuple[str, str] | None = None,
           row: int = 30) -> alt.LayerChart:  # fmt: skip
    """Points with 95% intervals (columns est, lo, hi, text) against a zero line. `offset`
    splits each row by a field; `hollow` = (field, value) draws those points open."""
    scale = alt.Scale(domain=domain, range=palette) if domain else alt.Scale()
    if colour:
        legend = alt.Legend(title=None, orient="top", labelLimit=400)
        enc_colour = alt.Color(f"{colour}:N", scale=scale, legend=legend)
    else:
        enc_colour = alt.value(BLUE)
    tips = [alt.Tooltip(f"{y}:N", title=" "), alt.Tooltip("text:N", title="Estimate [95%]")]
    tips += [alt.Tooltip(f"{f}:N", title=" ") for f in (offset, colour) if f]
    base = alt.Chart(frame).encode(
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=300)),
        color=enc_colour, tooltip=tips,
    )  # fmt: skip
    extra = {"yOffset": alt.YOffset(f"{offset}:N")} if offset else {}
    rules = base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title=title), x2="hi:Q", **extra)
    if hollow:
        field, value = hollow
        fill = alt.condition(f"datum['{field}'] == '{value}'", alt.value("white"),
                             alt.Fill(f"{colour}:N", scale=scale, legend=None)
                             if colour else alt.value(BLUE))  # fmt: skip
        points = base.mark_point(size=70, opacity=1, strokeWidth=2).encode(
            x="est:Q", fill=fill, **extra)  # fmt: skip
    else:
        points = base.mark_point(filled=True, size=70, opacity=1).encode(x="est:Q", **extra)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK_2, strokeDash=[4, 3])
    rows = frame[y].nunique() * (frame[offset].nunique() if offset else 1)
    return (zero.encode(x="x:Q") + rules + points).properties(height=AXIS_HEIGHT + row * rows)


# pages --------------------------------------------------------------------------------
def page_map(b: ca.Bundle) -> None:
    st.title("Clean Air Zones and Low Emission Zones")
    zones, monitors = b.zones(), b.monitors()
    st.markdown(
        f"The {len(zones)} zones studied (dark rings; zoom in for their boundaries), their "
        "monitors inside, at the edge "
        "(within 1 km) and outside, and the monitors in the control cities without a "
        "charging zone that provide the synthetic controls. Hover for names."
    )
    m = monitors.assign(colour=monitors["location"].map(lambda x: hex_rgb(LOCATION_COLOURS[x])))
    centres = zones.assign(name=zones["city"])
    layers = [
        pdk.Layer("ScatterplotLayer", centres, get_position=["lon", "lat"], filled=False,
                  stroked=True, get_line_color=[82, 81, 78, 230], get_radius=4000,
                  radius_min_pixels=11, line_width_min_pixels=2, pickable=True),
        pdk.Layer("GeoJsonLayer", b.boundaries, filled=True, stroked=True,
                  get_fill_color=[82, 81, 78, 50], get_line_color=[82, 81, 78, 220],
                  line_width_min_pixels=1, pickable=True),
        pdk.Layer("ScatterplotLayer", m, get_position=["lon", "lat"], get_fill_color="colour",
                  get_radius=600, radius_min_pixels=4, radius_max_pixels=9, stroked=True,
                  get_line_color=[255, 255, 255], line_width_min_pixels=1, pickable=True),
    ]  # fmt: skip
    tooltip = {"html": "<b>{name}{site_name}</b> {zone_id}<br/>{monitor} {site_class} {location}"}
    st.pydeck_chart(pdk.Deck(layers=layers, tooltip=tooltip, map_style=None,
                             initial_view_state=pdk.ViewState(latitude=54.3, longitude=-2.8,
                                                              zoom=4.8)))  # fmt: skip
    counts = monitors.groupby("location").size()
    legend = " &nbsp; ".join(
        f'<span style="color:{c}">&#9679;</span> {k}: {counts.get(k, 0)}'
        for k, c in LOCATION_COLOURS.items()
    )
    st.markdown(f"<small>{legend}</small>", unsafe_allow_html=True)  # fixed labels only

    st.subheader("Year-1 effect in each zone")
    st.markdown(
        f"Change in weather-normalised NO2 ({ca.UNIT}) inside each zone in its first year of "
        "charging, against its synthetic control, with 95% placebo intervals. "
        "Flags: **S** a level shift before the start; **M** the main and plain synthetic "
        "control disagree; **F** the estimate rests on one control site or city."
    )
    h = b.headline().query("window_name == 'year1'").set_index("zone_id")
    table = zones.set_index("zone_id").join(h, how="left")
    st.dataframe(pd.DataFrame({
        "Zone": table["city"], "Class": table["class"],
        "Charges cars": table["charges_cars"].map({True: "yes", False: "no"}),
        "Charging start": table["charging_start"],
        f"Year-1 effect [95%] ({ca.UNIT})": [with_interval(e, lo, hi) for e, lo, hi in
                                              zip(table["effect"], table["lower_95"],
                                                  table["upper_95"], strict=True)],
        "p (placebo)": table["p_value"].map(lambda p: "" if pd.isna(p) else f"{p:.2f}"),
        "Flags": table["flags"].map(lambda f: " ".join(f) if isinstance(f, list) else ""),
    }), hide_index=True, width="stretch")  # fmt: skip


def page_zone(b: ca.Bundle) -> None:
    st.title("One zone against its synthetic control")
    zones = b.zones()
    names = dict(zip(zones["zone_id"], zones["city"], strict=True))
    zone_id = st.selectbox("Zone", list(names), format_func=names.get)
    z = b.zone(zone_id)
    inside = b.monitors(zone_id).query("location == 'inside'")
    cols = st.columns(4)
    cols[0].metric("Class", z["class"])
    cols[1].metric("Charges private cars", "yes" if z["charges_cars"] else "no")
    cols[2].metric("Charging start", str(z["charging_start"]))
    cols[3].metric("Monitors inside", len(inside))

    weeks = b.zone_weeks(zone_id)
    start = pd.Timestamp(z["charging_start"])
    st.markdown(
        f"Weekly weather-normalised NO2 ({ca.UNIT}) averaged over the monitors inside the "
        "zone, and its synthetic control: a weighted mix of control-city monitors matched "
        "on the years before charging. The dashed line marks the charging start; below, "
        "the gap (zone minus synthetic control)."
    )
    st.altair_chart(series_chart(weeks, start), width="stretch")
    st.altair_chart(gap_chart(weeks, start), width="stretch")

    st.subheader("Effect with 95% placebo interval")
    h = b.headline(zone_id)
    h = h.assign(est=h["effect"], lo=h["lower_95"], hi=h["upper_95"],
                 window=h["window_name"].map(ca.WINDOWS),
                 text=[with_interval(*r) for r in
                       h[["effect", "lower_95", "upper_95"]].values])  # fmt: skip
    st.altair_chart(forest(h, "window", sort=list(ca.WINDOWS.values())), width="stretch")
    st.dataframe(pd.DataFrame({
        "Window": h["window"], f"Effect [95%] ({ca.UNIT})": h["text"],
        "p (placebo)": h["p_value"].map("{:.2f}".format),
        "Placebos": h["n_placebos"].astype("Int64"),
        "Flags": h["flags"].map(" ".join),
    }), hide_index=True, width="stretch")  # fmt: skip

    with st.expander("All estimates for this zone: other methods, each monitor, each ring"):
        e = b.zone_estimates(zone_id).query("status == 'done'")
        st.dataframe(pd.DataFrame({
            "Specification": e["specification"].map(lambda s: SPEC_NAMES.get(s, s)),
            "Unit": e["unit"].replace({"zone": "zone average"}), "Location": e["location"],
            "Start": e["start_kind"].str.replace("_", " "),
            "Window": e["window_name"].map(ca.WINDOWS),
            "Effect [95%]": [with_interval(*r) for r in
                             e[["effect", "lower_95", "upper_95"]].values],
            "p": e["p_value"].round(2), "Flags": e["flags"].map(" ".join),
        }), hide_index=True, width="stretch")  # fmt: skip
        skipped = b.zone_estimates(zone_id).query("status != 'done'")
        if len(skipped):
            st.caption("Not estimated: " + "; ".join(
                f"{r.unit} {r.specification} {r.window_name}: {r.detail}"
                for r in skipped.itertuples()))  # fmt: skip


def series_chart(weeks: pd.DataFrame, start: pd.Timestamp) -> alt.LayerChart:
    """Treated and synthetic lines with a crosshair tooltip listing both."""
    w = weeks.assign(week_start=pd.to_datetime(weeks["week_start"]))
    long = w.melt("week_start", ["treated", "synthetic"], var_name="series", value_name="no2")
    long["series"] = long["series"].map({"treated": "Inside the zone",
                                         "synthetic": "Synthetic control"})  # fmt: skip
    domain = ["Inside the zone", "Synthetic control"]
    hover = alt.selection_point(fields=["week_start"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")  # fmt: skip
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("week_start:T", title=None),
        y=alt.Y("no2:Q", title=f"NO2 ({ca.UNIT})", scale=alt.Scale(zero=False),
                axis=alt.Axis(minExtent=AXIS_WIDTH)),
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=[BLUE, ORANGE]),
                        legend=alt.Legend(title=None, orient="top")),
    )  # fmt: skip
    hit = alt.Chart(w).mark_rule(strokeWidth=12, opacity=0).encode(
        x="week_start:T",
        tooltip=[alt.Tooltip("week_start:T", title="Week of"),
                 alt.Tooltip("treated:Q", title="Inside", format=".1f"),
                 alt.Tooltip("synthetic:Q", title="Synthetic", format=".1f")],
    ).add_params(hover)  # fmt: skip
    cross = alt.Chart(w).mark_rule(color=INK_2).encode(x="week_start:T").transform_filter(hover)
    return (lines + start_rule(start) + hit + cross).properties(height=300)


def gap_chart(weeks: pd.DataFrame, start: pd.Timestamp) -> alt.LayerChart:
    w = weeks.assign(week_start=pd.to_datetime(weeks["week_start"]))
    line = alt.Chart(w).mark_line(strokeWidth=2, color=BLUE).encode(
        x=alt.X("week_start:T", title=None),
        y=alt.Y("gap:Q", title=f"Gap ({ca.UNIT})", axis=alt.Axis(minExtent=AXIS_WIDTH)),
        tooltip=[alt.Tooltip("week_start:T", title="Week of"),
                 alt.Tooltip("gap:Q", title="Gap", format="+.2f")],
    )  # fmt: skip
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK_2).encode(y="y:Q")
    return (zero + line + start_rule(start)).properties(height=180)


def start_rule(start: pd.Timestamp) -> alt.Chart:
    return alt.Chart(pd.DataFrame({"x": [start]})).mark_rule(
        color=INK_2, strokeDash=[5, 4]).encode(x="x:T")  # fmt: skip


def page_pooled(b: ca.Bundle) -> None:
    st.title("All zones together, and the class question")
    zones = b.zones()
    n_cars = int(zones["charges_cars"].sum())
    st.markdown(
        f"A Bayesian model combines the {len(zones)} year-1 estimates. Each zone's true effect "
        "is drawn from a distribution whose mean depends on whether the zone charges private "
        f"cars ({n_cars} zones) or only commercial vehicles ({len(zones) - n_cars}). Noisy "
        "estimates are pulled towards their class mean."
    )
    versions = b.pooled_versions()
    version = st.selectbox("Model version", versions, index=versions.index("main"),
                           help="'main' is the reported version; the others are "
                                "sensitivity checks (RESULTS.md).")  # fmt: skip
    q = b.class_question(version)
    q = q.assign(text=[with_interval(*r) for r in q[["mean", "lower_95", "upper_95"]].values])
    names = {"mu": "Commercial-only zone, mean", "mu_cars": "Zone also charging cars, mean",
             "delta": "Difference (cars minus commercial-only)",
             "sigma_tau": "Between-zone sd of true effects",
             "tau_new": "New commercial-only zone (prediction)",
             "tau_new_cars": "New zone charging cars (prediction)"}  # fmt: skip
    unit = "log scale" if version == "log" else ca.UNIT
    st.dataframe(pd.DataFrame({
        "Quantity": q["quantity"].map(names), f"Mean [95%] ({unit})": q["text"],
        "P(reduction)": [f"{p:.2f}" if k != "sigma_tau" else "" for k, p in
                         q[["quantity", "p_reduction"]].values],
    }), hide_index=True, width="stretch")  # fmt: skip

    st.subheader("Each zone: its own estimate and the pooled (shrunken) effect")
    st.altair_chart(shrinkage_chart(b, version), width="stretch")
    st.caption(
        "For each zone: open point, its own estimate with its 95% placebo interval; filled "
        "point, the pooled effect with its 95% credible interval. Colour: whether the zone "
        "charges cars."
    )

    st.subheader("The class difference under every model version")
    rows = []
    for v in versions:
        p = b.pooled(v).set_index("quantity")
        if "delta" in p.index:
            r = p.loc["delta"]
            rows.append({"version": v, "est": r["mean"], "lo": r["lower_95"],
                         "hi": r["upper_95"], "p": r["p_reduction"]})  # fmt: skip
    d = pd.DataFrame(rows)
    d = d.assign(text=[f"{with_interval(e, lo, hi)}, P(cars cut more) {p:.2f}"
                       for e, lo, hi, p in d[["est", "lo", "hi", "p"]].values])  # fmt: skip
    chart = forest(
        d.query("version != 'log'"), "version", title=f"Cars minus commercial-only ({ca.UNIT})"
    )
    st.altair_chart(chart, width="stretch")
    if "log" in set(d["version"]):
        r = d.set_index("version").loc["log"]
        st.caption(f"Log version (not on this scale): {with_interval(r.est, r.lo, r.hi, 3)}, "
                   f"P(cars cut more) {r.p:.2f}.")  # fmt: skip


def shrinkage_chart(b: ca.Bundle, version: str) -> alt.LayerChart:
    zones = b.zones().set_index("zone_id")
    own = b.headline().query("window_name == 'year1'").set_index("zone_id")
    pooled = b.pooled(version).set_index("quantity")
    rows = []
    for zone_id, z in zones.iterrows():
        cls = "Charges cars" if z["charges_cars"] else "Commercial vehicles only"
        if zone_id in own.index and version != "log":
            r = own.loc[zone_id]
            rows.append({"zone": z["city"], "kind": "own estimate", "class": cls,
                         "est": r["effect"], "lo": r["lower_95"], "hi": r["upper_95"]})  # fmt: skip
        key = f"tau[{zone_id}]"
        if key in pooled.index:
            r = pooled.loc[key]
            rows.append({"zone": z["city"], "kind": "pooled", "class": cls,
                         "est": r["mean"], "lo": r["lower_95"], "hi": r["upper_95"]})  # fmt: skip
    f = pd.DataFrame(rows)
    f = f.assign(text=[with_interval(*r) for r in f[["est", "lo", "hi"]].values])
    title = "Effect (log scale)" if version == "log" else f"Effect ({ca.UNIT})"
    return forest(f, "zone", colour="class", domain=["Commercial vehicles only",
                  "Charges cars"], palette=[BLUE, ORANGE], title=title,
                  sort=list(dict.fromkeys(f["zone"])), offset="kind",
                  hollow=("kind", "own estimate"), row=22)  # fmt: skip


def page_scenario(b: ca.Bundle) -> None:
    st.title("Scenario: should a city introduce a zone, and which class?")
    st.markdown(
        "These are predictions for a **typical new zone**, as the pooled model estimates them "
        "from the zones so far. They inherit its caveats: few zones, and in this sample "
        "charging cars goes with being in Scotland (all Scottish zones charge cars; of the "
        "English zones only one does), so the class difference may partly be a country "
        "difference."
    )
    st.subheader("Predicted year-1 change for a new zone")
    change = b.change_by_class().set_index("zone_class")
    cols = st.columns(2)
    for col, (_, r) in zip(cols, change.iterrows(), strict=True):
        col.markdown(f"**{r['name']}**")
        col.markdown(f"{with_interval(r['mean'], r['lower_95'], r['upper_95'])} {ca.UNIT}  \n"
                     f"P(any reduction) {r['p_reduction']:.2f}")  # fmt: skip
    t = st.select_slider("Chance of a cut larger than (µg/m³)", options=list(ca.THRESHOLDS),
                         value=1.0, format_func=lambda x: f"{x:.2f}")  # fmt: skip
    curve = pd.concat([pd.DataFrame(r["curve"]).assign(name=r["name"])
                       for _, r in change.iterrows()])  # fmt: skip
    at = curve[np.isclose(curve["threshold"], t)].set_index("name")["p_cut_larger"]
    cols = st.columns(2)
    for col, (_, r) in zip(cols, change.iterrows(), strict=True):
        col.metric(f"P(cut > {t:.2f}), {r['name'].split(' (')[0].lower()}", f"{at[r['name']]:.2f}")
    st.altair_chart(curve_chart(curve, list(change["name"]), t), width="stretch")

    st.subheader("What it could mean for one city")
    cities = b.cities()
    names = dict(zip(cities["city_id"], cities["city"], strict=True))
    ids = list(names)
    c1, c2, c3 = st.columns([2, 2, 3])
    city_id = c1.selectbox("City (no charging zone)", ids, format_func=names.get,
                           index=ids.index("manchester") if "manchester" in ids else 0)  # fmt: skip
    zone_class = c2.radio("Zone class", list(sc.CLASSES), format_func=sc.CLASS_NAMES.get,
                          index=1)  # fmt: skip
    target = c3.selectbox("Annual-mean target", list(sc.TARGETS),
                          format_func=lambda v: f"{v:.0f} µg/m³: {sc.TARGETS[v]}")  # fmt: skip
    out = b.city_outlook(city_id, zone_class, target)
    pc = out["percent_change"]
    st.markdown(
        f"Predicted change for a new zone of this class: "
        f"**{with_interval(pc['mean'], pc['lower_95'], pc['upper_95'], 1)} %** "
        f"(P(reduction) {pc['p_reduction']:.2f}), applied to each monitor's "
        f"{out['level_year']} annual mean."
    )
    mon = out["monitors"]
    if mon.empty:
        st.info(f"No monitor in {out['city']} has enough {out['level_year']} data for an "
                "annual mean, so there is no city outlook.")  # fmt: skip
    else:
        st.altair_chart(outlook_chart(mon, target, CLASS_COLOURS[zone_class]), width="stretch")
        st.dataframe(pd.DataFrame({
            "Monitor": mon["site_name"], "Type": mon["site_class"],
            f"{out['level_year']} mean": mon["level"].round(1),
            "Expected after [95%]": [f"{e:.1f} [{lo:.1f}, {hi:.1f}]" for e, lo, hi in
                                     mon[["expected", "lower_95", "upper_95"]].values],
            "Change [95%]": [with_interval(e, lo, hi, 1) for e, lo, hi in
                             mon[["change", "change_lower_95", "change_upper_95"]].values],
            "Above target now": mon["above_target_now"].map({True: "yes", False: "no"}),
            f"P(below {target:.0f})": mon["p_below_target"].map("{:.2f}".format),
        }), hide_index=True, width="stretch")  # fmt: skip
    st.caption(out["note"])


def curve_chart(curve: pd.DataFrame, names: list[str], t: float) -> alt.LayerChart:
    lines = alt.Chart(curve).mark_line(strokeWidth=2).encode(
        x=alt.X("threshold:Q", title=f"Cut larger than ({ca.UNIT})"),
        y=alt.Y("p_cut_larger:Q", title="Probability", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("name:N", scale=alt.Scale(domain=names, range=[BLUE, ORANGE]),
                        legend=alt.Legend(title=None, orient="top", labelLimit=400)),
    )  # fmt: skip
    points = lines.mark_point(filled=True, size=40).encode(
        tooltip=[alt.Tooltip("name:N", title=" "),
                 alt.Tooltip("threshold:Q", title="Cut larger than", format=".2f"),
                 alt.Tooltip("p_cut_larger:Q", title="Probability", format=".2f")],
    )  # fmt: skip
    rule = alt.Chart(pd.DataFrame({"x": [t]})).mark_rule(color=INK_2, strokeDash=[4, 3])
    return (lines + points + rule.encode(x="x:Q")).properties(height=260)


def outlook_chart(mon: pd.DataFrame, target: float, colour: str) -> alt.LayerChart:
    m = mon.assign(label=mon["site_name"] + " (" + mon["site_class"] + ")")
    order = list(m.sort_values("level", ascending=False)["label"])
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=320))
    tip = [alt.Tooltip("label:N", title=" "),
           alt.Tooltip("level:Q", title="Now", format=".1f"),
           alt.Tooltip("expected:Q", title="Expected after", format=".1f"),
           alt.Tooltip("lower_95:Q", title="95% from", format=".1f"),
           alt.Tooltip("upper_95:Q", title="95% to", format=".1f"),
           alt.Tooltip("p_below_target:Q", title="P(below target)", format=".2f")]  # fmt: skip
    base = alt.Chart(m).encode(y=y, tooltip=tip)
    now = base.mark_point(shape="diamond", size=80, color=GREY, filled=True).encode(
        x=alt.X("level:Q", title=f"Annual mean NO2 ({ca.UNIT})",
                scale=alt.Scale(zero=False, padding=20)))  # fmt: skip
    interval = base.mark_rule(strokeWidth=2, color=colour).encode(x="lower_95:Q", x2="upper_95:Q")
    after = base.mark_point(filled=True, size=70, color=colour, opacity=1).encode(x="expected:Q")
    rule = alt.Chart(pd.DataFrame({"x": [target]})).mark_rule(color="#c0392b", strokeDash=[5, 4])
    height = AXIS_HEIGHT + 34 * len(m)
    chart = (rule.encode(x="x:Q") + interval + now + after).properties(height=height)
    st.caption("Grey diamond: level now. Coloured point and line: expected level after the "
               "zone with its 95% interval. Red dashed line: the chosen target.")  # fmt: skip
    return chart


def page_about(b: ca.Bundle) -> None:
    st.title("About")
    zones = b.zones()
    man = b.manifest
    st.markdown(f"""
This dashboard reports estimates of the effect of England's Clean Air Zones and Scotland's
Low Emission Zones on nitrogen dioxide (NO2), and turns them into a scenario tool for a
city considering a zone. Full results, methods and checks:
[RESULTS.md]({GITHUB}/blob/main/RESULTS.md).

**How the estimates are made**
- Hourly NO2 from the national monitoring networks is weather-normalised with a random
  forest, so that changes in weather are not mistaken for effects.
- Each of the {len(zones)} zones is compared with a *synthetic control*: a weighted mix of
  monitors in cities without a charging zone, matched on the years before charging. The
  95% intervals come from placebo tests (pretending each control monitor had a zone).
- A Bayesian model pools the zones and compares zones that charge private cars with
  those that charge only commercial vehicles. A monitor-level model checks whether
  pollution moved to the edge of the zones (spillover).
- The scenario applies the pooled prediction for a new zone to a city's monitors.

**Limits.** Few zones, each with few monitors inside; national-network monitors miss
most roadside hotspots; in this sample charging cars goes with being in Scotland; the
year-1 window includes other changes such as fleet renewal, which the synthetic control
removes only if control cities share them.

**Where the numbers come from.** Every number here is read from a small results bundle
exported from the project's database, and every effect is shown with its 95% interval.
The same numbers are available from the project's API (`caz.api`).
""")
    st.caption(f"Bundle exported {man.get('created_utc', '?')} from commit "
               f"{(man.get('git_commit') or '?')[:7]}; zone run '{man.get('zone_label')}', "
               f"pooled run '{man.get('pooled_label')}'. Code: {GITHUB}")  # fmt: skip


PAGES = {
    "map": ("Map", page_map, ":material/map:"),
    "zone": ("One zone", page_zone, ":material/show_chart:"),
    "pooled": ("All zones and the class question", page_pooled, ":material/stacked_bar_chart:"),
    "scenario": ("Scenario", page_scenario, ":material/tune:"),
    "about": ("About", page_about, ":material/info:"),
}


def main(bundle_dir: str | Path | None = None) -> None:
    """Run the dashboard with navigation between the five pages."""
    st.set_page_config(page_title="Clean Air Zones: effects on NO2", layout="wide")
    b = load_bundle(str(bundle_dir) if bundle_dir else None)
    pages = [st.Page(lambda f=fn: f(b), title=title, icon=icon, default=key == "map",
                     url_path=None if key == "map" else key)  # the default page is at /
             for key, (title, fn, icon) in PAGES.items()]  # fmt: skip
    st.navigation(pages).run()


def run_page(key: str, bundle_dir: str | Path | None = None) -> None:
    """Render one page without navigation (used by the tests)."""
    PAGES[key][1](load_bundle(str(bundle_dir) if bundle_dir else None))
