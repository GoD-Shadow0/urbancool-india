"""UrbanCool India: prototype web app.  Run from the project folder:  streamlit run app/app.py

Reads the pipeline's processed files. Uses real data in data/ if present, otherwise the DEMO data in demo_data/
(set URBANCOOL_DATA to force a folder). Demo values are synthetic and are labelled as such in the app.
"""
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from urbancool import load_config, modeling, whatif  # noqa: E402
from urbancool.index import score_with_reference  # noqa: E402

st.set_page_config(page_title="UrbanCool India", page_icon="🌡️", layout="wide")

WARM, COOL, INK = "#c04b2b", "#2b6cb0", "#1f3a5f"
CITY_NAMES = {"chennai": "Chennai", "delhi": "Delhi", "bengaluru": "Bengaluru"}
LAYERS = {
    "vuln_index": ("Heat vulnerability (0-1)", "YlOrRd"),
    "E": ("Exposure: heat and built-up (0-1)", "YlOrRd"),
    "S": ("Sensitivity: people at risk (0-1)", "PuRd"),
    "A": ("Adaptive capacity: greenery and services (0-1)", "YlGn"),
    "lst_c": ("Land surface temperature (°C)", "inferno"),
}


# --------------------------------------------------------------------------- data
def find_data_dir():
    env = os.environ.get("URBANCOOL_DATA")
    if env:
        return Path(env)
    real = ROOT / "data"
    if any((real / "processed").glob("*_vulnerability.csv")) if (real / "processed").exists() else False:
        return real
    return ROOT / "demo_data" / "data"


DATA_DIR = find_data_dir()
IS_DEMO = "demo_data" in str(DATA_DIR)


@st.cache_data(show_spinner=False)
def get_config():
    cfg_path = ROOT / "demo_data" / "config_demo.yaml" if IS_DEMO else ROOT / "config.yaml"
    return load_config(cfg_path)


@st.cache_data(show_spinner="Loading city...")
def load_city(city):
    df = pd.read_csv(DATA_DIR / "processed" / f"{city}_vulnerability.csv")
    grid = gpd.read_file(DATA_DIR / "raw" / "grid" / f"{city}_grid.gpkg", layer="grid").to_crs(4326)[["cell_id", "geometry"]]
    shap_df = pd.read_csv(DATA_DIR / "models" / f"shap_{city}.csv")
    return df, grid, shap_df


@st.cache_resource(show_spinner=False)
def get_model():
    return modeling.load_model(DATA_DIR / "models")


@st.cache_resource(show_spinner=False)
def get_scenario_model():
    return modeling.load_scenario_ensemble(DATA_DIR / "models")      # list of models; their spread gives the range


@st.cache_data(show_spinner=False)
def get_metrics():
    return json.loads((DATA_DIR / "models" / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def get_analysis():
    f = DATA_DIR / "models" / "analysis.json"
    return json.loads(f.read_text()) if f.exists() else None


@st.cache_data(show_spinner="Estimating every site in the city...")
def plan_table(city_, name, strength):
    """What-if result of one intervention applied to every cell of a city (cached per city/intervention)."""
    d_, _, _ = load_city(city_)
    r_ = reference_df(city_)
    new_ = whatif.apply_scenario(d_, name, strength, whatif.fit_slopes(r_))
    res_ = whatif.run_scenario(get_scenario_model(), new_, d_, r_, get_config()["index"])
    out = d_[["cell_id", "lat", "lon", "pop", "vuln_index", "hotspot", "main_driver", "lst_c"]].copy()
    out["cooling_c"] = -res_["d_lst"].to_numpy()
    out["vuln_after"] = res_["vuln_new"].to_numpy()
    return out


@st.cache_data(show_spinner=False)
def all_cities_df():
    return pd.concat([load_city(c)[0] for c in available_cities()], ignore_index=True)


@st.cache_data(show_spinner=False)
def available_cities():
    return [c for c in CITY_NAMES if (DATA_DIR / "processed" / f"{c}_vulnerability.csv").exists()]


def reference_df(city):
    cfg = get_config()
    return all_cities_df() if cfg["index"]["scope"] == "pooled" else load_city(city)[0]


def view_state(grid):
    minx, miny, maxx, maxy = grid.total_bounds
    span = max(maxx - minx, (maxy - miny) / 0.9)
    return pdk.ViewState(latitude=(miny + maxy) / 2, longitude=(minx + maxx) / 2,
                         zoom=float(np.log2(650 * 360 / (512 * span)) - 0.2), pitch=0)


@st.cache_data(show_spinner=False)
def build_geojson(city, layer):
    df, grid, _ = load_city(city)
    g = grid.merge(df[list(dict.fromkeys(["cell_id", layer, "hotspot", "vuln_index"]))], on="cell_id")
    lo, hi = np.percentile(g[layer], [2, 98])
    rgba = matplotlib.colormaps[LAYERS[layer][1]]((g[layer].to_numpy() - lo) / (hi - lo + 1e-9))
    feats = []
    for cid, geom, v, hot, vi, c in zip(g["cell_id"], g.geometry, g[layer], g["hotspot"], g["vuln_index"], rgba):
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[round(x, 5), round(y, 5)] for x, y in geom.exterior.coords]]},
                      "properties": {"cell_id": cid, "label": f"{cid}: {LAYERS[layer][0].split(' (')[0]} {v:.2f}" + ("  [hotspot]" if hot else ""),
                                     "fill": [int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), 185],
                                     "line": [20, 20, 20, 230] if hot else [255, 255, 255, 0]}})
    return {"type": "FeatureCollection", "features": feats}, float(lo), float(hi)


def single_cell_geojson(grid, cid):
    geom = grid.loc[grid["cell_id"] == cid, "geometry"].iloc[0]
    return {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[round(x, 5), round(y, 5)] for x, y in geom.exterior.coords]]}}


# --------------------------------------------------------------------------- header + sidebar
st.title("🌡️ UrbanCool India")
st.caption("Explainable AI-based urban heat vulnerability mapping and green infrastructure recommendation (500 m grid)")

if not (DATA_DIR / "models" / "lst_model.json").exists():
    st.error("No processed data or trained model found. Run `python -m urbancool demo` (demo data) or the real pipeline "
             "(`clean`, `index`, `train`) first.")
    st.stop()

if IS_DEMO:
    st.warning("**DEMO DATA.** City outlines are rough and all values are synthetic, generated only to show how the "
               "system works. They are not real measurements of Chennai, Delhi or Bengaluru.", icon="⚠️")

cfg = get_config()
cities = available_cities()
with st.sidebar:
    st.header("Controls")
    city = st.selectbox("City", cities, format_func=lambda c: CITY_NAMES[c])
    layer = st.selectbox("Map layer", list(LAYERS), format_func=lambda k: LAYERS[k][0])
    st.caption("Black outlines = hotspots (top %d%% most vulnerable cells in the city)." % round(cfg["index"]["hotspot_top_frac"] * 100))
    st.divider()
    st.caption(f"Data folder: `{DATA_DIR.relative_to(ROOT) if DATA_DIR.is_relative_to(ROOT) else DATA_DIR}`")

try:
    df, grid, shap_df = load_city(city)
except FileNotFoundError as e:
    st.error(f"A data file for {CITY_NAMES[city]} is missing ({e.filename}). Re-run the pipeline steps for this city.")
    st.stop()
if df.empty:
    st.error(f"No cells found for {CITY_NAMES[city]}.")
    st.stop()
model = get_scenario_model()   # what-if and recommendations use the land-cover model (see modeling.py)
ref = reference_df(city)
slopes = whatif.fit_slopes(ref)
top_frac = cfg["index"]["hotspot_top_frac"]
hot_thr = float(df["vuln_index"].quantile(1 - top_frac))

# selected cell (session state survives reruns)
if "cell" not in st.session_state or st.session_state.get("cell_city") != city:
    st.session_state["cell"] = df.sort_values("vuln_index", ascending=False)["cell_id"].iloc[0]
    st.session_state["cell_city"] = city

tab_map, tab_hot, tab_plan, tab_method = st.tabs(["Map and cell explorer", "Hotspots and cities", "Budget planner", "Method and limits"])

# --------------------------------------------------------------------------- tab 1
with tab_map:
    left, right = st.columns([3, 2], gap="large")
    with left:
        gj, lo, hi = build_geojson(city, layer)
        layers = [pdk.Layer("GeoJsonLayer", gj, id="cells", pickable=True, stroked=True, filled=True, auto_highlight=True,
                            get_fill_color="properties.fill", get_line_color="properties.line", line_width_min_pixels=1),
                  pdk.Layer("GeoJsonLayer", single_cell_geojson(grid, st.session_state["cell"]), id="chosen", pickable=False,
                            filled=False, stroked=True, get_line_color=[0, 110, 255, 255], line_width_min_pixels=4)]
        deck = pdk.Deck(layers=layers, initial_view_state=view_state(grid), map_provider="carto", map_style="light",
                        tooltip={"text": "{label}"})
        ev = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key=f"map_{city}_{layer}", height=600)
        try:
            objs = ev.selection.get("objects", {}).get("cells", [])
            if objs:
                o = objs[0]
                cid = (o.get("properties") or o).get("cell_id")
                if cid and cid != st.session_state["cell"] and cid in set(df["cell_id"]):
                    st.session_state["cell"] = cid
                    st.rerun()
        except Exception:
            pass
        cmap = matplotlib.colormaps[LAYERS[layer][1]]
        grad = ", ".join(matplotlib.colors.to_hex(cmap(x)) for x in np.linspace(0, 1, 8))
        st.markdown(f"<div style='display:flex;align-items:center;gap:8px;font-size:0.85rem'><span>{lo:.2f}</span>"
                    f"<div style='flex:1;height:10px;border-radius:5px;background:linear-gradient(90deg,{grad})'></div><span>{hi:.2f}</span></div>"
                    f"<div style='font-size:0.8rem;color:gray'>{LAYERS[layer][0]}. Click a cell to inspect it.</div>", unsafe_allow_html=True)
        hot_ids = df[df["hotspot"]].sort_values("vuln_index", ascending=False)["cell_id"].tolist()
        pick = st.selectbox("...or choose one of the top hotspots", hot_ids[:50],
                            index=hot_ids[:50].index(st.session_state["cell"]) if st.session_state["cell"] in hot_ids[:50] else None,
                            placeholder="Select a hotspot cell")
        if pick and pick != st.session_state["cell"]:
            st.session_state["cell"] = pick
            st.rerun()

    cid = st.session_state["cell"]
    if cid not in set(df["cell_id"]):
        cid = st.session_state["cell"] = df.sort_values("vuln_index", ascending=False)["cell_id"].iloc[0]
    row = df[df["cell_id"] == cid].iloc[0]
    row_df = df[df["cell_id"] == cid].copy()
    with right:
        st.subheader(f"Cell {cid}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Vulnerability", f"{row['vuln_index']:.2f}", row["vuln_class"], delta_color="off")
        m2.metric("Surface temp.", f"{row['lst_c']:.1f} °C", f"{row['lst_anom']:+.1f} °C vs city", delta_color="inverse")
        m3.metric("People", f"{row['pop']:,.0f}")
        st.caption(f"{row['vulnerable_share'] * 100:.0f}% of residents are children under 5 or adults over 65 (modelled population).")
        st.markdown(f"**Main reason it is vulnerable:** {row['main_driver']}" + ("  ·  **hotspot**" if row["hotspot"] else ""))
        comp = go.Figure(go.Bar(x=[row["E"], row["S"], 1 - row["A"]], y=["Exposure", "Sensitivity", "Low adaptive capacity"], orientation="h",
                                marker_color=[WARM, "#8e44ad", "#2f855a"], text=[f"{v:.2f}" for v in (row["E"], row["S"], 1 - row["A"])], textposition="outside"))
        comp.update_traces(cliponaxis=False)
        comp.update_layout(height=170, margin=dict(l=0, r=30, t=10, b=0), xaxis=dict(range=[0, 1.1], title=None), yaxis=dict(autorange="reversed"), showlegend=False)
        st.plotly_chart(comp)

        sv = shap_df[shap_df["cell_id"] == cid].iloc[0]
        contrib = pd.Series({f: sv["shap_" + f] for f in modeling.FEATURES}).sort_values(key=np.abs, ascending=False).head(6).iloc[::-1]
        fig = go.Figure(go.Bar(x=contrib.values, y=[modeling.NICE[f] for f in contrib.index], orientation="h",
                               marker_color=[WARM if v > 0 else COOL for v in contrib.values],
                               text=[f"{v:+.2f}" for v in contrib.values], textposition="outside"))
        m = float(np.abs(contrib.values).max()) * 1.4 + 0.05
        fig.update_traces(cliponaxis=False)
        fig.update_xaxes(range=[-m, m], zeroline=True)
        fig.update_layout(height=280, margin=dict(l=0, r=10, t=34, b=0), showlegend=False,
                          title=dict(text="Why is this cell hotter (red) or cooler (blue) than its city? (SHAP, °C)", font=dict(size=13)))
        st.plotly_chart(fig)

    st.divider()
    st.subheader("Recommended green infrastructure for this cell")
    recs_all = whatif.rank_interventions(model, row_df, ref, cfg["index"], slopes)
    recs = recs_all[recs_all["d_lst_c"] < -0.05].reset_index(drop=True)      # only options with a real modelled effect
    best = recs.iloc[0] if len(recs) else recs_all.iloc[0]
    rc1, rc2 = st.columns([2, 3], gap="large")
    with rc1:
        if len(recs):
            top_drivers = [modeling.NICE[f] for f, v in contrib.iloc[::-1].items() if v > 0.1][:2]
            st.success(f"**{best['intervention']}**: predicted cooling of about **{abs(best['d_lst_c']):.1f} °C** "
                       f"(likely range {abs(best['d_range_less']):.1f} to {abs(best['d_range_more']):.1f} °C), "
                       f"vulnerability {best['vuln_before']:.2f} → {best['vuln_after']:.2f}.")
            if top_drivers:
                st.write("Main heat drivers here: " + ", ".join(top_drivers) + ".")
        else:
            st.info("No intervention has a meaningful modelled cooling effect in this cell.")
        st.caption("Constraints: " + whatif.feasibility_note(row))
    with rc2:
        recs["range"] = recs.apply(lambda r: f"{r['d_range_more']:+.1f} to {r['d_range_less']:+.1f}", axis=1)
        t = recs[["intervention", "d_lst_c", "range", "vuln_after"]].rename(columns={"intervention": "Intervention", "d_lst_c": "Change in surface temp. (°C)", "range": "Likely range (°C)", "vuln_after": "Vulnerability after"})
        if len(recs):
            st.dataframe(t.style.format({"Change in surface temp. (°C)": "{:+.2f}", "Vulnerability after": "{:.2f}"}), hide_index=True)
        else:
            st.caption("None of the four standard interventions changes this cell's modelled temperature by more than 0.05 °C.")
    st.caption("Standard doses: roadside trees = canopy on up to half of the road area (max +10% green cover); park = up to +20% cover on free space; "
               "green roofs = 20% of roof area; cool roofs = +0.25 roof reflectance. Model-based estimates, not guarantees.")

    st.divider()
    st.subheader("What-if: add vegetation")
    w1, w2 = st.columns([1, 2], gap="large")
    with w1:
        add_pp = st.slider("Extra vegetation cover (percentage points)", 0, 40, 10, 1)
        scope = st.radio("Apply to", ["This cell", f"All hotspots in {CITY_NAMES[city]}", f"Whole {CITY_NAMES[city]}"])
        _rc = (get_metrics() or {}).get("regression_check", {}).get(city)
        if _rc:
            st.caption(f"Cross-check: a simple regression for {CITY_NAMES[city]} gives {_rc['per_10pp_c']:+.2f} °C per +10 points of vegetation, "
                       f"city average (95% range {_rc['ci95_low']:+.2f} to {_rc['ci95_high']:+.2f}). Dense hotspot cells can cool more than the average.")
    with w2:
        sub = row_df if scope == "This cell" else (df[df["hotspot"]] if scope.startswith("All") else df)
        if sub.empty:
            st.info("No cells match this selection, showing the chosen cell instead.")
            sub = row_df
        new = whatif.custom_vegetation(sub, add_pp, slopes)
        res = whatif.run_scenario(model, new, sub, ref, cfg["index"])
        old_v = score_with_reference(sub, ref, cfg["index"])["vuln_index"]
        if scope == "This cell":
            a, b, c = st.columns(3)
            a.metric("Surface temperature", f"{res['lst_new'].iloc[0]:.1f} °C", f"{res['d_lst'].iloc[0]:+.2f} °C", delta_color="inverse")
            a.caption(f"Likely change {res['d_lo'].iloc[0]:+.1f} to {res['d_hi'].iloc[0]:+.1f} °C")
            b.metric("Vulnerability", f"{res['vuln_new'].iloc[0]:.2f}", f"{res['vuln_new'].iloc[0] - old_v.iloc[0]:+.3f}", delta_color="inverse")
            c.metric("Still a hotspot?", "Yes" if res["vuln_new"].iloc[0] >= hot_thr else "No", help="Hotspot = top 10% most vulnerable cells in the city. It was " + ("a hotspot" if row["hotspot"] else "not a hotspot") + " before.")
        else:
            a, b, c = st.columns(3)
            a.metric("Cells changed", f"{len(sub):,}")
            member_means = res.attrs["members"].mean(axis=1)
            b.metric("Average cooling", f"{res['d_lst'].mean():+.2f} °C", delta_color="off")
            b.caption(f"Likely {np.percentile(member_means, 10):+.1f} to {np.percentile(member_means, 90):+.1f} °C")
            left_hot = int(((old_v >= hot_thr) & (res["vuln_new"] < hot_thr)).sum())
            c.metric("Cells leaving hotspot list", f"{left_hot:,}", f"of {int((old_v >= hot_thr).sum()):,}", delta_color="off")
            hist = go.Figure()
            hist.add_histogram(x=sub["lst_c"], name="Now", opacity=0.6, marker_color=WARM, nbinsx=30)
            hist.add_histogram(x=res["lst_new"], name="After", opacity=0.6, marker_color=COOL, nbinsx=30)
            hist.update_layout(barmode="overlay", height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Surface temperature (°C)", yaxis_title="Cells",
                               legend=dict(orientation="h", y=1.15))
            st.plotly_chart(hist)
        st.caption("Assumes about half of the added vegetation replaces built surface. Estimated by the heat model from patterns in the data; "
                   "it is a scenario estimate, not proof of cause and effect.")

    st.divider()
    with st.expander("Compare this cell with another cell"):
        other = st.selectbox("Other cell", [c for c in hot_ids[:100] if c != cid] or [cid], key="compare_cell")
        o = df[df["cell_id"] == other].iloc[0]
        fields = [("Vulnerability (0-1)", "vuln_index", "{:.2f}"), ("Exposure", "E", "{:.2f}"), ("Sensitivity", "S", "{:.2f}"),
                  ("Low adaptive capacity (1 - A)", None, "{:.2f}"), ("Surface temperature (°C)", "lst_c", "{:.1f}"),
                  ("People", "pop", "{:,.0f}"), ("Children/elderly share", "vulnerable_share", "{:.0%}"),
                  ("Vegetation (NDVI)", "ndvi", "{:.2f}"), ("Green cover share", "green_frac", "{:.0%}"),
                  ("Built-up land share", "built_frac", "{:.0%}"), ("Main driver", "main_driver", "{}")]
        def _val(r, key, fmt, name):
            v = (1 - r["A"]) if key is None else r[key]
            return fmt.format(v)
        st.dataframe(pd.DataFrame({"": [f[0] for f in fields], cid: [_val(row, k, f, n) for n, k, f in fields],
                                   other: [_val(o, k, f, n) for n, k, f in fields]}), hide_index=True)

# --------------------------------------------------------------------------- tab 2
with tab_hot:
    st.subheader(f"Top hotspots in {CITY_NAMES[city]}")
    n = st.slider("How many cells", 10, 100, 25, 5)
    top = df.sort_values("vuln_index", ascending=False).head(n).copy()
    top["vulnerable_share"] = top["vulnerable_share"] * 100
    top["map"] = "https://www.google.com/maps?q=" + top["lat"].astype(str) + "," + top["lon"].astype(str)
    show = top[["cell_id", "vuln_index", "vuln_class", "main_driver", "lst_c", "pop", "vulnerable_share", "E", "S", "A", "map"]].rename(columns={
        "vuln_index": "Vulnerability", "vuln_class": "Class", "main_driver": "Main driver", "lst_c": "Surface temp (°C)", "pop": "People",
        "vulnerable_share": "Children/elderly share", "map": "Open map"})
    st.dataframe(show, hide_index=True, height=min(38 * (n + 1), 460), column_config={
        "Vulnerability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        "Surface temp (°C)": st.column_config.NumberColumn(format="%.1f"), "People": st.column_config.NumberColumn(format="%d"),
        "Children/elderly share": st.column_config.NumberColumn(format="%.0f%%"),
        "E": st.column_config.NumberColumn(format="%.2f"), "S": st.column_config.NumberColumn(format="%.2f"), "A": st.column_config.NumberColumn(format="%.2f"),
        "Open map": st.column_config.LinkColumn(display_text="open")})
    st.download_button("Download all hotspots (CSV)", df[df["hotspot"]].sort_values("vuln_index", ascending=False).to_csv(index=False).encode(),
                       file_name=f"{city}_hotspots.csv", mime="text/csv")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**What drives vulnerability in the hotspots**")
        counts = df[df["hotspot"]]["main_driver"].value_counts().iloc[::-1]
        dfig = go.Figure(go.Bar(x=counts.values, y=[k.capitalize() for k in counts.index], orientation="h", marker_color=WARM,
                                text=counts.values, textposition="outside"))
        dfig.update_traces(cliponaxis=False)
        dfig.update_layout(height=230, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Hotspot cells")
        st.plotly_chart(dfig)
    with c2:
        st.markdown("**Cities at a glance**")
        rows = []
        for c in cities:
            d = load_city(c)[0]
            rows.append({"City": CITY_NAMES[c], "Cells": len(d), "Median surface temp (°C)": d["lst_c"].median(),
                         "Hotspot cells": int(d["hotspot"].sum()), "People in hotspots": int(d.loc[d["hotspot"], "pop"].sum())})
        st.dataframe(pd.DataFrame(rows).style.format({"Median surface temp (°C)": "{:.1f}", "People in hotspots": "{:,}", "Cells": "{:,}", "Hotspot cells": "{:,}"}),
                     hide_index=True)
        summary = pd.DataFrame(rows)
        st.download_button("Download city summary (CSV)", summary.to_csv(index=False).encode(), file_name="city_summary.csv", mime="text/csv")
        st.caption("Scores are scaled within each city, so hotspots show where a city is worst relative to itself, not which city is worse.")

# --------------------------------------------------------------------------- budget planner
with tab_plan:
    st.subheader(f"Budget planner: where should the first sites go in {CITY_NAMES[city]}?")
    st.write("Pick an intervention and how many sites you can afford. The planner tries it in every cell and picks the cells "
             "where it helps the most people.")
    p1, p2, p3 = st.columns(3)
    iv = p1.selectbox("Intervention", list(whatif.INTERVENTIONS), format_func=lambda k: whatif.INTERVENTIONS[k], key="plan_iv")
    n_sites = p2.slider("Number of sites (500 m cells)", 1, 200, 20, 1, key="plan_n")
    goal = p3.radio("Goal", ["Most people cooled (people x cooling)", "Most cooling per site", "Hotspot cells only, most people cooled"], key="plan_goal")
    pt = plan_table(city, iv, 1.0)
    pt = pt[pt["cooling_c"] > 0.05].copy()
    pt["people_degrees"] = pt["pop"] * pt["cooling_c"]
    if goal.startswith("Hotspot"):
        pt = pt[pt["hotspot"]]
    pick = pt.sort_values("cooling_c" if goal.startswith("Most cooling") else "people_degrees", ascending=False).head(n_sites).reset_index(drop=True)
    if pick.empty:
        st.info("No cell has a meaningful modelled effect for this intervention.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sites chosen", f"{len(pick):,}")
        m2.metric("People living in these cells", f"{int(pick['pop'].sum()):,}")
        m3.metric("Average cooling per site", f"{pick['cooling_c'].mean():.1f} °C")
        m4.metric("Hotspot cells among them", f"{int(pick['hotspot'].sum()):,}")
        mp1, mp2 = st.columns([3, 2], gap="large")
        with mp1:
            pts = pick.assign(label=pick["cell_id"] + ": " + pick["cooling_c"].round(1).astype(str) + " °C, " + pick["pop"].astype(int).astype(str) + " people")
            deck = pdk.Deck(layers=[pdk.Layer("ScatterplotLayer", pts, get_position="[lon, lat]", get_radius=260, get_fill_color=[192, 75, 43, 200],
                                              pickable=True, stroked=True, get_line_color=[255, 255, 255, 255], line_width_min_pixels=1)],
                            initial_view_state=view_state(grid), map_provider="carto", map_style="light", tooltip={"text": "{label}"})
            st.pydeck_chart(deck, height=480, key=f"plan_map_{city}_{iv}")
        with mp2:
            tbl = pick.assign(rank=pick.index + 1, map="https://www.google.com/maps?q=" + pick["lat"].astype(str) + "," + pick["lon"].astype(str))
            tbl = tbl[["rank", "cell_id", "pop", "cooling_c", "vuln_index", "vuln_after", "main_driver", "map"]].rename(columns={
                "pop": "People", "cooling_c": "Cooling (°C)", "vuln_index": "Vulnerability now", "vuln_after": "After", "main_driver": "Main driver", "map": "Open map"})
            st.dataframe(tbl, hide_index=True, height=480, column_config={
                "People": st.column_config.NumberColumn(format="%d"), "Cooling (°C)": st.column_config.NumberColumn(format="%.2f"),
                "Vulnerability now": st.column_config.NumberColumn(format="%.2f"), "After": st.column_config.NumberColumn(format="%.2f"),
                "Open map": st.column_config.LinkColumn(display_text="open")})
        st.download_button("Download this plan (CSV)", pick.to_csv(index=False).encode(), file_name=f"{city}_{iv}_plan.csv", mime="text/csv")
        st.caption("Standard intervention doses are used (see the cell explorer). The ranking of sites is more reliable than the absolute cooling numbers, "
                   "which come from the what-if model and are indicative. Check space, ownership and cost on the ground before building.")

# --------------------------------------------------------------------------- tab 3
with tab_method:
    mt = get_metrics()
    st.subheader("How it works")
    st.markdown(f"""
1. **Grid.** Each city is split into 500 m squares.
2. **Data per square.** Satellite land surface temperature, vegetation and built-up indices, land cover, night lights, population (including children and elderly) and OpenStreetMap buildings, roads, parks, water and hospitals.
3. **Vulnerability score (0-1)** = Exposure + Sensitivity + (1 − Adaptive capacity), equal weights, each part scaled within its city.
   Exposure = heat and built-up. Sensitivity = population density and children/elderly share. Adaptive capacity = greenery, park and hospital access, night-light infrastructure proxy.
4. **Heat model (XGBoost + SHAP).** Predicts how much hotter a square is than its city's median from land-cover and urban-form features, then SHAP shows which features push it hotter or cooler.
   Monotonic constraints keep known directions (more vegetation never means hotter).
5. **Recommendations and what-if.** Each intervention is tried on the square, the model estimates the temperature change, and the score is recomputed.
""")
    st.subheader("Model checks" + (" (on demo data, not real results)" if IS_DEMO else ""))
    cv = mt["spatial_block_cv"]
    k1, k2 = st.columns(2)
    k1.metric("Spatial-block cross-validation R²", f"{cv['r2']:.2f}")
    k1.caption(f"Typical error (RMSE): {cv['rmse_c']:.2f} °C")
    if mt.get("leave_one_city_out"):
        k2.dataframe(pd.DataFrame(mt["leave_one_city_out"]).T.rename(index=CITY_NAMES, columns={"r2": "R²", "rmse_c": "RMSE (°C)"}).rename_axis("Held-out city").style.format("{:.2f}"))
    st.caption("Whole 5 km blocks (and whole cities) are held out, because random splits make map models look better than they are.")
    if mt.get("scenario_model"):
        sc = mt["scenario_model"]
        st.markdown("**What-if model** (used for recommendations; a simpler model that uses only land-cover and urban-form inputs)")
        s1, s2 = st.columns(2)
        s1.metric("Spatial-block cross-validation R²", f"{sc['spatial_block_cv']['r2']:.2f}")
        s1.caption(f"Typical error (RMSE): {sc['spatial_block_cv']['rmse_c']:.2f} °C. It is less accurate than the main model, so cooling "
                   f"estimates are shown as ranges (spread of {mt.get('scenario_ensemble_size', 1)} models trained on resampled data).")
        if sc.get("leave_one_city_out"):
            s2.dataframe(pd.DataFrame(sc["leave_one_city_out"]).T.rename(index=CITY_NAMES, columns={"r2": "R²", "rmse_c": "RMSE (°C)"}).rename_axis("Held-out city").style.format("{:.2f}"))
    if mt.get("regression_check"):
        st.markdown("**Simple cross-check (plain regression, no machine learning)**")
        rc = pd.DataFrame(mt["regression_check"]).T
        rc["Estimate"] = rc.apply(lambda r: f"{r['per_10pp_c']:+.2f} °C  (95% range {r['ci95_low']:+.2f} to {r['ci95_high']:+.2f})", axis=1)
        st.dataframe(rc[["Estimate", "n_cells"]].rename(index=CITY_NAMES, columns={"n_cells": "Cells"}).rename_axis("City"))
        st.caption("Within each city: change in surface temperature associated with +10 percentage points of vegetation "
                   "(half replacing built surface, half replacing bare or farm land), controlling for buildings, roads, distance to parks and water, and height. "
                   "An association in the data, not proof of cause and effect.")
    an = get_analysis()
    if an:
        st.subheader("Why this model? Baselines, ablation and weights")
        def _tab(block):
            rows = []
            for name, m in block.items():
                r = {"Model": name, "CV R²": m["spatial_block_cv"]["r2"], "CV RMSE (°C)": m["spatial_block_cv"]["rmse_c"]}
                for c_, v_ in m["leave_one_city_out"].items():
                    r[f"Unseen {CITY_NAMES.get(c_, c_)} R²"] = v_["r2"]
                rows.append(r)
            return pd.DataFrame(rows).set_index("Model").style.format("{:.2f}")
        st.markdown("**Baselines** (same spatial-block validation)")
        st.dataframe(_tab(an["baselines"]))
        st.markdown("**Ablation** (accuracy when one group of inputs is removed)")
        st.dataframe(_tab(an["ablation"]))
        if an.get("constraints"):
            st.markdown("**Physical constraints** (accuracy when each 'more of this means hotter/cooler' rule is relaxed)")
            st.dataframe(_tab(an["constraints"]))
        st.markdown("**Other index weightings** (agreement with the equal-weight ranking; hotspot overlap = share of the top 10% in common)")
        wrows = []
        for name, v in an["weight_schemes"].items():
            r = {"Scheme": name, "Weights E / S / low A": " / ".join(f"{w:.2f}" for w in v["weights"])}
            for c_, x in v["per_city"].items():
                r[f"{CITY_NAMES.get(c_, c_)} rank agreement"] = x["spearman"]
                r[f"{CITY_NAMES.get(c_, c_)} hotspot overlap"] = x["hotspot_overlap"]
            wrows.append(r)
        st.dataframe(pd.DataFrame(wrows).set_index("Scheme").style.format({k: "{:.2f}" for k in wrows[0] if k not in ("Scheme", "Weights E / S / low A")}))
    st.subheader("Limits")
    st.markdown("""
- Land surface temperature is the ground's skin temperature, not air temperature or how hot people feel.
- Population comes from a modelled grid, not a census; there is no ward-level income or health data, so sensitivity uses proxies.
- Recommendations and what-if results are model estimates from correlations, not proof of cause and effect.
- Scores are relative within each city.
""")
    st.caption("Data status: " + ("DEMO (synthetic). Real data collection is the next phase." if IS_DEMO else "real processed data."))
