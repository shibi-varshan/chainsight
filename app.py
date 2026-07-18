"""
ChainSight — AI-Driven Supply Chain Risk Prediction Platform  (PS03)
Run:  python -m streamlit run app.py
"""

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

import data_sources as ds
import risk_engine as re_

st.set_page_config(page_title="ChainSight", page_icon="🔗", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- design system
ACCENT = "#22d3ee"
LEVEL_COLOR = {"High": "#f87171", "Medium": "#fbbf24", "Low": "#34d399"}
LEVEL_RGB = {"High": [248, 113, 113], "Medium": [251, 191, 36], "Low": [52, 211, 153]}
FONT = "#e8eaf6"

st.markdown("""
<style>
/* ---- background: deep space gradient + glow orbs ---- */
.stApp {
  background:
    radial-gradient(600px 400px at 85% -10%, rgba(34,211,238,.14), transparent 60%),
    radial-gradient(700px 500px at -10% 30%, rgba(139,92,246,.16), transparent 60%),
    radial-gradient(500px 400px at 50% 110%, rgba(52,211,153,.10), transparent 60%),
    linear-gradient(160deg, #0a0e24 0%, #131238 45%, #0c1e33 100%) fixed;
}
.block-container {padding-top: 1.1rem; max-width: 1280px;}

/* ---- glass primitives ---- */
.glass, [data-testid="stMetric"],
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,0.055) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  border-radius: 16px !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.28);
}
[data-testid="stMetric"] {padding: 12px 16px;}
[data-testid="stMetricLabel"] {opacity: .75; font-size: .82rem;}

/* ---- hero ---- */
.hero {
  background: linear-gradient(110deg, rgba(34,211,238,.12), rgba(139,92,246,.12) 55%, rgba(52,211,153,.10));
  border: 1px solid rgba(255,255,255,0.14);
  border-radius: 20px; padding: 24px 32px; margin-bottom: 10px;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero h1 {margin:0; font-size:2rem; letter-spacing:-.5px;
  background: linear-gradient(90deg,#22d3ee,#a78bfa,#34d399);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {margin:6px 0 0 0; opacity:.72; font-size:.92rem;}

/* ---- tabs as glass pills ---- */
.stTabs [data-baseweb="tab-list"] {
  background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px; padding: 6px; gap: 4px;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
}
.stTabs [data-baseweb="tab"] {border-radius: 10px; padding: 8px 16px; font-size: .95rem;}
.stTabs [aria-selected="true"] {background: rgba(34,211,238,0.16) !important;}
.stTabs [data-baseweb="tab-highlight"] {display:none;}
.stTabs [data-baseweb="tab-border"] {display:none;}

/* ---- forms & buttons ---- */
[data-testid="stForm"] {
  background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
  border-radius: 16px; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 12px; border: 1px solid rgba(34,211,238,.4);
}
[data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background: linear-gradient(90deg,#0891b2,#7c3aed); border: none;
  box-shadow: 0 4px 18px rgba(34,211,238,.35);
}

/* ---- alerts / expanders ---- */
[data-testid="stAlert"] {border-radius: 14px; backdrop-filter: blur(10px);}
hr {border-color: rgba(255,255,255,0.1);}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     font=dict(color=FONT))
MAP_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json"


# ---------------------------------------------------------------- cached
@st.cache_resource(show_spinner="Training AI risk model...")
def get_model():
    return re_.train_model()


@st.cache_data(ttl=600, show_spinner="Fetching live network data (weather · seismic · news)...")
def get_snapshot():
    return ds.network_snapshot()


@st.cache_data(ttl=600, show_spinner="Analyzing route with live data...")
def assess(origin_id, dest_id, mode, value, cargo):
    return re_.assess_route(get_model()[0], origin_id, dest_id, mode, value, cargo)


model, auc = get_model()

# ---------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <h1>🔗 ChainSight</h1>
  <p>AI-driven supply chain risk prediction &nbsp;·&nbsp; live weather (Open-Meteo) · ocean waves (Marine API) ·
  earthquakes (USGS) · geopolitical news (GDELT) &nbsp;·&nbsp; Gradient Boosting, AUC {auc}</p>
</div>
""", unsafe_allow_html=True)

tab_plan, tab_monitor, tab_fleet, tab_model = st.tabs(
    ["🧭 Route Risk Planner", "🌍 Live Risk Monitor", "📦 Fleet & Alerts", "🧠 Model & Data"])


def quake_layer(quakes):
    qd = pd.DataFrame(quakes[:40])
    if qd.empty:
        return None
    qd["radius"] = (qd["mag"] - 3.5) * 60000
    return pdk.Layer("ScatterplotLayer", qd, get_position="[lon, lat]",
                     get_radius="radius", get_fill_color=[167, 139, 250, 160],
                     stroked=True, get_line_color=[167, 139, 250, 255],
                     line_width_min_pixels=1, pickable=True)


# ==================================================================
# TAB 1 — ROUTE RISK PLANNER
# ==================================================================
with tab_plan:
    st.markdown("#### Plan a shipment — predict risk before you book it")
    st.caption("Water (port → port) or air (airport → airport). ChainSight samples live conditions "
               "along the route, predicts disruption probability, breaks down every risk factor, "
               "and quantifies exactly how much each prevention step cuts the risk.")

    with st.form("planner"):
        c0, c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.6, 1.2, 1.0])
        with c0:
            mode = st.radio("Transport", ["🚢 Water", "✈️ Air"])
        mode_key = "Ocean" if "Water" in mode else "Air"
        nodes = ds.PORTS if mode_key == "Ocean" else ds.AIRPORTS
        names = [n[1] for n in nodes]
        with c1:
            o_name = st.selectbox("Origin", names, index=0)
        with c2:
            d_name = st.selectbox("Destination", names, index=min(3, len(names) - 1))
        with c3:
            cargo = st.selectbox("Cargo", ["Electronics", "Semiconductors", "Pharmaceuticals",
                                           "Auto parts", "Machinery", "Textiles", "Perishables"])
        with c4:
            value = st.number_input("Value ($M)", 0.1, 100.0, 5.0, 0.5)
        go_btn = st.form_submit_button("🔎 Analyze route risk", use_container_width=True,
                                       type="primary")

    if go_btn:
        if o_name == d_name:
            st.warning("Origin and destination must be different.")
        else:
            ids = {n[1]: n[0] for n in nodes}
            st.session_state["route"] = assess(ids[o_name], ids[d_name], mode_key, value, cargo)

    R = st.session_state.get("route")
    if R:
        cond = R["cond"]
        lc = LEVEL_COLOR[R["level"]]
        live = cond["live"]
        b = lambda ok: "🟢 live" if ok else "🟡 fallback"
        st.caption(f"{cond['origin'][1]} → {cond['dest'][1]} · {cond['distance_km']:,} km · "
                   f"Weather {b(live['weather'])} · Quakes {b(live['quakes'])} · "
                   f"News {b(live['geo'])} · fetched {cond['fetched_at']} UTC")

        g1, g2 = st.columns([1.1, 1.9])
        with g1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=R["risk"],
                number={"suffix": "%", "font": {"size": 46, "color": lc}},
                title={"text": f"Disruption probability — <b>{R['level']}</b>",
                       "font": {"size": 15, "color": FONT}},
                gauge={"axis": {"range": [0, 100], "tickcolor": FONT},
                       "bar": {"color": lc},
                       "borderwidth": 0,
                       "steps": [{"range": [0, 35], "color": "rgba(52,211,153,0.15)"},
                                 {"range": [35, 65], "color": "rgba(251,191,36,0.15)"},
                                 {"range": [65, 100], "color": "rgba(248,113,113,0.15)"}]}))
            fig.update_layout(height=250, margin=dict(l=25, r=25, t=50, b=5), **PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
            m1, m2 = st.columns(2)
            m1.metric("Est. transit", f"{R['transit_days']} days")
            m2.metric("Expected delay", f"+{R['expected_delay_days']} days")
            m3, m4 = st.columns(2)
            m3.metric("Cargo value", f"${R['value_musd']}M")
            m4.metric("Value at risk", f"${R['value_at_risk']}M")
        with g2:
            bd = R["breakdown"]
            labels = [re_.FACTOR_LABELS[f] for f in bd][::-1]
            vals = list(bd.values())[::-1]
            fig = go.Figure(go.Bar(
                x=vals, y=labels, orientation="h",
                marker=dict(color=vals,
                            colorscale=[[0, "#34d399"], [0.5, "#fbbf24"], [1, "#f87171"]],
                            cmin=0, cmax=max(vals) or 1),
                text=[f"{v}%" for v in vals], textposition="outside"))
            fig.update_layout(title="Share of risk by factor", height=330,
                              margin=dict(l=0, r=40, t=40, b=0),
                              xaxis=dict(title="% of total risk", gridcolor="rgba(255,255,255,.08)"),
                              yaxis=dict(gridcolor="rgba(0,0,0,0)"), **PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        # ---------------- 3D route map (deck.gl arc)
        o, d = cond["origin"], cond["dest"]
        arc = pd.DataFrame([{"o_lon": o[4], "o_lat": o[3], "d_lon": d[4], "d_lat": d[3],
                             "name": f"{o[1]} → {d[1]} · risk {R['risk']}%"}])
        pts = pd.DataFrame([{"lon": o[4], "lat": o[3], "name": o[1], "c": [34, 211, 238]},
                            {"lon": d[4], "lat": d[3], "name": d[1], "c": [52, 211, 153]}])
        layers = [
            pdk.Layer("ArcLayer", arc,
                      get_source_position="[o_lon, o_lat]",
                      get_target_position="[d_lon, d_lat]",
                      get_source_color=[34, 211, 238, 220],
                      get_target_color=LEVEL_RGB[R["level"]] + [220],
                      get_width=5, get_height=0.35, get_tilt=8, pickable=True),
            pdk.Layer("ScatterplotLayer", pts, get_position="[lon, lat]",
                      get_fill_color="c", get_radius=90000, radius_min_pixels=6,
                      stroked=True, get_line_color=[255, 255, 255, 180],
                      line_width_min_pixels=1.5, pickable=True),
        ]
        ql = quake_layer(cond["quakes"])
        if ql:
            layers.append(ql)
        mid_lat = (o[3] + d[3]) / 2
        mid_lon = (o[4] + d[4]) / 2 if abs(o[4] - d[4]) < 180 else ((o[4] + d[4]) / 2 + 180)
        zoom = 2.6 if cond["distance_km"] < 4000 else 1.6 if cond["distance_km"] < 9000 else 1.0
        st.pydeck_chart(pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(latitude=mid_lat, longitude=mid_lon,
                                             zoom=zoom, pitch=48, bearing=8),
            map_style=MAP_STYLE,
            tooltip={"text": "{name}"}), height=430)
        st.caption("3D route arc — cyan = origin, colored by risk at destination · "
                   "purple circles = live earthquakes M4.5+ (USGS) · drag to rotate, "
                   "scroll to zoom, Ctrl+drag to tilt")

        # ---------------- scenarios & mitigations
        s_col, m_col = st.columns(2)
        with s_col:
            st.markdown("#### ⚠️ What can go wrong on this route")
            for name, like, detail in R["scenarios"]:
                color = LEVEL_COLOR[like]
                with st.container(border=True):
                    st.markdown(f"**{name}** — likelihood "
                                f"<span style='color:{color};font-weight:700'>{like}</span><br>"
                                f"<span style='font-size:.86rem;opacity:.75'>{detail}</span>",
                                unsafe_allow_html=True)
        with m_col:
            st.markdown("#### 🛡 How to prevent it (ranked by impact)")
            if not R["mitigations"]:
                st.info("Risk is already low — standard monitoring is sufficient.")
            for m in R["mitigations"]:
                with st.container(border=True):
                    st.markdown(
                        f"**{m['factor']}**<br>{m['action']}<br>"
                        f"<span style='color:#34d399;font-weight:700'>−{m['reduction_pts']} pts "
                        f"→ {m['new_risk']}% risk</span><br>"
                        f"<span style='font-size:.85rem;opacity:.75'>Also: {m['tip']}</span>",
                        unsafe_allow_html=True)
            best = sum(m["reduction_pts"] for m in R["mitigations"][:3])
            if best > 0:
                st.success(f"Applying the top 3 actions could cut risk by up to "
                           f"~{min(best, R['risk']):.0f} percentage points and protect "
                           f"~${R['value_at_risk']}M of cargo value.")
    else:
        st.info("👆 Pick a transport mode, origin and destination, then hit **Analyze route risk**.")

# ==================================================================
# TAB 2 — LIVE RISK MONITOR (3D network view)
# ==================================================================
with tab_monitor:
    snap = get_snapshot()
    scored = re_.score_fleet(model, snap)
    lw = any(v["live"] for v in snap["weather"].values())
    lg = any(v["live"] for v in snap["geo"].values())
    b = lambda ok: "🟢 live" if ok else "🟡 fallback"
    top_r = st.columns([3, 1])
    top_r[0].caption(f"Weather {b(lw)} · Quakes {b(snap['quakes_live'])} · News {b(lg)} · "
                     f"fetched {snap['fetched_at']} UTC · auto-refresh 10 min")
    if top_r[1].button("🔄 Refresh now", use_container_width=True):
        get_snapshot.clear()
        assess.clear()
        st.rerun()

    arcs = scored.copy()
    arcs["color"] = arcs.level.map(lambda l: LEVEL_RGB[l] + [210])
    arcs["label"] = arcs.apply(
        lambda r: f"{r.shipment}: {r.origin} → {r.dest} · {r.risk_pct}%", axis=1)
    nd = pd.DataFrame(ds.ALL_NODES, columns=["id", "name", "country", "lat", "lon", "rel"])
    nd["w"] = nd.id.map(lambda i: snap["weather"][i]["severity"])
    nd["cong"] = nd.id.map(snap["congestion"])
    nd["type"] = nd.id.map(lambda i: "Port" if i.startswith("P-") else "Airport")
    nd["color"] = nd.w.map(lambda w: [int(60 + 195 * w), int(200 - 130 * w), 120, 210])
    nd["elev"] = nd.cong * 900000
    nd["label"] = nd.apply(lambda r: f"{r['name']} ({r['type']}) · weather {r.w:.2f} · "
                                     f"congestion {r.cong:.0%}", axis=1)

    layers = [
        pdk.Layer("ColumnLayer", nd, get_position="[lon, lat]", get_elevation="elev",
                  radius=70000, get_fill_color="color", pickable=True, extruded=True),
        pdk.Layer("ArcLayer", arcs,
                  get_source_position="[o_lon, o_lat]", get_target_position="[d_lon, d_lat]",
                  get_source_color="color", get_target_color="color",
                  get_width=3, get_height=0.3, pickable=True),
    ]
    ql = quake_layer(snap["quakes"])
    if ql:
        layers.append(ql)
    st.pydeck_chart(pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=25, longitude=60, zoom=1.15,
                                         pitch=42, bearing=0),
        map_style=MAP_STYLE,
        tooltip={"text": "{label}"}), height=500)
    st.caption("3D network — columns = ports/airports (height = congestion, color = live weather "
               "severity) · arcs = active fleet (color = predicted risk) · purple = earthquakes · "
               "drag to rotate, Ctrl+drag to tilt")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🌐 Geopolitical tension watchlist (GDELT, 3-day news)**")
        geo = pd.DataFrame([{"Country": k, "Tension": v["index"], "Articles": v["articles"],
                             "Source": "live" if v["live"] else "baseline"}
                            for k, v in snap["geo"].items()]).sort_values(
            "Tension", ascending=False)
        st.dataframe(geo, use_container_width=True, hide_index=True,
                     column_config={"Tension": st.column_config.ProgressColumn(
                         "Tension", min_value=0, max_value=1, format="%.2f")})
    with c2:
        st.markdown("**🚧 Most congested nodes right now**")
        cong = nd[["name", "type", "country", "cong"]].sort_values(
            "cong", ascending=False).head(8).rename(
            columns={"name": "Node", "type": "Type", "country": "Country",
                     "cong": "Congestion"})
        st.dataframe(cong, use_container_width=True, hide_index=True,
                     column_config={"Congestion": st.column_config.ProgressColumn(
                         "Congestion", min_value=0, max_value=1, format="%.2f")})

# ==================================================================
# TAB 3 — FLEET & ALERTS
# ==================================================================
with tab_fleet:
    snap = get_snapshot()
    scored = re_.score_fleet(model, snap)
    high = scored[scored.level == "High"]
    med = scored[scored.level == "Medium"]

    k = st.columns(5)
    k[0].metric("Active shipments", len(scored))
    k[1].metric("🔴 High risk", len(high))
    k[2].metric("🟠 Medium risk", len(med))
    k[3].metric("Value in transit", f"${scored.value_musd.sum():.1f}M")
    k[4].metric("Value at risk", f"${scored.value_at_risk.sum():.1f}M")

    if len(high):
        for _, r in high.iterrows():
            st.error(f"**⚠ {r.shipment}** ({r.cargo}, ${r.value_musd}M) "
                     f"{r.origin} → {r.dest} — **{r.risk_pct}%** disruption probability. "
                     f"Open the Route Risk Planner for this lane to see mitigations.")
    else:
        st.success("No high-risk shipments right now.")

    left, right = st.columns([3, 2])
    with left:
        show = scored[["shipment", "origin", "dest", "mode", "cargo",
                       "value_musd", "risk_pct", "level"]].rename(columns={
            "value_musd": "Value $M", "risk_pct": "Risk %", "level": "Level"})
        st.dataframe(show, use_container_width=True, hide_index=True, height=330,
                     column_config={"Risk %": st.column_config.ProgressColumn(
                         "Risk %", min_value=0, max_value=100, format="%.1f%%")})
    with right:
        sel = st.selectbox("Inspect shipment", scored.shipment)
        r = scored[scored.shipment == sel].iloc[0]
        feats = {f: r[f] for f in re_.FEATURES}
        bd = re_.factor_breakdown(model, feats)
        st.markdown(f"**{r.origin} → {r.dest}** · {r.mode} · {r.cargo} · ${r.value_musd}M")
        st.markdown(f"Disruption probability: "
                    f"<span style='color:{LEVEL_COLOR[r.level]};font-size:1.5rem;"
                    f"font-weight:800'>{r.risk_pct}%</span> ({r.level})",
                    unsafe_allow_html=True)
        st.markdown("**Top factors:** " + " · ".join(
            f"{re_.FACTOR_LABELS[f]} {p}%" for f, p in list(bd.items())[:3]))
        for m in re_.mitigations(model, feats, bd)[:3]:
            st.markdown(f"- **{m['factor']}:** {m['action']} "
                        f"(−{m['reduction_pts']} pts → {m['new_risk']}%)")

# ==================================================================
# TAB 4 — MODEL & DATA
# ==================================================================
with tab_model:
    a, bcol = st.columns(2)
    with a:
        imp = pd.Series(model.feature_importances_, index=re_.FEATURES).sort_values()
        imp.index = [re_.FACTOR_LABELS[i] for i in imp.index]
        fig = go.Figure(go.Bar(x=imp.values, y=list(imp.index), orientation="h",
                               marker=dict(color=imp.values, colorscale=[[0, "#22d3ee"], [1, "#a78bfa"]])))
        fig.update_layout(title="What the AI learned matters most", height=360,
                          margin=dict(l=0, r=0, t=40, b=0),
                          xaxis=dict(gridcolor="rgba(255,255,255,.08)"), **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Gradient Boosting · 6,000 historical shipments · hold-out AUC **{auc}**")
    with bcol:
        st.markdown("**Live data pipeline**")
        st.markdown("""
| Signal | Source | Refresh |
|---|---|---|
| Weather along route | Open-Meteo forecast API | 10 min |
| Ocean wave height | Open-Meteo Marine API | 10 min |
| Earthquakes M4.5+ | USGS real-time feed | 10 min |
| Geopolitical tension | GDELT 2.0 global news | 10 min |
| Congestion / delays | Modeled per node (hour-stable) | 1 h |

Every source has an automatic simulated fallback — the platform never
breaks offline. Risk = Gradient Boosting probability over 7 factors;
mitigation impact is computed by re-running the model with each factor
fixed to its mitigated value (true counterfactuals, not guesses).
""")
