# services/frontend/app.py
"""
FloatChat Streamlit frontend — RAG-driven (no hardcoded SQL).
This frontend sends natural language prompts to the backend (/query and /query/dry) and
relies on the backend (RAG + Chroma + schema introspection) to generate safe SQL and
return results.

This version automatically renders plot specifications returned by the backend.
"""
import os
import json
import datetime
from typing import Any, Dict, List, Optional

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ------------------------------
# Configuration
# ------------------------------
st.set_page_config(page_title="FloatChat — ARGO Explorer", page_icon="🌊", layout="wide")

#API_URL = os.environ.get("API_URL", "http://localhost:8001")
#API_URL = os.getenv("API_URL", "http://floatchat_api:8000/query")
#API_URL = "http://localhost:8001"
API_URL = "http://api:8000"

QUERY_ENDPOINT = f"{API_URL}/query"
DRY_RUN_ENDPOINT = f"{API_URL}/query/dry"
HEALTH_ENDPOINT = f"{API_URL}/health"

MAX_DISPLAY_ROWS = int(os.environ.get("MAX_DISPLAY_ROWS", 5000))
SHORT_NAMES = {"temp_degc": "temp", "psal_psu": "psal", "pres_dbar": "pres"}
REVERSE_SHORT = {v: k for k, v in SHORT_NAMES.items()}

PRIMARY_COLOR = "#0b63d1"
BG_COLOR = "#071428"
TEXT_COLOR = "#e6eef8"

st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {BG_COLOR}; color: {TEXT_COLOR}; }}
      .block-container {{ padding-top: 1rem; }}
      .stButton>button {{ background-color: {PRIMARY_COLOR}; color: white; border-radius: 8px; }}
      .stDownloadButton>button {{ background-color: {PRIMARY_COLOR}; color: white; border-radius: 8px; }}
      .streamlit-expanderHeader {{ color: {TEXT_COLOR}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------
# Helper utilities
# ------------------------------
def call_backend_nl(question: str, dry_run: bool = False, timeout: int = 60) -> dict:
    endpoint = DRY_RUN_ENDPOINT if dry_run else QUERY_ENDPOINT
    payload = {"question": question}
    try:
        r = requests.post(endpoint, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Network error: {e}"}
    except ValueError:
        return {"error": "Invalid JSON response from backend."}


def try_cast_number(s: Any):
    if isinstance(s, (int, float)):
        return s
    try:
        if "." in str(s):
            return float(s)
        return int(s)
    except Exception:
        return s


def parse_possible_array_cell(val: Any) -> List:
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
        return list(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                return json.loads(s)
            except Exception:
                try:
                    return json.loads(s.replace("'", '"'))
                except Exception:
                    items = [x.strip().strip("'\"") for x in s[1:-1].split(",")]
                    return [try_cast_number(x) for x in items if x != ""]
    return [val]


def df_from_api_data(data: List[dict]) -> pd.DataFrame:
    if not data:
        return pd.DataFrame()
    try:
        return pd.DataFrame(data)
    except Exception:
        records = []
        all_keys = set()
        for row in data:
            if isinstance(row, dict):
                all_keys.update(row.keys())
        for row in data:
            rec = {k: row.get(k) if isinstance(row, dict) else None for k in all_keys}
            records.append(rec)
        return pd.DataFrame(records)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map = {c: SHORT_NAMES[c] for c in df.columns if c in SHORT_NAMES}
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def show_download_csv(df: pd.DataFrame, filename: str = "floatchat_results.csv"):
    csv = df.to_csv(index=False)
    st.download_button("Download results as CSV", csv, file_name=filename, mime="text/csv")


# ------------------------------
# Plot rendering helpers
# ------------------------------
def _maybe_fig_from_plot_spec(plot: dict) -> Optional[go.Figure]:
    """Convert a backend 'plot' spec into a Plotly figure (go.Figure).
    Supports: timeseries, scattergeo, histogram, boxplot, scatter_matrix, scatter (generic).
    If the plot is already a Plotly figure dict, we convert to go.Figure.
    """
    if not isinstance(plot, dict):
        return None

    # If the backend returned a serialized plotly figure
    if 'data' in plot and 'layout' in plot and isinstance(plot['data'], list):
        try:
            return go.Figure(plot)
        except Exception:
            pass

    ptype = plot.get("type", "").lower()
    title = plot.get("title") or ""

    try:
        if ptype == "timeseries":
            x = plot.get("x", [])
            y = plot.get("y", [])
            name = plot.get("y_label") or plot.get("column") or "value"
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name))
            fig.update_layout(title=title or f"{name} over time", xaxis_title="time", yaxis_title=name, height=400)
            return fig

        if ptype == "scattergeo":
            lat = plot.get("lat", [])
            lon = plot.get("lon", [])
            labels = plot.get("label")
            color = plot.get("color")
            hover = []
            if labels:
                hover = labels
            # Use Scattermapbox if many points, otherwise Scattergeo
            # Try Scattermapbox for nicer tiles; fallback to Scattergeo
            try:
                df = pd.DataFrame({"lat": lat, "lon": lon})
                if color:
                    df["color"] = color
                    fig = px.scatter_mapbox(df, lat="lat", lon="lon", color="color", hover_name=labels, zoom=1, height=500)
                else:
                    fig = px.scatter_mapbox(df, lat="lat", lon="lon", hover_name=labels, zoom=1, height=500)
                fig.update_layout(mapbox_style="open-street-map", title=title or "Map of points", margin={"r":0,"t":30,"l":0,"b":0})
                return fig
            except Exception:
                fig = go.Figure()
                fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="markers", text=labels))
                fig.update_layout(title=title or "Map of points", height=500)
                return fig

        if ptype == "histogram":
            values = plot.get("values", [])
            bins = plot.get("bins", None)
            if not values:
                return None
            fig = px.histogram(pd.DataFrame({"value": values}), x="value", nbins=bins)
            fig.update_layout(title=title or f"Histogram ({plot.get('column','value')})", height=400)
            return fig

        if ptype == "boxplot":
            values = plot.get("values", [])
            if not values:
                return None
            fig = px.box(pd.DataFrame({"value": values}), y="value", points="outliers")
            fig.update_layout(title=title or f"Boxplot ({plot.get('column','value')})", height=350)
            return fig

        if ptype == "scatter_matrix" or ptype == "pairplot":
            data = plot.get("data", {})
            cols = plot.get("columns", list(data.keys()))
            if not data:
                return None
            df = pd.DataFrame(data)
            # fallback if columns don't exist in data
            df = df[[c for c in cols if c in df.columns]]
            if df.empty:
                return None
            fig = px.scatter_matrix(df, dimensions=df.columns.tolist())
            fig.update_layout(title=title or "Scatter matrix", height=700)
            return fig

        if ptype == "scatter" or ("x" in plot and "y" in plot):
            x = plot.get("x", [])
            y = plot.get("y", [])
            name = plot.get("name") or plot.get("column") or ""
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers+lines", name=name))
            fig.update_layout(title=title or name, height=400)
            return fig

        # Unknown spec: try to build a very simple table or return None
    except Exception:
        return None

    return None


def render_plots_list(plots: List[dict], key_prefix: str = ""):
    if not plots:
        return
    for i, p in enumerate(plots):
        title = p.get("title", f"Plot {i+1}")
        with st.expander(title, expanded=(i == 0)):
            fig = None
            # Accept either plot-spec dict or already serialized plotly figure
            if isinstance(p, dict):
                fig = _maybe_fig_from_plot_spec(p)
                # if the backend returned a direct plotly figure as dict: convert
                if fig is None and ("figure" in p and isinstance(p["figure"], dict)):
                    try:
                        fig = go.Figure(p["figure"])
                    except Exception:
                        fig = None
            # If fig is ready show it, otherwise display raw spec
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.write("Plot spec (unrenderable) — show raw:")
                st.json(p)


# ------------------------------
# Sidebar
# ------------------------------
with st.sidebar:
    st.image("https://raw.githubusercontent.com/ombho/floatchat-assets/main/logo.png", width=120)
    st.title("FloatChat")
    st.markdown("AI-driven ARGO explorer — query, visualize, and export ocean float data.")
    st.markdown("---")
    st.markdown("### Quick examples (send to backend as NL)")
    example_qs = [
        "Show the 5 most recent ARGO profiles.",
        "List floats near 10N,70E in March 2022.",
        "Compare salinity profiles for profile_id 15 and 23.",
        "Show temperature heatmap for 2022-01-15.",
    ]
    for q in example_qs:
        if st.button(q, key=f"ex_{q}"):
            st.session_state.setdefault("example_query", q)
    st.markdown("---")
    st.markdown("### Settings")
    st.number_input("Max rows to display (frontend)", min_value=100, max_value=20000, value=MAX_DISPLAY_ROWS, key="ui_max_rows")
    st.checkbox("Show generated SQL by default", key="show_sql_default", value=False)
    st.markdown("---")
    st.markdown("Backend URL:")
    st.code(API_URL)
    st.markdown("---")


# ------------------------------
# Tabs & UI
# ------------------------------
tabs = st.tabs(["Chat", "Explore", "Profiles", "Trajectories", "Heatmap", "Provenance", "Admin"])
chat_tab, explore_tab, profiles_tab, traj_tab, heatmap_tab, prov_tab, admin_tab = tabs

# Chat tab
with chat_tab:
    st.header("Chat — ask anything about ARGO floats V2")
    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant", "content": "Hello! Ask about ARGO float data."}]

    # show conversation messages
    for idx, msg in enumerate(st.session_state["messages"]):
        role = msg.get("role", "assistant").title()
        st.markdown(f"**{role}:** {msg.get('content','')}")
        if msg.get("sql") and st.checkbox("Show SQL", key=f"sql_sh_{idx}", value=st.session_state.get("show_sql_default")):
            with st.expander("Generated SQL", expanded=False):
                st.code(msg.get("sql"), language="sql")

        if msg.get("provenance"):
            with st.expander("Provenance (retrieved docs)", expanded=False):
                for p in msg["provenance"]:
                    st.markdown(f"**Source:** {p.get('source') or p.get('id')}, Score: {p.get('score')}")

        # render any plots present in the message
        plots = msg.get("plots") or []
        if plots:
            render_plots_list(plots, key_prefix=f"chat_msg_{idx}")

    default_prompt = st.session_state.pop("example_query", "")
    user_input = st.text_input("Ask about ARGO floats...", value=default_prompt)

    if st.button("Send") and user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        placeholder = st.empty()
        placeholder.info("Thinking...")
        resp = call_backend_nl(user_input, dry_run=False)
        if resp.get("error"):
            placeholder.error(resp["error"])
            st.session_state["messages"].append({"role": "assistant", "content": f"Error: {resp['error']}"})
        else:
            nl = resp.get("natural_language_response", "No summary provided.")
            sql = resp.get("sql_query")
            data = resp.get("data")
            prov = resp.get("provenance") or resp.get("retrieved_docs")
            plots = resp.get("plots", [])
            message = {"role": "assistant", "content": nl}
            if sql:
                message["sql"] = sql
            if data:
                message["data"] = data
            if prov:
                message["provenance"] = prov
            if plots:
                message["plots"] = plots
            st.session_state["messages"].append(message)
            placeholder.success("Done")
            st.rerun()

# Explore tab
with explore_tab:
    st.header("Explore — Map & filters")
    col_map, col_filters = st.columns([3, 1])
    with col_filters:
        st.markdown("### Spatial & temporal filters")
        lat_center = st.number_input("Latitude center", value=10.0)
        lon_center = st.number_input("Longitude center", value=70.0)
        lat_window = st.number_input("Latitude window (± degrees)", value=1.0, step=0.1)
        lon_window = st.number_input("Longitude window (± degrees)", value=1.0, step=0.1)
        start_date = st.date_input("Start date", value=datetime.date(2022, 3, 1))
        end_date = st.date_input("End date", value=datetime.date(2022, 3, 31))
        btn_run = st.button("Run spatial query")

    with col_map:
        if btn_run:
            lat_min = lat_center - lat_window
            lat_max = lat_center + lat_window
            lon_min = lon_center - lon_window
            lon_max = lon_center + lon_window

            nl_prompt = (
                f"List profiles (and float identifiers if available) between lat {lat_min} and {lat_max} and lon {lon_min} and {lon_max}, "
                f"from {start_date.isoformat()} inclusive to {end_date.isoformat()} inclusive. "
                f"Return columns profile_id, juld, latitude, longitude and any float identifier column. Limit to {st.session_state.ui_max_rows} rows."
            )
            with st.spinner("Contacting backend (RAG -> SQL)..."):
                resp = call_backend_nl(nl_prompt, dry_run=False)

            if resp.get("error"):
                st.error(resp["error"])
            else:
                data = resp.get("data", [])
                sql = resp.get("sql_query")
                prov = resp.get("provenance") or resp.get("retrieved_docs")
                plots = resp.get("plots", [])

                df = df_from_api_data(data)
                if df.empty:
                    st.info("No points returned for these filters.")
                else:
                    df = normalize_columns(df)

                    # Detect float identifier column
                    possible_id_cols = ["float_id", "platform_number", "platform", "platformnumber", "wmo", "platform_id"]
                    found_id_col = next((c for c in possible_id_cols if c in df.columns), None)
                    if found_id_col:
                        df["display_id"] = df[found_id_col].astype(str).fillna(df["profile_id"].astype(str))
                    else:
                        df["display_id"] = df["profile_id"].astype(str)

                    # Ensure numeric lat/lon and show map if available
                    if "latitude" in df.columns and "longitude" in df.columns:
                        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
                        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
                        df = df.dropna(subset=["latitude", "longitude"])
                        if df.empty:
                            st.info("No valid lat/lon points after cleaning.")
                        else:
                            fig = px.scatter_mapbox(df, lat="latitude", lon="longitude", hover_name="display_id",
                                                    hover_data=["profile_id", "juld"], zoom=3, height=600)
                            fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":0,"l":0,"b":0})
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("Returned data does not include latitude/longitude columns to plot.")

                    # Render any backend-provided plots (complements the above)
                    if plots:
                        st.subheader("Backend visualizations")
                        render_plots_list(plots, key_prefix="explore_backend")

                    # Show SQL/provenance/download
                    if sql and st.checkbox("Show generated SQL for this query", value=st.session_state.get("show_sql_default")):
                        with st.expander("Generated SQL", expanded=False):
                            st.code(sql, language="sql")

                    if prov:
                        with st.expander("Provenance / retrieved documents", expanded=False):
                            for d in prov:
                                st.write(d.get("metadata") or d.get("source") or "(unknown)")

                    show_download_csv(df, filename="explore_results.csv")

# Profiles tab
with profiles_tab:
    st.header("Profiles — overlay & compare")
    profile_input = st.text_input("Enter profile IDs (comma separated) e.g. 15,23", value="")
    max_profiles = 6
    if st.button("Load profiles") and profile_input.strip():
        ids = [p.strip() for p in profile_input.split(",") if p.strip()]
        if len(ids) > max_profiles:
            st.warning(f"Limit: compare up to {max_profiles} profiles. Showing first {max_profiles}.")
            ids = ids[:max_profiles]
        nl_prompt = (
            f"Fetch level data for profiles {', '.join(ids)}. Return columns profile_id, pres_dbar, temp_degc, psal_psu. "
            f"Order by profile_id and pres_dbar DESC. Limit rows to {st.session_state.ui_max_rows}."
        )
        with st.spinner("Generating SQL and fetching data..."):
            resp = call_backend_nl(nl_prompt, dry_run=False)
        if resp.get("error"):
            st.error(resp["error"])
        else:
            data = resp.get("data", [])
            plots = resp.get("plots", [])
            df = df_from_api_data(data)
            if df.empty:
                st.info("No levels found for those profile IDs.")
            else:
                df = normalize_columns(df)
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                for pid, g in df.groupby("profile_id"):
                    g = g.sort_values("pres", ascending=False)
                    fig.add_trace(go.Scatter(x=g["temp"], y=g["pres"], mode="lines", name=f"Temp {pid}"), secondary_y=False)
                    fig.add_trace(go.Scatter(x=g["psal"], y=g["pres"], mode="lines", name=f"Sal {pid}", line=dict(dash="dash")), secondary_y=True)
                fig.update_yaxes(autorange="reversed", title_text="Pressure (dbar)")
                fig.update_xaxes(title_text="Value")
                st.plotly_chart(fig, use_container_width=True)

                # Render backend plots (if any)
                if plots:
                    st.subheader("Backend visualizations")
                    render_plots_list(plots, key_prefix="profiles_backend")

                st.subheader("Summary statistics")
                st.write(df.groupby("profile_id").agg({"temp": ["mean", "std", "min", "max"], "psal": ["mean", "std", "min", "max"]}).round(3))
                show_download_csv(df, filename="profiles_compare.csv")

# Trajectories tab
with traj_tab:
    st.header("Trajectories — float tracks & time slider")
    sample_btn = st.button("Load trajectory sample (200 floats)")
    if sample_btn:
        nl_prompt = (
            "Return float_id or platform identifier, and arrays of latitude and longitude ordered by time, "
            "for up to 200 floats (one row per float). Return columns float_id, lat, lon."
        )
        with st.spinner("Generating SQL and fetching trajectories..."):
            resp = call_backend_nl(nl_prompt, dry_run=False)
        if resp.get("error"):
            st.error(resp["error"])
        else:
            traj_df = df_from_api_data(resp.get("data", []))
            plots = resp.get("plots", [])
            if traj_df.empty:
                st.info("No trajectory data.")
            else:
                fig = go.Figure()
                for _, r in traj_df.iterrows():
                    try:
                        lats = parse_possible_array_cell(r.get("lat") or r.get("latitude") or [])
                        lons = parse_possible_array_cell(r.get("lon") or r.get("longitude") or [])
                        if len(lats) < 2 or len(lons) < 2:
                            continue
                        fig.add_trace(go.Scattergeo(lon=lons, lat=lats, mode="lines", opacity=0.6, name=str(r.get("float_id") or r.get("platform_number") or r.get("profile_id"))))
                    except Exception:
                        continue
                fig.update_layout(geo_scope="world", height=700, margin={"r":0,"t":0,"l":0,"b":0})
                st.plotly_chart(fig, use_container_width=True)

                if plots:
                    st.subheader("Backend visualizations")
                    render_plots_list(plots, key_prefix="traj_backend")

# Heatmap tab
with heatmap_tab:
    st.header("Heatmap — spatial density / variable intensity")
    var = st.selectbox("Variable for heatmap", options=["temp_degc", "psal_psu", "pres_dbar"])
    date_sel = st.date_input("Date to aggregate (approx)", value=datetime.date(2022, 1, 15))
    if st.button("Generate heatmap"):
        nl_prompt = (
            f"Return latitude, longitude, and {var} for records where juld::date = '{date_sel.isoformat()}'. Limit rows to {st.session_state.ui_max_rows}."
        )
        with st.spinner("Generating heatmap data..."):
            resp = call_backend_nl(nl_prompt, dry_run=False)
        if resp.get("error"):
            st.error(resp["error"])
        else:
            hdf = df_from_api_data(resp.get("data", []))
            plots = resp.get("plots", [])
            if hdf.empty:
                st.info("No data for that date/variable.")
            else:
                hdf = hdf.dropna(subset=["latitude", "longitude", var])
                hdf[var] = pd.to_numeric(hdf[var], errors="coerce")
                hdf = hdf.dropna(subset=[var])
                fig = px.density_mapbox(hdf, lat="latitude", lon="longitude", z=var, radius=6, center=dict(lat=0, lon=0), zoom=1)
                fig.update_layout(mapbox_style="open-street-map", height=700, margin={"r":0,"t":0,"l":0,"b":0})
                st.plotly_chart(fig, use_container_width=True)

                if plots:
                    st.subheader("Backend visualizations")
                    render_plots_list(plots, key_prefix="heatmap_backend")

                show_download_csv(hdf, filename="heatmap_data.csv")

# Provenance tab
with prov_tab:
    st.header("Provenance & Dry-run (inspect what model used)")
    user_q = st.text_input("Type a NL question or paste SQL to dry-run", value="")
    if st.button("Dry-run (show SQL & docs)") and user_q.strip():
        with st.spinner("Generating SQL (no execution)..."):
            resp = call_backend_nl(user_q, dry_run=True)
        if resp.get("error"):
            st.error(resp["error"])
        else:
            st.subheader("Generated SQL (dry-run)")
            sql = resp.get("sql_query", "(none)")
            st.code(sql, language="sql")
            prov = resp.get("provenance", []) or resp.get("retrieved_docs", [])
            plots = resp.get("plots", [])
            if plots:
                st.subheader("Backend visualizations (dry-run)")
                render_plots_list(plots, key_prefix="dryrun_backend")
            st.subheader("Retrieved Documents")
            if not prov:
                st.info("No provenance documents returned.")
            else:
                for doc in prov:
                    md = doc.get("metadata") or {}
                    source = md.get("source") or md.get("id") or doc.get("source") or "(unknown)"
                    st.markdown(f"**Source:** {source} — Score: {doc.get('score') or md.get('score', '')}")
                    st.write((doc.get("content") or doc.get("page_content") or "")[:1500])

# Admin tab
with admin_tab:
    st.header("Admin & diagnostics")
    st.markdown("Basic health checks and debug helpers.")
    try:
        h = requests.get(HEALTH_ENDPOINT, timeout=5)
        if h.ok:
            try:
                msg = h.json().get('message')
            except Exception:
                msg = h.text
            st.success(f"Backend healthy: {msg}")
        else:
            st.error(f"Backend returned status {h.status_code}")
    except Exception as e:
        st.error(f"Health check failed: {e}")

    st.markdown("---")
    st.subheader("Debug: raw NL prompt / dry-run")
    raw_q = st.text_area("Natural language prompt to send to backend (dry-run)", value="")
    col_dbg1, col_dbg2 = st.columns([1, 2])
    with col_dbg1:
        if st.button("Dry-run debug"):
            resp = call_backend_nl(raw_q, dry_run=True)
            st.write(resp)
            # Render returned plots if any
            render_plots_list(resp.get("plots", []), key_prefix="dbg_dryrun")
    with col_dbg2:
        if st.button("Query debug"):
            resp = call_backend_nl(raw_q, dry_run=False)
            st.write(resp)
            render_plots_list(resp.get("plots", []), key_prefix="dbg_query")

# ------------------------------
# End
# ------------------------------
