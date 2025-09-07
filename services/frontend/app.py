# services/frontend/app.py
"""
FloatChat Streamlit frontend — RAG-driven (no hardcoded SQL).
This frontend sends natural language prompts to the backend (/query and /query/dry) and
relies on the backend (RAG + Chroma + schema introspection) to generate safe SQL and
return results.

This version automatically renders plot specifications returned by the backend.
Rewritten for a cleaner, more professional, and modern UI.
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
# Configuration & Page Setup
# ------------------------------
st.set_page_config(
    page_title="FloatChat — ARGO Explorer",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- API Configuration ---
API_URL = os.getenv("API_URL", "http://api:8000")
QUERY_ENDPOINT = f"{API_URL}/query"
DRY_RUN_ENDPOINT = f"{API_URL}/query/dry"
HEALTH_ENDPOINT = f"{API_URL}/health"

# --- UI Configuration ---
MAX_DISPLAY_ROWS = int(os.environ.get("MAX_DISPLAY_ROWS", 5000))
SHORT_NAMES = {"temp_degc": "temp", "psal_psu": "psal", "pres_dbar": "pres"}

# ------------------------------
# Custom CSS for Professional Look
# ------------------------------
def load_css():
    st.markdown("""
        <style>
            /* General App Styling */
            .stApp {
                background-color: #0f172a; /* Slate 900 */
            }
            .st-emotion-cache-18ni7ap, .st-emotion-cache-z5fcl4 {
                 background-color: #1e293b; /* Slate 800 */
            }

            /* Containers and Cards */
            .st-emotion-cache-r421ms {
                border: 1px solid #334155; /* Slate 700 */
                border-radius: 0.5rem;
            }
            .st-emotion-cache-1v0mbdj, .st-emotion-cache-1r6slb0 {
                border-radius: 0.5rem;
                border: 1px solid #334155; /* Slate 700 */
                background-color: #1e293b; /* Slate 800 */
            }
            .st-emotion-cache-1r6slb0:hover {
                 border-color: #0ea5e9; /* Sky 500 */
            }

            /* Chat Interface */
            [data-testid="stChatMessage"] {
                background-color: #334155; /* Slate 700 */
                border-radius: 0.5rem;
                padding: 1rem;
                margin-bottom: 1rem;
            }
            .st-emotion-cache-1c7y2kd {
                background-color: transparent;
            }
            [data-testid="stExpander"] {
                border-color: #475569; /* Slate 600 */
            }
            [data-testid="stExpander"] summary:hover {
                color: #0ea5e9; /* Sky 500 */
            }

            /* Buttons */
            .stButton>button {
                border-radius: 0.5rem;
                border: 1px solid #0ea5e9; /* Sky 500 */
                background-color: transparent;
                color: #0ea5e9;
                transition: all 0.2s ease-in-out;
            }
            .stButton>button:hover {
                background-color: #0ea5e9;
                color: white;
                border-color: #0ea5e9;
            }
            .stButton>button:focus {
                box-shadow: 0 0 0 2px #0ea5e9;
            }
            .stDownloadButton>button {
                 border-radius: 0.5rem;
                 border: 1px solid #10b981; /* Emerald 500 */
                 background-color: transparent;
                 color: #10b981;
                 transition: all 0.2s ease-in-out;
            }
            .stDownloadButton>button:hover {
                 background-color: #10b981;
                 color: white;
            }

        </style>
    """, unsafe_allow_html=True)

# ------------------------------
# Helper Utilities
# ------------------------------

# Use Streamlit's caching to avoid re-running the same query
@st.cache_data(ttl=3600, show_spinner="Querying backend...")
def call_backend_nl(question: str, dry_run: bool = False, timeout: int = 90) -> dict:
    """Calls the backend API with a natural language question."""
    endpoint = DRY_RUN_ENDPOINT if dry_run else QUERY_ENDPOINT
    payload = {"question": question, "conversation_id": st.session_state.get("conversation_id")}
    try:
        r = requests.post(endpoint, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Network error: {e}"}
    except ValueError:
        return {"error": "Invalid JSON response from backend."}

def df_from_api_data(data: List[dict]) -> pd.DataFrame:
    """Safely creates a DataFrame from API response data."""
    if not data:
        return pd.DataFrame()
    try:
        return pd.DataFrame(data)
    except Exception:
        # Fallback for inconsistent dict keys
        return pd.DataFrame.from_records(data)

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renames columns for brevity using SHORT_NAMES mapping."""
    df = df.copy()
    rename_map = {c: SHORT_NAMES[c] for c in df.columns if c in SHORT_NAMES}
    if rename_map:
        df = df.rename(columns=rename_map)
    return df

def show_download_csv(df: pd.DataFrame, filename: str):
    """Renders a download button for a DataFrame."""
    if not df.empty:
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download as CSV", csv, file_name=filename, mime="text/csv")

def parse_possible_array_cell(val: Any) -> List:
    """Parses a cell that might contain a string representation of an array."""
    if val is None: return []
    if isinstance(val, (list, tuple, np.ndarray)): return list(val)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                # Attempt to parse as JSON list
                return json.loads(s.replace("'", '"'))
            except json.JSONDecodeError:
                # Fallback for simple comma-separated values
                items = [item.strip().strip("'\"") for item in s[1:-1].split(",")]
                return [pd.to_numeric(item, errors='ignore') for item in items if item]
    return [val]


# ------------------------------
# Plot Rendering Engine
# ------------------------------

def _maybe_fig_from_plot_spec(plot: dict) -> Optional[go.Figure]:
    """
    Converts a backend 'plot' spec into a Plotly figure, checking for empty data first.
    """
    if not isinstance(plot, dict): return None

    # Universal check for empty data to prevent blank plots
    # This is the key change to prevent rendering empty charts
    if (("x" in plot and not plot.get("x")) or
        ("y" in plot and not plot.get("y")) or
        ("values" in plot and not plot.get("values")) or
        ("lat" in plot and not plot.get("lat")) or
        ("data" in plot and not plot.get("data"))):
        return None # Return None if essential data is missing or empty

    if 'data' in plot and 'layout' in plot: return go.Figure(plot)

    ptype = plot.get("type", "").lower()
    title = plot.get("title", "Untitled Plot")
    data = plot.get("data", {})

    try:
        if ptype == "timeseries":
            df = pd.DataFrame({'x': plot.get("x", []), 'y': plot.get("y", [])})
            return px.line(df, x='x', y='y', title=title, markers=True)
        elif ptype == "scattergeo":
            df = pd.DataFrame({'lat': plot.get("lat", []), 'lon': plot.get("lon", [])})
            df['label'] = plot.get("label", "")
            df['color'] = plot.get("color", None)
            fig = px.scatter_mapbox(df, lat="lat", lon="lon", hover_name="label", color="color",
                                    color_continuous_scale=px.colors.cyclical.IceFire, zoom=1, height=600)
            fig.update_layout(mapbox_style="carto-positron", title=title)
            return fig
        elif ptype == "histogram":
            return px.histogram(pd.DataFrame({"values": plot.get("values", [])}), x="values", title=title, nbins=plot.get("bins"))
        elif ptype == "boxplot":
            return px.box(pd.DataFrame({"values": plot.get("values", [])}), y="values", title=title)
        elif ptype == "scatter_matrix":
            df = pd.DataFrame(data)
            return px.scatter_matrix(df, dimensions=plot.get("columns", df.columns), title=title)
        elif ptype == "scatter":
            df = pd.DataFrame({'x': plot.get("x", []), 'y': plot.get("y", [])})
            return px.scatter(df, x='x', y='y', title=title)
    except Exception:
        return None
    return None

def render_plots_from_response(plots: List[dict]):
    """Renders a list of plot specifications from the API response."""
    if not plots:
        return

    plot_figs = [(_maybe_fig_from_plot_spec(p), p.get("title", "Plot")) for p in plots]
    valid_figs = [(fig, title) for fig, title in plot_figs if fig]

    if not valid_figs:
        st.info("The backend provided plot specifications, but they could not be rendered.")
        return

    if len(valid_figs) == 1:
        st.plotly_chart(valid_figs[0][0], use_container_width=True)
    else:
        # Use tabs for multiple plots
        tab_titles = [f"📊 {title}" for _, title in valid_figs]
        tabs = st.tabs(tab_titles)
        for i, tab in enumerate(tabs):
            with tab:
                st.plotly_chart(valid_figs[i][0], use_container_width=True)

# ------------------------------
# Page Rendering Functions
# ------------------------------

def render_chat_page():
    """Renders the main conversational chat interface."""
    st.header("ARGO Float Conversational Explorer")
    st.markdown("Ask any question about the ARGO float dataset in plain English. The AI will generate and execute a database query to find the answer.")

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "How can I help you explore the ARGO float data today?"}]
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # Display collapsable sections for details
            if "sql_query" in message:
                with st.expander("Show Generated SQL"):
                    st.code(message["sql_query"], language="sql")
            if "provenance" in message:
                 with st.expander("Show Context / Provenance"):
                    st.json(message["provenance"])
            if message.get("plots"):
                render_plots_from_response(message["plots"])


    # Chat input
    if prompt := st.chat_input("e.g., Show the 5 most recent profiles"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response = call_backend_nl(prompt)
            if response.get("error"):
                st.error(response["error"])
                st.session_state.messages.append({"role": "assistant", "content": f"Error: {response['error']}"})
            else:
                st.session_state.conversation_id = response.get("conversation_id")
                # Structure the response message
                assistant_message = {
                    "role": "assistant",
                    "content": response.get("natural_language_response", "I found some results for you."),
                    "sql_query": response.get("sql_query"),
                    "provenance": response.get("provenance"),
                    "plots": response.get("plots")
                }
                st.session_state.messages.append(assistant_message)
                st.rerun()

def render_explore_page():
    """Renders the map-based data exploration tool."""
    st.header("Geospatial Explorer")
    st.markdown("Filter ARGO profiles by location and date range.")

    with st.form("explore_form"):
        st.subheader("Filters")
        c1, c2 = st.columns(2)
        with c1:
            lat_center = st.number_input("Center Latitude", value=10.0, format="%.2f")
            lon_center = st.number_input("Center Longitude", value=70.0, format="%.2f")
            start_date = st.date_input("Start Date", datetime.date(2022, 3, 1))
        with c2:
            lat_window = st.slider("Latitude Window (±°)", 0.1, 10.0, 1.0, 0.1)
            lon_window = st.slider("Longitude Window (±°)", 0.1, 10.0, 1.0, 0.1)
            end_date = st.date_input("End Date", datetime.date(2022, 3, 31))

        submitted = st.form_submit_button("Search Area")

    if submitted:
        nl_prompt = (
            f"List profiles between lat {lat_center - lat_window:.2f} and {lat_center + lat_window:.2f}, "
            f"and lon {lon_center - lon_window:.2f} and {lon_center + lon_window:.2f}, "
            f"from {start_date.isoformat()} to {end_date.isoformat()}. "
            f"Return profile_id, juld, latitude, longitude, and platform_number. "
            f"Limit to {MAX_DISPLAY_ROWS}."
        )
        response = call_backend_nl(nl_prompt)
        if response.get("error"):
            st.error(response['error'])
        else:
            df = df_from_api_data(response.get("data", []))
            if df.empty:
                st.warning("No profiles found matching your criteria.")
            else:
                st.success(f"Found {len(df)} profiles.")
                df = normalize_columns(df)
                fig = px.scatter_mapbox(
                    df, lat="latitude", lon="longitude",
                    hover_name="profile_id", hover_data=["juld", "platform_number"],
                    zoom=3, height=600, center={"lat": lat_center, "lon": lon_center}
                )
                fig.update_layout(mapbox_style="carto-positron", margin={"r":0, "t":0, "l":0, "b":0})
                st.plotly_chart(fig, use_container_width=True)
                show_download_csv(df, "explore_results.csv")
                render_plots_from_response(response.get("plots", []))

def render_profiles_page():
    """Renders the tool for comparing measurement profiles."""
    st.header("Profile Comparison")
    st.markdown("Visualize and compare vertical profiles (temperature, salinity) for specific profile IDs.")
    profile_input = st.text_input("Enter Profile IDs (comma-separated)", "15, 23")

    if st.button("Load and Compare Profiles"):
        ids = [p.strip() for p in profile_input.split(",") if p.strip()]
        if not ids:
            st.warning("Please enter at least one profile ID.")
        else:
            nl_prompt = (
                f"Fetch level data for profile_ids {', '.join(ids)}. "
                f"Return profile_id, pres_dbar, temp_degc, psal_psu. "
                f"Order by profile_id, pres_dbar DESC. Limit to {MAX_DISPLAY_ROWS}."
            )
            response = call_backend_nl(nl_prompt)
            if response.get("error"):
                st.error(response['error'])
            else:
                df = df_from_api_data(response.get("data", []))
                if df.empty:
                    st.warning("No data found for the specified profile IDs.")
                else:
                    df = normalize_columns(df)
                    fig = make_subplots(rows=1, cols=2, subplot_titles=("Temperature vs Pressure", "Salinity vs Pressure"))
                    for pid, g in df.groupby("profile_id"):
                        g = g.sort_values("pres", ascending=False)
                        fig.add_trace(go.Scatter(x=g["temp"], y=g["pres"], name=f"Temp {pid}", mode='lines'), row=1, col=1)
                        fig.add_trace(go.Scatter(x=g["psal"], y=g["pres"], name=f"Salinity {pid}", mode='lines'), row=1, col=2)
                    fig.update_yaxes(title_text="Pressure (dbar)", autorange="reversed", row=1, col=1)
                    fig.update_yaxes(autorange="reversed", row=1, col=2)
                    fig.update_layout(height=600, legend_tracegroupgap=250)
                    st.plotly_chart(fig, use_container_width=True)
                    show_download_csv(df, "profile_comparison.csv")
                    render_plots_from_response(response.get("plots", []))

def render_admin_page():
    """Renders the admin and diagnostics page."""
    st.header("Admin & Diagnostics")
    st.markdown("Check backend health and perform dry-runs of queries.")

    st.subheader("Backend Health Check")
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=5)
        if r.ok:
            st.success(f"✅ Backend is healthy. Message: `{r.json().get('message', 'OK')}`")
        else:
            st.error(f"❌ Backend returned status {r.status_code}: {r.text}")
    except requests.RequestException as e:
        st.error(f"❌ Health check failed. Could not connect to backend at `{API_URL}`. Error: {e}")

    st.subheader("Query Dry-Run")
    st.markdown("Inspect the generated SQL and context for a question without executing it.")
    user_q = st.text_area("Enter a question to dry-run:", "What is the average temperature in March 2022?")
    if st.button("Perform Dry-Run"):
        response = call_backend_nl(user_q, dry_run=True)
        if response.get("error"):
            st.error(response["error"])
        else:
            st.success("Dry-run successful.")
            st.markdown("##### Generated SQL")
            st.code(response.get("sql_query", "(No SQL generated)"), language="sql")
            st.markdown("##### Retrieved Context (Provenance)")
            st.json(response.get("provenance", "(No context retrieved)"))
            st.markdown("##### Diagnostics")
            st.write(response.get("diagnostics", "(None)"))

# ------------------------------
# Main App Structure
# ------------------------------

def main():
    """Main function to run the Streamlit app."""
    load_css()

    with st.sidebar:
        st.image("https://raw.githubusercontent.com/ombho/floatchat-assets/main/logo.png", width=100)
        st.title("vansh")
        st.markdown("AI-driven ARGO Explorer")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ("Chat", "Geospatial Explorer", "Profile Comparison", "Admin"),
            label_visibility="collapsed"
        )
        st.markdown("---")
        st.info(f"Connected to API: `{API_URL}`")

    # Page routing
    if page == "Chat":
        render_chat_page()
    elif page == "Geospatial Explorer":
        render_explore_page()
    elif page == "Profile Comparison":
        render_profiles_page()
    elif page == "Admin":
        render_admin_page()

if __name__ == "__main__":
    main()
