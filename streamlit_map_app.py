# streamlit_map_app.py
import os, requests, json, math
import streamlit as st
import pandas as pd
import folium
from folium import IFrame
from folium.plugins import MarkerCluster, HeatMap, Fullscreen
from streamlit_folium import st_folium
import plotly.express as px

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DEFAULT_MAX_POINTS = 2000  # conservative default for client

st.set_page_config(layout="wide", page_title="ARGO — Viewport Map", initial_sidebar_state="collapsed")
st.markdown("<style>.full-map {height:85vh !important}</style>", unsafe_allow_html=True)

# Minimal left controls collapsed to give max map space
with st.sidebar.expander("Controls (click to expand)", expanded=False):
    max_points = st.number_input("Max points to load (client-side)", min_value=200, max_value=20000, value=DEFAULT_MAX_POINTS, step=200)
    auto_load_on_move = st.checkbox("Auto-load visible points when panned/zoomed", value=False)
    show_heat = st.checkbox("Show heatmap", value=False)
    grid_zoom_factor = st.slider("Grid sensitivity (clusters)", min_value=0.5, max_value=3.0, value=1.0)

st.title("ARGO — Fast Viewport Map")
st.write("Pan & zoom the map. Clusters are loaded for the visible viewport. Click 'Load visible points' to fetch point markers.")

# initial base map
center = (5.0, 80.0)
m = folium.Map(location=center, zoom_start=3, tiles="CartoDB positron")
Fullscreen(position="topright").add_to(m)
folium.TileLayer("CartoDB positron", name="Light").add_to(m)
folium.TileLayer("CartoDB Dark_Matter", name="Dark").add_to(m)
folium.TileLayer("Esri.WorldImagery", name="Satellite", attr="Esri").add_to(m)
folium.LayerControl().add_to(m)

# render once to get bounds & zoom from user interaction
map_result = st_folium(m, width=1100, height=750)
bounds = map_result.get("bounds") if isinstance(map_result, dict) else None
zoom = map_result.get("zoom") if isinstance(map_result, dict) else None

if bounds:
    min_lat = bounds["_southWest"]["lat"]
    min_lon = bounds["_southWest"]["lng"]
    max_lat = bounds["_northEast"]["lat"]
    max_lon = bounds["_northEast"]["lng"]
else:
    # fallback to world bbox
    min_lat, min_lon, max_lat, max_lon = -90, -180, 90, 180

# compute grid deg via same heuristic as server (approx)
def zoom_to_grid_deg(zoom):
    if zoom is None:
        return 1.0
    return max(0.02, 45.0 / (2 ** (zoom - 1)))

grid_deg = zoom_to_grid_deg(zoom) * float(grid_zoom_factor)

# Fetch clusters for current viewport — cheap server-side aggregation
try:
    r = requests.get(f"{API_URL}/clusters", params={
        "min_lat": min_lat, "min_lon": min_lon, "max_lat": max_lat, "max_lon": max_lon,
        "zoom": zoom, "grid_deg": grid_deg, "limit": 2000
    }, timeout=20)
    r.raise_for_status()
    clusters_geo = r.json()
except Exception as e:
    st.error(f"Error fetching clusters from API: {e}")
    clusters_geo = {"features": []}

# Create a fresh map with clusters overlay
m2 = folium.Map(location=[(min_lat+max_lat)/2, (min_lon+max_lon)/2], zoom_start=zoom or 3, tiles="CartoDB positron")
Fullscreen(position="topright").add_to(m2)
folium.TileLayer("CartoDB positron").add_to(m2)
folium.TileLayer("CartoDB Dark_Matter").add_to(m2)
folium.TileLayer("Esri.WorldImagery").add_to(m2)

# Add clusters markers (sized by count)
for feat in clusters_geo.get("features", [])[:2000]:
    lon, lat = feat["geometry"]["coordinates"]
    cnt = feat["properties"]["count"]
    radius = 6 + min(30, int(math.sqrt(cnt) * 2))
    folium.CircleMarker(location=(lat, lon), radius=radius, color="#ff7f0e", fill=True, fill_opacity=0.7,
                        tooltip=f"Cluster count: {cnt}").add_to(m2)

# optionally heatmap using cluster centroids (fast)
if show_heat and clusters_geo.get("features"):
    heat_pts = [[f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0], f["properties"]["count"]] for f in clusters_geo["features"]]
    HeatMap(heat_pts, radius=15, blur=10).add_to(m2)

# Add a small UI control to load visible points
load_points = st.button("Load visible points (markers)")

# If auto-load enabled, trigger load
if auto_load_on_move:
    load_points = True

points_geo = None
if load_points:
    try:
        resp = requests.get(f"{API_URL}/points_geojson", params={
            "min_lat": min_lat, "min_lon": min_lon, "max_lat": max_lat, "max_lon": max_lon,
            "limit": max_points
        }, timeout=30)
        resp.raise_for_status()
        points_geo = resp.json()
    except Exception as e:
        st.error(f"Error fetching points: {e}")
        points_geo = None

# If points loaded, add them with clustering
if points_geo and points_geo.get("features"):
    marker_cluster = MarkerCluster(name="Points", disableClusteringAtZoom=8)
    marker_cluster.add_to(m2)
    # convert to DataFrame for client-side nearest lookups
    rows = []
    for f in points_geo["features"]:
        lon, lat = f["geometry"]["coordinates"]
        prop = f["properties"]
        pid = prop.get("profile_id"); fid = prop.get("float_id"); ts = prop.get("timestamp")
        rows.append({"profile_id": pid, "float_id": fid, "lat": lat, "lon": lon, "timestamp": ts})
        tooltip = f"{fid} — {ts}"
        popup_html = f"<div style='font-family: Arial; font-size:12px'><b>Float:</b> {fid}<br/><b>Profile:</b> {pid}<br/><b>Time:</b> {ts}</div>"
        iframe = IFrame(popup_html, width=260, height=120)
        folium.Marker(location=(lat, lon), tooltip=tooltip, popup=folium.Popup(iframe)).add_to(marker_cluster)
    points_df = pd.DataFrame(rows)
else:
    points_df = pd.DataFrame(columns=["profile_id","float_id","lat","lon","timestamp"])

# final render of the interactive map
st_data = st_folium(m2, width=1200, height=800)

# Inspector area on the right (minimal by default to give map space)
with st.sidebar.expander("Inspector & profile", True):
    st.write("Click a marker to inspect the nearest profile, or pick a float below.")
    chosen = st.selectbox("Select float (optional)", options=[""] + sorted(points_df["float_id"].unique().tolist()))
    selected_float = chosen if chosen else None

    # If user clicked (st_folium provides last_clicked)
    last_click = st_data.get("last_clicked") if isinstance(st_data, dict) else None
    selected_profile_id = None

    if last_click and not selected_float:
        # small search around clicked point (0.05 deg ~ ~5km depending on lat)
        latc = last_click.get("lat"); lonc = last_click.get("lng")
        if latc and lonc:
            # if we have points loaded client-side, find nearest
            if not points_df.empty:
                points_df["_d"] = points_df.apply(lambda r: math.hypot(r["lat"] - latc, r["lon"] - lonc), axis=1)
                nearest = points_df.nsmallest(1, "_d")
                if not nearest.empty:
                    selected_profile_id = int(nearest.iloc[0]["profile_id"])
                    selected_float = nearest.iloc[0]["float_id"]
            else:
                # fetch tiny bbox around click from API to find nearest
                delta = 0.05
                try:
                    r = requests.get(f"{API_URL}/points_geojson", params={
                        "min_lat": latc - delta, "min_lon": lonc - delta, "max_lat": latc + delta, "max_lon": lonc + delta, "limit": 10
                    }, timeout=10)
                    r.raise_for_status()
                    pgeo = r.json()
                    if pgeo.get("features"):
                        f0 = pgeo["features"][0]
                        selected_profile_id = f0["properties"]["profile_id"]
                        selected_float = f0["properties"]["float_id"]
                except Exception:
                    selected_profile_id = None

    # if user selected via dropdown, prefer that and fetch latest profile for that float
    if selected_float and not selected_profile_id:
        # call server to get recent profiles for float (use /points_geojson small bbox around its points if available)
        candidates = points_df[points_df["float_id"] == selected_float]
        if not candidates.empty:
            # pick any profile id from loaded points (most recent)
            selected_profile_id = int(candidates.iloc[0]["profile_id"])
        else:
            # fallback: call cluster /points endpoint across global bbox for this float (inefficient) - try small bbox search around world — but keep simple:
            selected_profile_id = None

    if selected_profile_id:
        st.markdown(f"### Float: {selected_float} — Profile: {selected_profile_id}")
        try:
            r = requests.get(f"{API_URL}/profile_levels", params={"profile_id": int(selected_profile_id)}, timeout=20)
            r.raise_for_status()
            res = r.json()
            levels = pd.DataFrame(res.get("levels", []))
            if not levels.empty:
                st.dataframe(levels.head(20))
                fig = px.line(levels, x="temp_degc", y="pres_dbar", title="Temp (°C) vs Pressure (dbar)", markers=False)
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)
                csv = levels.to_csv(index=False).encode("utf-8")
                st.download_button("Download profile CSV", data=csv, file_name=f"profile_{selected_profile_id}.csv")
            else:
                st.info("No level measurements for this profile.")
        except Exception as e:
            st.error(f"Error fetching profile levels: {e}")
    else:
        st.info("No profile selected (click a marker or pick a float after loading visible points).")
