# api_server.py
import os, math, json
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, text
from typing import Optional

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("Set DATABASE_URL env var before running api_server.py")

app = FastAPI(title="ARGO viewport API (fast)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# tuned engine with pool
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=6,
    max_overflow=20,
    pool_timeout=30,
)

# Helper: grid-size mapping from zoom (heuristic)
def zoom_to_grid_deg(zoom: Optional[int]) -> float:
    if zoom is None:
        return 1.0
    # heuristic mapping — smaller grid at higher zooms
    # zoom 1 -> ~45 deg, zoom 3 -> ~11 deg, zoom 6 -> ~1.4 deg, zoom 9 -> 0.17 deg
    return max(0.02, 45.0 / (2 ** (zoom - 1)))  

@app.get("/clusters")
def clusters_geojson(
    min_lat: float = Query(...),
    min_lon: float = Query(...),
    max_lat: float = Query(...),
    max_lon: float = Query(...),
    zoom: Optional[int] = Query(None),
    grid_deg: Optional[float] = Query(None),  # override if provided
    limit: int = Query(1000),
):
    """
    Returns server-side aggregated clusters for the provided bbox.
    Clustering is done by grouping points into lat/lon grid cells of size `grid_deg` degrees.
    """
    if grid_deg is None:
        grid_deg = zoom_to_grid_deg(zoom)
    # defensive bounds clamp
    if min_lat >= max_lat or min_lon >= max_lon:
        raise HTTPException(status_code=400, detail="Invalid bbox")
    sql = text(f"""
    WITH pts AS (
      SELECT profile_id, platform_number AS float_id, geom
      FROM profiles
      WHERE geom && ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
    )
    SELECT
      (floor(ST_X(geom) / :g) * :g + :g/2.0) AS lon,
      (floor(ST_Y(geom) / :g) * :g + :g/2.0) AS lat,
      COUNT(*) AS cnt
    FROM pts
    GROUP BY floor(ST_X(geom) / :g), floor(ST_Y(geom) / :g)
    ORDER BY cnt DESC
    LIMIT :limit
    """)
    params = {"min_lon": min_lon, "min_lat": min_lat, "max_lon": max_lon, "max_lat": max_lat, "g": float(grid_deg), "limit": int(limit)}
    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    features = []
    for r in rows:
        lon = float(r["lon"]); lat = float(r["lat"]); cnt = int(r["cnt"])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"count": cnt}
        })
    return {"type":"FeatureCollection", "features": features, "meta": {"grid_deg": grid_deg, "requested_limit": limit}}

@app.get("/points_geojson")
def points_geojson(
    min_lat: float = Query(...),
    min_lon: float = Query(...),
    max_lat: float = Query(...),
    max_lon: float = Query(...),
    limit: int = Query(5000),
):
    """
    Return point GeoJSON inside bbox (uses GiST index via geom && envelope).
    """
    if min_lat >= max_lat or min_lon >= max_lon:
        raise HTTPException(status_code=400, detail="Invalid bbox")
    sql = text(f"""
    SELECT profile_id,
           platform_number AS float_id,
           latitude AS lat,
           longitude AS lon,
           juld AS timestamp,
           cycle_number,
           ST_AsGeoJSON(geom)::json AS geometry
    FROM profiles
    WHERE geom && ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
    ORDER BY juld DESC
    LIMIT :limit
    """)
    params = {"min_lon": min_lon, "min_lat": min_lat, "max_lon": max_lon, "max_lat": max_lat, "limit": int(limit)}
    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    features = []
    for r in rows:
        geom = r["geometry"]
        features.append({
            "type":"Feature",
            "geometry": geom,
            "properties": {
                "profile_id": int(r["profile_id"]) if r["profile_id"] is not None else None,
                "float_id": r["float_id"],
                "timestamp": str(r["timestamp"]),
                "cycle_number": int(r["cycle_number"]) if r["cycle_number"] is not None else None
            }
        })
    return {"type":"FeatureCollection", "features": features}

@app.get("/profile_levels")
def profile_levels(profile_id: int = Query(...), limit: int = Query(20000)):
    """
    Return levels for the profile (pres_dbar, temp_degc, psal_psu).
    """
    sql = text(f"SELECT pres_dbar, temp_degc, psal_psu FROM levels WHERE profile_id = :p ORDER BY pres_dbar ASC LIMIT :limit")
    with engine.connect() as conn:
        rows = conn.execute(sql, {"p": int(profile_id), "limit": int(limit)}).fetchall()
    if not rows:
        return {"profile_id": profile_id, "levels": []}
    levels = [{"pres_dbar": r["pres_dbar"], "temp_degc": r["temp_degc"], "psal_psu": r["psal_psu"]} for r in rows]
    return {"profile_id": profile_id, "levels": levels}
