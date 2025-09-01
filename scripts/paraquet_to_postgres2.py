# scripts/parquet_to_postgres.py
"""
Robust Parquet -> Postgres loader for ARGO data.

Features:
- Reads connection info from environment (.env supported via python-dotenv)
- Auto-falls back between Docker service hostname and localhost
- Retries connection until Postgres is ready
- Uses COPY via StringIO for fast bulk loading
- Backups any existing tables by renaming them with a timestamp
- Creates minimal schema if missing (attempts PostGIS extension; warns if unavailable)
- Chunked loading for levels to avoid memory issues
"""

import os
import sys
import time
from io import StringIO
from datetime import datetime
from typing import Optional

import pandas as pd
import psycopg2
from psycopg2 import sql, OperationalError
from dotenv import load_dotenv

# load .env file if present
load_dotenv()

# ----- Environment variables & defaults -----
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "agro")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

# Parquet paths
PROFILES_PARQUET = os.getenv("PROFILES_PARQUET", "data/interim/profiles.parquet")
LEVELS_PARQUET = os.getenv("LEVELS_PARQUET", "data/interim/levels.parquet")

# Loading options
LEVEL_CHUNK_ROWS = int(os.getenv("LEVEL_CHUNK_ROWS", "200000"))
MAX_CONNECT_RETRIES = int(os.getenv("MAX_CONNECT_RETRIES", "10"))
RETRY_BACKOFF_SEC = float(os.getenv("RETRY_BACKOFF_SEC", "2.0"))

# If set to "1" script will force localhost fallback regardless
FORCE_LOCAL = os.getenv("FORCE_LOCAL", "0") == "1"


def build_conn_params(host: str):
    return {
        "host": host,
        "port": PG_PORT,
        "dbname": PG_DB,
        "user": PG_USER,
        "password": PG_PASS,
    }


def try_connect(hosts=("db", "localhost", "127.0.0.1")):
    """
    Try to connect to Postgres using a list of hosts in order.
    Respects FORCE_LOCAL environment variable.
    Retries with exponential backoff.
    Returns a live psycopg2 connection or raises the last exception.
    """
    if FORCE_LOCAL:
        hosts = ("localhost", "127.0.0.1")

    # prefer explicit PG_HOST first if provided
    ordered = []
    if PG_HOST:
        ordered.append(PG_HOST)
    for h in hosts:
        if h not in ordered:
            ordered.append(h)

    last_exc = None
    attempt = 0
    for attempt in range(1, MAX_CONNECT_RETRIES + 1):
        for host in ordered:
            try:
                params = build_conn_params(host)
                print(f"[connect] trying host={host} (attempt {attempt}) ...")
                conn = psycopg2.connect(**params)
                conn.autocommit = False
                print(f"[connect] connected to Postgres on {host}:{PG_PORT} db='{PG_DB}' user='{PG_USER}'")
                return conn
            except Exception as e:
                last_exc = e
                # show concise reason
                print(f"[connect] host={host} failed: {e}")
        # backoff before next full round
        sleep_for = RETRY_BACKOFF_SEC * attempt
        print(f"[connect] retrying in {sleep_for:.1f}s ...")
        time.sleep(sleep_for)

    # if here, everything failed
    raise last_exc


def table_exists(cur, table_name: str) -> bool:
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = %s)",
        (table_name,),
    )
    return cur.fetchone()[0]


def backup_table(cur, table_name: str) -> Optional[str]:
    """Rename existing table to a timestamped backup if it exists."""
    if not table_exists(cur, table_name):
        return None
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    new_name = f"{table_name}_backup_{ts}"
    cur.execute(sql.SQL("ALTER TABLE {} RENAME TO {}").format(sql.Identifier(table_name), sql.Identifier(new_name)))
    return new_name


def create_schema(cur):
    """Create PostGIS extension (if available) and the profiles & levels tables."""
    # Try to create PostGIS extension if the server supports it; otherwise warn and continue.
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
        print("[schema] attempted to create postgis extension (if available).")
    except Exception as e:
        # If extension not available, warn but continue — we still can store lat/lon as numeric
        print("[schema] warning: could not create postgis extension (server may not have postgis).")
        print("         continuing without postgis. error:", e)

    # profiles table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS profiles (
            profile_id BIGINT PRIMARY KEY,
            source_file TEXT,
            profile_index_in_file INTEGER,
            platform_number TEXT,
            cycle_number INTEGER,
            juld TIMESTAMP WITH TIME ZONE,
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            direction TEXT,
            data_mode TEXT,
            project_name TEXT,
            geom GEOGRAPHY(POINT, 4326)
        );
        """
    )

    # indexes (use GIST if postgis present)
    try:
        cur.execute("CREATE INDEX IF NOT EXISTS idx_profiles_geom ON profiles USING GIST(geom);")
    except Exception:
        # fallback: create a btree index on lat/lon combination if GIST not available
        cur.execute("CREATE INDEX IF NOT EXISTS idx_profiles_lat_lon ON profiles(latitude, longitude);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_profiles_time ON profiles(juld);")

    # levels table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS levels (
            level_id BIGSERIAL PRIMARY KEY,
            profile_id BIGINT NOT NULL,
            level_index INTEGER,
            pres_dbar DOUBLE PRECISION,
            temp_degC DOUBLE PRECISION,
            psal_psu DOUBLE PRECISION,
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_levels_profile ON levels(profile_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_levels_depth ON levels(pres_dbar);")


def df_to_copy_stringio(df: pd.DataFrame, columns, header=True) -> StringIO:
    """
    Convert df[columns] to CSV in memory (StringIO) suitable for COPY ... FROM STDIN WITH CSV.
    Use ISO8601 (without timezone offset here) for timestamps via pandas to_csv formatting.
    """
    buf = StringIO()
    df.to_csv(buf, columns=columns, index=False, header=header, date_format="%Y-%m-%dT%H:%M:%S")
    buf.seek(0)
    return buf


def clean_profiles_df(df: pd.DataFrame) -> pd.DataFrame:
    # required mapping
    if "profile_global_id" not in df.columns:
        raise ValueError("profiles parquet missing 'profile_global_id' column")
    df = df.copy()

    # juld -> ensure datetime or NaT
    if "juld" in df.columns:
        df["juld"] = pd.to_datetime(df["juld"], errors="coerce", utc=True)
    else:
        df["juld"] = pd.NaT

    # coerce numeric lat/lon
    for c in ("latitude", "longitude"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = pd.NA

    # text fields: handle bytes -> str
    text_cols = ["source_file", "platform_number", "direction", "data_mode", "project_name"]
    for c in text_cols:
        if c in df.columns:
            df[c] = df[c].apply(lambda x: x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else (str(x) if pd.notna(x) else None))
        else:
            df[c] = None

    # enforce profile_id integer
    df["profile_id"] = df["profile_global_id"].astype("Int64")

    # optional: trim direction / data_mode to 1 char safely
    df["direction"] = df["direction"].astype("string").str[:1]
    df["data_mode"] = df["data_mode"].astype("string").str[:1]

    return df


def load_profiles(conn, cur, profiles_df: pd.DataFrame):
    print("[profiles] Preparing profiles for load...")
    df = clean_profiles_df(profiles_df)

    # temporary staging table
    cur.execute("DROP TABLE IF EXISTS tmp_profiles;")
    cur.execute(
        """
        CREATE TEMP TABLE tmp_profiles (
            profile_id BIGINT,
            source_file TEXT,
            profile_index_in_file INTEGER,
            platform_number TEXT,
            cycle_number INTEGER,
            juld TIMESTAMP WITH TIME ZONE,
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            direction TEXT,
            data_mode TEXT,
            project_name TEXT
        ) ON COMMIT DROP;
        """
    )

    cols = [
        "profile_id",
        "source_file",
        "profile_index_in_file",
        "platform_number",
        "cycle_number",
        "juld",
        "latitude",
        "longitude",
        "direction",
        "data_mode",
        "project_name",
    ]

    buf = df_to_copy_stringio(df, cols, header=True)
    print("[profiles] COPYing profiles into temp table...")
    cur.copy_expert("COPY tmp_profiles FROM STDIN WITH CSV HEADER", buf)

    print("[profiles] Upserting into profiles table...")
    cur.execute(
        """
        INSERT INTO profiles (
            profile_id, source_file, profile_index_in_file,
            platform_number, cycle_number, juld, latitude, longitude,
            direction, data_mode, project_name, geom
        )
        SELECT
            profile_id, source_file, profile_index_in_file,
            platform_number, cycle_number, juld, latitude, longitude,
            direction, data_mode, project_name,
            CASE
              WHEN longitude IS NOT NULL AND latitude IS NOT NULL
              THEN ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
              ELSE NULL
            END
        FROM tmp_profiles
        ON CONFLICT (profile_id) DO UPDATE
          SET source_file = EXCLUDED.source_file,
              profile_index_in_file = EXCLUDED.profile_index_in_file,
              platform_number = EXCLUDED.platform_number,
              cycle_number = EXCLUDED.cycle_number,
              juld = EXCLUDED.juld,
              latitude = EXCLUDED.latitude,
              longitude = EXCLUDED.longitude,
              direction = EXCLUDED.direction,
              data_mode = EXCLUDED.data_mode,
              project_name = EXCLUDED.project_name,
              geom = EXCLUDED.geom;
        """
    )
    conn.commit()
    print(f"[profiles] Loaded {len(df)} profiles.")


def clean_levels_df(df: pd.DataFrame) -> pd.DataFrame:
    if "profile_global_id" not in df.columns:
        raise ValueError("levels parquet missing 'profile_global_id' column")
    df = df.copy()
    df["profile_id"] = df["profile_global_id"].astype("Int64")
    for c in ("pres_dbar", "temp_degC", "psal_psu"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = pd.NA
    if "level_index" not in df.columns:
        df["level_index"] = pd.NA
    return df[["profile_id", "level_index", "pres_dbar", "temp_degC", "psal_psu"]]


def load_levels(conn, cur, levels_df: pd.DataFrame):
    print("[levels] Preparing levels for load...")
    df = clean_levels_df(levels_df)

    # delete existing levels for incoming profile_ids (avoid duplicates)
    profile_ids = df["profile_id"].dropna().unique().tolist()
    if profile_ids:
        print(f"[levels] Deleting existing levels for {len(profile_ids)} profiles...")
        cur.execute("DELETE FROM levels WHERE profile_id = ANY(%s);", (profile_ids,))
        conn.commit()

    total_rows = len(df)
    if total_rows == 0:
        print("[levels] No level rows to load.")
        return

    print(f"[levels] Loading {total_rows} rows in chunks of {LEVEL_CHUNK_ROWS} ...")
    start = 0
    while start < total_rows:
        end = min(start + LEVEL_CHUNK_ROWS, total_rows)
        chunk = df.iloc[start:end]
        buf = df_to_copy_stringio(chunk, ["profile_id", "level_index", "pres_dbar", "temp_degC", "psal_psu"], header=False)
        cur.copy_expert("COPY levels (profile_id, level_index, pres_dbar, temp_degC, psal_psu) FROM STDIN WITH CSV", buf)
        conn.commit()
        print(f"[levels] Loaded rows {start}..{end-1}")
        start = end

    print("[levels] Completed loading.")


def main():
    print("Parquet -> Postgres loader (profiles + levels)")
    # Connect (with retries & host fallbacks)
    try:
        conn = try_connect()
    except Exception as e:
        print("[ERROR] Could not connect to Postgres after retries:", e)
        sys.exit(1)

    cur = conn.cursor()

    # Backup existing tables if present
    print("[main] Checking and backing up existing tables if needed...")
    prof_bak = backup_table(cur, "profiles")
    lev_bak = backup_table(cur, "levels")
    if prof_bak or lev_bak:
        print("[main] Renamed existing tables:")
        if prof_bak:
            print(" - profiles ->", prof_bak)
        if lev_bak:
            print(" - levels ->", lev_bak)

    # Create schema (will create tables if missing)
    print("[main] Creating/ensuring schema...")
    try:
        create_schema(cur)
        conn.commit()
    except Exception as e:
        print("[ERROR] schema creation failed:", e)
        conn.rollback()
        cur.close()
        conn.close()
        sys.exit(1)

    # verify parquet files exist
    if not os.path.exists(PROFILES_PARQUET):
        print("[main] Profiles parquet not found:", PROFILES_PARQUET)
        cur.close()
        conn.close()
        return
    if not os.path.exists(LEVELS_PARQUET):
        print("[main] Levels parquet not found:", LEVELS_PARQUET)
        cur.close()
        conn.close()
        return

    # read parquet files
    print("[main] Reading parquet files ...")
    try:
        profiles_df = pd.read_parquet(PROFILES_PARQUET)
        levels_df = pd.read_parquet(LEVELS_PARQUET)
    except Exception as e:
        print("[ERROR] reading parquet files failed:", e)
        cur.close()
        conn.close()
        sys.exit(1)

    # load data
    try:
        if not profiles_df.empty:
            load_profiles(conn, cur, profiles_df)
        else:
            print("[main] No profiles to load.")
        if not levels_df.empty:
            load_levels(conn, cur, levels_df)
        else:
            print("[main] No levels to load.")
    except Exception as e:
        print("[ERROR] during load, rolling back:", e)
        conn.rollback()
        cur.close()
        conn.close()
        raise

    cur.close()
    conn.close()
    print("[main] Done. All data loaded successfully.")


if __name__ == "__main__":
    main()
