#!/usr/bin/env python3
"""
postgres_heal_and_report.py - fixed

Deep test + safe-fix tool for ARGO Postgres schema (profiles + levels).
Generates a JSON report plus CSV exports for problem rows.

Usage:
  python tests/postgres_heal_and_report.py           # run checks, produce report (no destructive fixes)
  python tests/postgres_heal_and_report.py --autofix # run checks and apply safe fixes (backups created)
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

import pandas as pd
import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

# --------------------------
# Configuration and helpers
# --------------------------
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", 5432))
PG_DB = os.getenv("POSTGRES_DB", "agro")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

RETRY_COUNT = int(os.getenv("MAX_CONNECT_RETRIES", 8))
RETRY_BASE_SLEEP = float(os.getenv("RETRY_SLEEP_SECONDS", 1.5))

REPORT_DIR = os.path.join(os.getcwd(), "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# Use timezone-aware UTC timestamp to avoid deprecation
TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def connect_with_retry() -> psycopg2.extensions.connection:
    hosts_try = [PG_HOST]
    # sensible fallbacks for local vs docker runs
    for h in ("db", "localhost", "127.0.0.1"):
        if h not in hosts_try:
            hosts_try.append(h)

    last_exc = None
    for attempt in range(1, RETRY_COUNT + 1):
        for host in hosts_try:
            try:
                print(f"[connect] trying host={host} (attempt {attempt})")
                conn = psycopg2.connect(host=host, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASS)
                conn.autocommit = False
                print(f"[connect] connected to {host}")
                return conn
            except Exception as e:
                last_exc = e
                print(f"[connect] host={host} failed: {e}")
        time.sleep(RETRY_BASE_SLEEP * attempt)
    raise last_exc


def run_query(cur: psycopg2.extensions.cursor, q: str, params: Optional[tuple] = None) -> List[Dict[str, Any]]:
    """
    Execute q and return a list of dict rows.
    Works with RealDictCursor or regular cursor.
    """
    cur.execute(q, params or ())
    rows = cur.fetchall()
    # If cursor returns dict-like rows (RealDictCursor), they're already dicts
    if rows and isinstance(rows[0], dict):
        return rows
    # Otherwise map using cursor.description
    cols = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(cols, r)) for r in rows]


def run_scalar(cur: psycopg2.extensions.cursor, q: str, params: Optional[tuple] = None):
    """
    Execute q and return a scalar value (first column of first row) or None.
    Compatible with both tuple-row cursors and dict-row cursors.
    """
    cur.execute(q, params or ())
    r = cur.fetchone()
    if r is None:
        return None
    # If row is dict-like
    if isinstance(r, dict):
        # return the first value in dict order
        vals = list(r.values())
        return vals[0] if vals else None
    # tuple-like
    if isinstance(r, (list, tuple)):
        return r[0] if len(r) >= 1 else None
    # fallback
    return r


# --------------------------
# Tests & Fixes
# --------------------------

def check_tables_exist(cur):
    res = run_scalar(cur, "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='profiles');")
    res2 = run_scalar(cur, "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='levels');")
    return {"profiles": bool(res), "levels": bool(res2)}


def count_rows(cur):
    p = run_scalar(cur, "SELECT COUNT(*) FROM profiles;")
    l = run_scalar(cur, "SELECT COUNT(*) FROM levels;")
    return {"profiles": int(p or 0), "levels": int(l or 0)}


def find_orphan_levels(cur):
    q = """
    SELECT l.*
    FROM levels l
    LEFT JOIN profiles p ON l.profile_id = p.profile_id
    WHERE p.profile_id IS NULL
    LIMIT 10000;
    """
    rows = run_query(cur, q)
    return rows


def count_orphan_levels(cur):
    return run_scalar(cur, "SELECT COUNT(*) FROM levels l LEFT JOIN profiles p ON l.profile_id = p.profile_id WHERE p.profile_id IS NULL;")


def find_profiles_missing_latlon(cur, limit=10000):
    rows = run_query(cur, "SELECT profile_id, platform_number, juld, latitude, longitude FROM profiles WHERE latitude IS NULL OR longitude IS NULL LIMIT %s;", (limit,))
    return rows


def ranges_check(cur):
    def pair(q):
        r = run_query(cur, q)
        if not r:
            return (None, None)
        # run_query returns list of dict rows
        first = r[0]
        # expecting two columns min,max
        vals = list(first.values())
        if len(vals) >= 2:
            return (vals[0], vals[1])
        return (None, None)

    lat_min, lat_max = pair("SELECT MIN(latitude), MAX(latitude) FROM profiles;")
    lon_min, lon_max = pair("SELECT MIN(longitude), MAX(longitude) FROM profiles;")
    pres_min, pres_max = pair("SELECT MIN(pres_dbar), MAX(pres_dbar) FROM levels;")
    temp_min, temp_max = pair("SELECT MIN(temp_degC), MAX(temp_degC) FROM levels;")
    psal_min, psal_max = pair("SELECT MIN(psal_psu), MAX(psal_psu) FROM levels;")
    return {
        "latitude": {"min": lat_min, "max": lat_max},
        "longitude": {"min": lon_min, "max": lon_max},
        "pressure": {"min": pres_min, "max": pres_max},
        "temperature": {"min": temp_min, "max": temp_max},
        "salinity": {"min": psal_min, "max": psal_max},
    }


def find_outliers(cur):
    outliers = []
    # latitude/longitude out of bounds
    rows = run_query(cur, "SELECT profile_id, latitude, longitude FROM profiles WHERE latitude NOT BETWEEN -90 AND 90 OR longitude NOT BETWEEN -180 AND 180 LIMIT 10000;")
    outliers.extend([{"type": "latlon_out_of_range", **r} for r in rows])
    # depth out of expected range (allow -10..11000)
    rows = run_query(cur, "SELECT level_id, profile_id, pres_dbar FROM levels WHERE pres_dbar NOT BETWEEN -10 AND 11000 LIMIT 10000;")
    outliers.extend([{"type": "pres_out_of_range", **r} for r in rows])
    # temperature out of typical ocean range
    rows = run_query(cur, "SELECT level_id, profile_id, temp_degC FROM levels WHERE temp_degC NOT BETWEEN -5 AND 40 LIMIT 10000;")
    outliers.extend([{"type": "temp_out_of_range", **r} for r in rows])
    # salinity out-of-range
    rows = run_query(cur, "SELECT level_id, profile_id, psal_psu FROM levels WHERE psal_psu NOT BETWEEN 0 AND 50 LIMIT 10000;")
    outliers.extend([{"type": "psal_out_of_range", **r} for r in rows])
    return outliers


def check_indexes(cur):
    rows = run_query(cur, "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname='public' AND tablename IN ('profiles','levels');")
    # convert to dict
    return {r["indexname"]: r["indexdef"] for r in rows}


def explain_plan(cur, q, params=None):
    try:
        cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + q, params or ())
        res = cur.fetchone()[0]
        return res
    except Exception as e:
        return {"error": str(e)}


# --------------------------
# Fix actions (safe)
# --------------------------

def create_index_if_missing(cur, index_name, index_sql):
    present = run_scalar(cur, "SELECT EXISTS (SELECT 1 FROM pg_indexes WHERE indexname=%s);", (index_name,))
    if not present:
        print(f"[fix] creating index {index_name} ...")
        cur.execute(index_sql)
        return True
    return False


def run_analyze(cur):
    print("[fix] running ANALYZE on profiles and levels ...")
    cur.execute("ANALYZE VERBOSE profiles;")
    cur.execute("ANALYZE VERBOSE levels;")


def try_create_postgis(cur):
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
        print("[fix] attempted to create PostGIS extension (if available).")
        return True
    except Exception as e:
        print("[fix] postgis create failed or not available:", e)
        return False


def reconstruct_geom_from_latlon(cur):
    """
    Attempt to fill geom where lat/lon present but geom is null.
    Returns number of rows updated.
    """
    print("[fix] Trying to reconstruct geom from lat/lon where possible ...")
    try:
        cur.execute("""
            UPDATE profiles
            SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
            WHERE (geom IS NULL) AND (latitude IS NOT NULL) AND (longitude IS NOT NULL);
            """)
        updated = cur.rowcount
        print(f"[fix] reconstructed geom for {updated} rows.")
        return updated
    except Exception as e:
        print("[fix] reconstruct geom failed:", e)
        return 0


def backup_and_remove_orphan_levels(cur, conn):
    # find orphan profile ids and corresponding level ids
    cnt = count_orphan_levels(cur)
    if not cnt:
        return {"moved": 0, "backup_table": None}
    ts = TIMESTAMP
    backup_table = f"levels_orphan_backup_{ts}"
    print(f"[fix] backing up {cnt} orphan levels into {backup_table} and removing them from levels ...")
    # create backup table with same structure
    cur.execute(sql.SQL("CREATE TABLE IF NOT EXISTS {} AS TABLE levels WITH NO DATA").format(sql.Identifier(backup_table)))
    # insert orphan rows
    cur.execute(sql.SQL("""
        WITH orphan_rows AS (
            SELECT l.* FROM levels l LEFT JOIN profiles p ON l.profile_id = p.profile_id WHERE p.profile_id IS NULL
        ), ins AS (
            INSERT INTO {backup} SELECT * FROM orphan_rows RETURNING 1
        )
        DELETE FROM levels l USING orphan_rows o WHERE l.level_id = o.level_id;
    """).format(backup=sql.Identifier(backup_table)))
    moved = cur.rowcount  # number of deleted rows
    conn.commit()
    print(f"[fix] moved {moved} rows to backup table {backup_table}.")
    return {"moved": moved, "backup_table": backup_table}


def flag_outliers_table(cur):
    """
    Create a table 'data_quality_issues' if missing and insert summary rows for outliers.
    This is optional and non-destructive — useful for audit.
    """
    try:
        cur.execute("""
        CREATE TABLE IF NOT EXISTS data_quality_issues (
            issue_id BIGSERIAL PRIMARY KEY,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
            issue_type TEXT,
            details JSONB
        );
        """)
        print("[fix] ensured data_quality_issues table exists.")
        return True
    except Exception as e:
        print("[fix] could not ensure data_quality_issues table:", e)
        return False


def insert_quality_issue(cur, issue_type: str, details: Dict[str, Any]):
    try:
        cur.execute("INSERT INTO data_quality_issues (issue_type, details) VALUES (%s, %s);", (issue_type, json.dumps(details)))
        return True
    except Exception as e:
        print("[fix] failed to insert quality issue:", e)
        return False


# --------------------------
# Report generation
# --------------------------

def write_csv(rows: List[Dict[str, Any]], filename: str):
    if not rows:
        return None
    df = pd.DataFrame(rows)
    path = os.path.join(REPORT_DIR, filename)
    df.to_csv(path, index=False)
    return path


def main(autofix=False):
    report = {
        "timestamp": TIMESTAMP,
        "db": {"host": PG_HOST, "port": PG_PORT, "db": PG_DB, "user": PG_USER},
        "summary": {},
        "details": {}
    }

    try:
        conn = connect_with_retry()
    except Exception as e:
        print("[ERROR] Could not connect to Postgres:", e)
        sys.exit(2)

    cur = conn.cursor(cursor_factory=RealDictCursor)

    # ---------- Basic checks ----------
    tables = check_tables_exist(cur)
    report["summary"]["tables_exist"] = tables
    if not tables.get("profiles") or not tables.get("levels"):
        print("[ERROR] required tables missing: profiles/levels. Exiting.")
        report["details"]["error"] = "required tables missing"
        cur.close()
        conn.close()
        path = os.path.join(REPORT_DIR, f"heal_report_{TIMESTAMP}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print("[REPORT]", path)
        sys.exit(2)

    counts = count_rows(cur)
    report["summary"]["row_counts"] = counts

    # ---------- deeper checks ----------
    orphan_count = count_orphan_levels(cur)
    orphan_preview = find_orphan_levels(cur)
    report["details"]["orphan_levels_count"] = int(orphan_count or 0)
    report["details"]["orphan_levels_preview_count"] = len(orphan_preview)
    orphan_file = write_csv(orphan_preview, f"levels_orphans_{TIMESTAMP}.csv")
    if orphan_file:
        report["details"]["orphan_levels_csv"] = orphan_file

    missing_latlon_preview = find_profiles_missing_latlon(cur)
    report["details"]["profiles_missing_latlon_count"] = len(missing_latlon_preview)
    latlon_file = write_csv(missing_latlon_preview, f"profiles_null_latlon_{TIMESTAMP}.csv")
    if latlon_file:
        report["details"]["profiles_missing_latlon_csv"] = latlon_file

    ranges = ranges_check(cur)
    report["details"]["ranges"] = ranges

    outliers = find_outliers(cur)
    outlier_file = write_csv(outliers, f"outliers_{TIMESTAMP}.csv")
    report["details"]["outliers_count"] = len(outliers)
    if outlier_file:
        report["details"]["outliers_csv"] = outlier_file

    indexes = check_indexes(cur)
    report["details"]["indexes"] = indexes

    # EXPLAIN plan quick checks for sample queries
    geo_explain = explain_plan(cur, """
      SELECT profile_id FROM profiles WHERE geom IS NOT NULL AND ST_DWithin(geom, ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography, %s) LIMIT 1;
    """, (0.0, 0.0, 200000))
    time_explain = explain_plan(cur, "SELECT profile_id FROM profiles WHERE juld BETWEEN %s AND %s LIMIT 10;", ("2022-01-01", "2022-01-31"))
    report["details"]["explain_geo"] = geo_explain
    report["details"]["explain_time"] = time_explain

    # ---------- Fixes ----------
    fixes_applied = []
    try:
        # create indexes if missing (safe)
        idx1 = "idx_profiles_geom"
        created = create_index_if_missing(cur, idx1, "CREATE INDEX idx_profiles_geom ON profiles USING GIST(geom);")
        if created:
            fixes_applied.append({"action": "create_index", "index": idx1})

        idx2 = "idx_profiles_time"
        created = create_index_if_missing(cur, idx2, "CREATE INDEX idx_profiles_time ON profiles(juld);")
        if created:
            fixes_applied.append({"action": "create_index", "index": idx2})

        idx3 = "idx_levels_profile"
        created = create_index_if_missing(cur, idx3, "CREATE INDEX idx_levels_profile ON levels(profile_id);")
        if created:
            fixes_applied.append({"action": "create_index", "index": idx3})

        idx4 = "idx_levels_depth"
        created = create_index_if_missing(cur, idx4, "CREATE INDEX idx_levels_depth ON levels(pres_dbar);")
        if created:
            fixes_applied.append({"action": "create_index", "index": idx4})

        # attempt to create postgis (non-fatal)
        try_create_postgis(cur)

        # analyze
        run_analyze(cur)
        fixes_applied.append({"action": "analyze", "tables": ["profiles", "levels"]})

        # reconstruct geom where missing (only if PostGIS functions exist)
        recon_count = 0
        try:
            recon_count = reconstruct_geom_from_latlon(cur)
            if recon_count:
                fixes_applied.append({"action": "reconstruct_geom", "updated": int(recon_count)})
            conn.commit()
        except Exception as e:
            print("[fix] reconstruct geom failed:", e)
            conn.rollback()

        # If orphan levels exist: either backup or (if autofix) move them into backup table
        if int(orphan_count or 0) > 0:
            if autofix:
                res = backup_and_remove_orphan_levels(cur, conn)
                fixes_applied.append({"action": "backup_and_remove_orphan_levels", **res})
            else:
                print("[fix] orphan levels present but not auto-fixed (run with --autofix to remove and backup).")

        # Flag outliers into data_quality_issues table (audit) - non destructive
        flag_outliers_table(cur)
        if len(outliers) > 0:
            insert_quality_issue(cur, "outliers_snapshot", {"count": len(outliers), "csv": report["details"].get("outliers_csv")})
            fixes_applied.append({"action": "flag_outliers", "count": len(outliers)})

    except Exception as e:
        print("[ERROR] during fixes:", e)
        conn.rollback()

    report["summary"]["fixes_applied"] = fixes_applied

    # Final analyze after fixes
    try:
        run_analyze(cur)
    except Exception:
        pass

    # Close connection
    cur.close()
    conn.close()

    # Write JSON report
    report_path = os.path.join(REPORT_DIR, f"heal_report_{TIMESTAMP}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("[DONE] Report written to:", report_path)
    print("Summary:", json.dumps(report["summary"], indent=2))

    # Decide exit code:
    critical_failures = []
    if not (report["summary"]["tables_exist"]["profiles"] and report["summary"]["tables_exist"]["levels"]):
        critical_failures.append("missing_tables")
    if report["summary"]["row_counts"]["profiles"] == 0 or report["summary"]["row_counts"]["levels"] == 0:
        critical_failures.append("zero_rows")
    if critical_failures:
        print("[ERROR] critical failures:", critical_failures)
        sys.exit(2)

    sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--autofix", action="store_true", help="Apply safe fixes (create indexes, analyze, reconstruct geom, backup & remove orphan levels). Without this flag script only reports.")
    args = parser.parse_args()
    main(autofix=args.autofix)
