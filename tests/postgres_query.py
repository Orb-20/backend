#!/usr/bin/env python3
"""
scripts/db_data_insights.py

Inspect ARGO Postgres DB (profiles + levels). Produces a JSON report and CSV exports.

Usage:
    python scripts/db_data_insights.py [--sample-size N] [--outdir reports] [--no-csv]

Outputs:
    - JSON summary report
    - CSVs with sample / detail datasets
"""
import os
import sys
import json
import time
import argparse
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# Config
# -------------------------
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", 5432))
PG_DB = os.getenv("POSTGRES_DB", "agro")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

MAX_CONNECT_RETRIES = int(os.getenv("MAX_CONNECT_RETRIES", 8))
RETRY_SLEEP_SEC = float(os.getenv("RETRY_SLEEP_SECONDS", 2.0))

TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# -------------------------
# DB helpers
# -------------------------
def connect_with_retry(hosts=("localhost", "db", "127.0.0.1")):
    last_exc = None
    for attempt in range(1, MAX_CONNECT_RETRIES + 1):
        for host in hosts:
            try:
                print(f"[connect] try host={host} attempt={attempt}")
                conn = psycopg2.connect(host=host, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASS)
                conn.autocommit = False
                print(f"[connect] connected to {host}")
                return conn
            except Exception as e:
                last_exc = e
                print(f"[connect] host={host} failed: {e}")
        sleep = RETRY_SLEEP_SEC * attempt
        print(f"[connect] sleeping {sleep:.1f}s before next retry")
        time.sleep(sleep)
    raise last_exc


def run_query(cur, sql, params=None):
    cur.execute(sql, params or ())
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()
    return [dict(zip(cols, r)) if not isinstance(r, dict) else r for r in rows]


def run_scalar(cur, sql, params=None):
    cur.execute(sql, params or ())
    r = cur.fetchone()
    if r is None:
        return None
    if isinstance(r, dict):
        vals = list(r.values())
        return vals[0] if vals else None
    return r[0] if len(r) >= 1 else None


# -------------------------
# Analysis functions
# -------------------------
def get_table_columns(cur, table_name: str) -> List[Dict[str, Any]]:
    sql = """
    SELECT column_name, data_type
    FROM information_schema.columns
    WHERE table_schema='public' AND table_name=%s
    ORDER BY ordinal_position;
    """
    return run_query(cur, sql, (table_name,))


def quick_counts(cur):
    profiles = run_scalar(cur, "SELECT COUNT(*) FROM profiles;")
    levels = run_scalar(cur, "SELECT COUNT(*) FROM levels;")
    unique_profiles = run_scalar(cur, "SELECT COUNT(DISTINCT profile_id) FROM levels;")
    unique_floats = run_scalar(cur, "SELECT COUNT(DISTINCT platform_number) FROM profiles;")
    return {"profiles_rows": int(profiles or 0), "levels_rows": int(levels or 0),
            "unique_profiles_in_levels": int(unique_profiles or 0),
            "unique_platforms": int(unique_floats or 0)}


def temporal_coverage(cur):
    # min/max juld and monthly counts
    min_juld = run_scalar(cur, "SELECT MIN(juld) FROM profiles;")
    max_juld = run_scalar(cur, "SELECT MAX(juld) FROM profiles;")
    monthly = run_query(cur, "SELECT date_trunc('month', juld) AS month, COUNT(*) AS n_profiles FROM profiles GROUP BY month ORDER BY month;")
    # materialize into simple list
    monthly_simple = [{"month": r["month"].isoformat() if r["month"] else None, "count": int(r["n_profiles"])} for r in monthly]
    return {"min_juld": str(min_juld) if min_juld else None, "max_juld": str(max_juld) if max_juld else None, "monthly_counts": monthly_simple}


def spatial_coverage(cur):
    # bounding box & approximate grid counts (5° grid)
    bbox = run_query(cur, "SELECT MIN(latitude) AS lat_min, MAX(latitude) AS lat_max, MIN(longitude) AS lon_min, MAX(longitude) AS lon_max FROM profiles;")
    bbox = bbox[0] if bbox else {}
    # grid counts (5 degree bins)
    grid_sql = """
    SELECT floor(latitude/5)*5 AS lat_bin, floor(longitude/5)*5 AS lon_bin, COUNT(*) AS n
    FROM profiles
    WHERE latitude IS NOT NULL AND longitude IS NOT NULL
    GROUP BY lat_bin, lon_bin
    ORDER BY n DESC
    LIMIT 200;
    """
    grid = run_query(cur, grid_sql)
    grid_simple = [{"lat_bin": r["lat_bin"], "lon_bin": r["lon_bin"], "count": int(r["n"])} for r in grid]
    return {"bbox": bbox, "grid_top": grid_simple}


def depth_coverage(cur):
    # min/max and percentiles using SQL percentile_cont
    try:
        percentiles = run_query(cur, "SELECT percentile_cont(array[0.01,0.05,0.25,0.5,0.75,0.95,0.99]) WITHIN GROUP (ORDER BY pres_dbar) AS pvals FROM levels;")
        pvals = percentiles[0]["pvals"] if percentiles and "pvals" in percentiles[0] else None
        # pvals may be a list; if None fallback to simple min/max
        if pvals:
            pmap = {"p01": pvals[0], "p05": pvals[1], "p25": pvals[2], "p50": pvals[3], "p75": pvals[4], "p95": pvals[5], "p99": pvals[6]}
        else:
            mn = run_scalar(cur, "SELECT MIN(pres_dbar) FROM levels;")
            mx = run_scalar(cur, "SELECT MAX(pres_dbar) FROM levels;")
            pmap = {"min": mn, "max": mx}
    except Exception:
        mn = run_scalar(cur, "SELECT MIN(pres_dbar) FROM levels;")
        mx = run_scalar(cur, "SELECT MAX(pres_dbar) FROM levels;")
        pmap = {"min": mn, "max": mx}
    return pmap


def variable_completeness(cur, levels_cols: List[str]):
    # For each candidate measurement column compute non-null count and percentage
    total = run_scalar(cur, "SELECT COUNT(*) FROM levels;") or 0
    results = []
    for c in levels_cols:
        if c in ("level_id", "profile_id", "level_index"):
            continue
        sql = f"SELECT COUNT(*) AS notnull FROM levels WHERE {c} IS NOT NULL;"
        try:
            nn = run_scalar(cur, sql)
            nn = int(nn or 0)
            pct = (nn / total * 100) if total else None
            results.append({"column": c, "notnull": nn, "percent": round(pct, 3) if pct is not None else None})
        except Exception:
            # column may not exist or be typed differently
            continue
    return results


def qc_flag_distribution(cur, levels_cols: List[str]):
    # find columns that look like qc flags (end with _qc)
    qc_cols = [c for c in levels_cols if c.lower().endswith("_qc")]
    dist = {}
    for c in qc_cols:
        sql = f"SELECT {c} AS flag, COUNT(*) as n FROM levels GROUP BY {c} ORDER BY n DESC LIMIT 50;"
        try:
            rows = run_query(cur, sql)
            dist[c] = [{"flag": r["flag"], "count": int(r["n"])} for r in rows]
        except Exception:
            dist[c] = {"error": "could not aggregate"}
    return dist


def ts_correlation(cur):
    # correlation between temp and salinity using SQL corr()
    try:
        corr = run_scalar(cur, "SELECT corr(temp_degC, psal_psu) FROM levels WHERE temp_degC IS NOT NULL AND psal_psu IS NOT NULL;")
    except Exception:
        corr = None
    return {"temp_salin_corr": float(corr) if corr is not None else None}


def surface_stats(cur):
    # surface defined as pres_dbar <= 10
    try:
        s = run_query(cur, """
            SELECT date_trunc('month', p.juld)::date AS month,
                   AVG(l.temp_degC) AS avg_temp, AVG(l.psal_psu) AS avg_salinity,
                   COUNT(*) AS n_samples
            FROM profiles p JOIN levels l ON p.profile_id = l.profile_id
            WHERE l.pres_dbar <= 10 AND l.temp_degC IS NOT NULL
            GROUP BY month
            ORDER BY month;
        """)
        return [{"month": r["month"].isoformat(), "avg_temp": float(r["avg_temp"]) if r["avg_temp"] is not None else None,
                 "avg_sal": float(r["avg_salinity"]) if r["avg_salinity"] is not None else None,
                 "n": int(r["n"])} for r in s]
    except Exception:
        return []


def top_floats(cur, limit=20):
    try:
        rows = run_query(cur, "SELECT platform_number, COUNT(*) AS n_profiles FROM profiles GROUP BY platform_number ORDER BY n_profiles DESC LIMIT %s;", (limit,))
        return [{"platform_number": r["platform_number"], "n_profiles": int(r["n_profiles"])} for r in rows]
    except Exception:
        return []


def profile_depth_distribution(cur, limit=10):
    try:
        rows = run_query(cur, "SELECT profile_id, MAX(pres_dbar) AS max_depth, MIN(pres_dbar) AS min_depth FROM levels GROUP BY profile_id ORDER BY max_depth DESC LIMIT %s;", (limit,))
        return [{"profile_id": r["profile_id"], "max_depth": r["max_depth"], "min_depth": r["min_depth"]} for r in rows]
    except Exception:
        return []


def ts_sample_and_stats(cur, sample_size=20000):
    # sample T-S pairs for plotting: use TABLESAMPLE if available or random ordering
    # We'll sample by selecting rows where both temp & salinity not null and random order
    try:
        q = f"""
        SELECT profile_id, pres_dbar, temp_degC, psal_psu
        FROM levels
        WHERE temp_degC IS NOT NULL AND psal_psu IS NOT NULL
        ORDER BY random()
        LIMIT {int(sample_size)};
        """
        rows = run_query(cur, q)
        return rows
    except Exception:
        return []


def outlier_detection(cur):
    outlier_summary = []
    # define simple physical bounds
    checks = [
        ("latitude_out_of_bounds", "SELECT profile_id, latitude, longitude FROM profiles WHERE latitude NOT BETWEEN -90 AND 90 OR longitude NOT BETWEEN -180 AND 180 LIMIT 10000;"),
        ("pressure_out_of_bounds", "SELECT level_id, profile_id, pres_dbar FROM levels WHERE pres_dbar NOT BETWEEN -10 AND 11000 LIMIT 10000;"),
        ("temp_out_of_bounds", "SELECT level_id, profile_id, temp_degC FROM levels WHERE temp_degC NOT BETWEEN -5 AND 40 LIMIT 10000;"),
        ("salinity_out_of_bounds", "SELECT level_id, profile_id, psal_psu FROM levels WHERE psal_psu NOT BETWEEN 0 AND 50 LIMIT 10000;"),
    ]
    for key, q in checks:
        try:
            rows = run_query(cur, q)
            outlier_summary.append({"type": key, "count_sample": len(rows), "sample_rows": rows[:50]})
        except Exception as e:
            outlier_summary.append({"type": key, "error": str(e)})
    return outlier_summary


def explain_index_usage(cur):
    # quick EXPLAINs useful to check whether indexes likely used
    geo_explain = None
    time_explain = None
    try:
        geo_explain = run_query(cur, "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT profile_id FROM profiles WHERE geom IS NOT NULL AND ST_DWithin(geom, ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography, %s) LIMIT 1;", (0.0, 0.0, 200000))
    except Exception as e:
        geo_explain = {"error": str(e)}
    try:
        time_explain = run_query(cur, "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT profile_id FROM profiles WHERE juld BETWEEN %s AND %s LIMIT 100;", ("2022-01-01", "2022-01-31"))
    except Exception as e:
        time_explain = {"error": str(e)}
    return {"geo_explain": geo_explain, "time_explain": time_explain}


# -------------------------
# Runner & Report write
# -------------------------
def main(argv):
    p = argparse.ArgumentParser(description="DB insights for ARGO Postgres")
    p.add_argument("--sample-size", type=int, default=20000, help="How many T-S samples to export")
    p.add_argument("--outdir", type=str, default="reports", help="Output directory for report and CSVs")
    p.add_argument("--no-csv", action="store_true", help="Do not write CSV files, only JSON report")
    args = p.parse_args(argv)

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    json_report_path = os.path.join(outdir, f"insights_{TIMESTAMP}.json")

    conn = connect_with_retry()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    report: Dict[str, Any] = {"timestamp": TIMESTAMP, "db": {"host": PG_HOST, "port": PG_PORT, "db": PG_DB}, "inventory": {}, "results": {}}
    try:
        print("[step] fetching table columns")
        profiles_cols = get_table_columns(cur, "profiles")
        levels_cols = get_table_columns(cur, "levels")
        report["inventory"]["profiles_columns"] = profiles_cols
        report["inventory"]["levels_columns"] = levels_cols

        print("[step] quick counts")
        report["results"]["counts"] = quick_counts(cur)

        print("[step] temporal coverage")
        report["results"]["temporal"] = temporal_coverage(cur)

        print("[step] spatial coverage")
        report["results"]["spatial"] = spatial_coverage(cur)

        print("[step] depth coverage")
        report["results"]["depth"] = depth_coverage(cur)

        # variable completeness
        levels_colnames = [c["column_name"] for c in levels_cols]
        print("[step] variable completeness")
        vc = variable_completeness(cur, levels_colnames)
        report["results"]["variable_completeness"] = vc

        print("[step] QC flag distribution")
        report["results"]["qc_flag_distribution"] = qc_flag_distribution(cur, levels_colnames)

        print("[step] T-S correlation")
        report["results"]["ts_correlation"] = ts_correlation(cur)

        print("[step] surface monthly stats")
        report["results"]["surface_monthly"] = surface_stats(cur)

        print("[step] top floats")
        report["results"]["top_floats"] = top_floats(cur)

        print("[step] profile depth distribution (top)")
        report["results"]["profile_depths_top"] = profile_depth_distribution(cur, limit=20)

        print("[step] ts sample")
        ts_sample = ts_sample_and_stats(cur, sample_size=args.sample_size)
        report["results"]["ts_sample_count"] = len(ts_sample)

        print("[step] outlier detection")
        outliers = outlier_detection(cur)
        report["results"]["outliers"] = {o["type"] if "type" in o else f"err_{i}": o for i, o in enumerate(outliers)}

        print("[step] explain index usage")
        report["results"]["explain"] = explain_index_usage(cur)

        # write CSVs if requested
        if not args.no_csv:
            # profiles inventory CSV
            pd.DataFrame(profiles_cols).to_csv(os.path.join(outdir, f"profiles_inventory_{TIMESTAMP}.csv"), index=False)

            # variable completeness
            pd.DataFrame(vc).to_csv(os.path.join(outdir, f"levels_variable_completeness_{TIMESTAMP}.csv"), index=False)

            # surface monthly stats
            pd.DataFrame(report["results"]["surface_monthly"]).to_csv(os.path.join(outdir, f"surface_monthly_stats_{TIMESTAMP}.csv"), index=False)

            # ts sample
            if ts_sample:
                pd.DataFrame(ts_sample).to_csv(os.path.join(outdir, f"ts_sample_{TIMESTAMP}.csv"), index=False)

            # outliers: flatten and write one CSV with type column
            flattened = []
            for o in outliers:
                if "sample_rows" in o and o["sample_rows"]:
                    for r in o["sample_rows"]:
                        row = {"issue_type": o["type"]}
                        row.update(r)
                        flattened.append(row)
            if flattened:
                pd.DataFrame(flattened).to_csv(os.path.join(outdir, f"outliers_{TIMESTAMP}.csv"), index=False)

            # top floats
            pd.DataFrame(report["results"]["top_floats"]).to_csv(os.path.join(outdir, f"top_floats_{TIMESTAMP}.csv"), index=False)

        # finalize report
        with open(json_report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, default=str, indent=2)

        print("[done] report written to", json_report_path)
        print("Summary:")
        print(json.dumps({
            "counts": report["results"]["counts"],
            "temporal": {"min": report["results"]["temporal"]["min_juld"], "max": report["results"]["temporal"]["max_juld"]},
            "spatial_bbox": report["results"]["spatial"]["bbox"],
            "depth": report["results"]["depth"],
            "ts_sample_count": report["results"]["ts_sample_count"]
        }, default=str, indent=2))
    finally:
        try:
            cur.close()
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
