#!/usr/bin/env python3
"""
Extensive DB test for ARGO schema (profiles + levels).

Saves you time by running a battery of checks:
- existence of tables
- row counts
- foreign-key integrity
- nulls in important fields
- value ranges (lat/lon/depth/temp/salinity)
- index usage (via EXPLAIN ANALYZE)
- sample queries and simple aggregations

Exit codes:
 0 = all critical checks passed
 1 = only warnings
 2 = at least one critical failure
"""

import os
import sys
import time
from datetime import datetime
from typing import Tuple, Dict, Any, List

import psycopg2
from psycopg2 import OperationalError
from dotenv import load_dotenv

load_dotenv()

# --- Configurable parameters / thresholds ---
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", 5432))
PG_DB = os.getenv("POSTGRES_DB", "agro")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

# thresholds for value range sanity checks (these are lenient)
LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0
PRES_MIN, PRES_MAX = -10.0, 11000.0     # in dbar - allow extremes for safety
TEMP_MIN, TEMP_MAX = -5.0, 40.0         # degC
PSAL_MIN, PSAL_MAX = 0.0, 50.0          # PSU

MAX_CONNECT_RETRIES = int(os.getenv("MAX_CONNECT_RETRIES", "8"))
RETRY_SLEEP_SECONDS = float(os.getenv("RETRY_SLEEP_SECONDS", "2.0"))

# Mark test severity: 'critical' or 'warning'
TestResult = Dict[str, Any]


# ---- DB helpers ----
def connect_with_retry() -> psycopg2.extensions.connection:
    hosts_try = [PG_HOST]
    # Add fallback options commonly used
    if "db" not in hosts_try:
        hosts_try.append("db")
    if "localhost" not in hosts_try:
        hosts_try.append("localhost")
    if "127.0.0.1" not in hosts_try:
        hosts_try.append("127.0.0.1")

    last_exc = None
    for attempt in range(1, MAX_CONNECT_RETRIES + 1):
        for host in hosts_try:
            try:
                print(f"[connect] attempt {attempt} -> trying host='{host}' db='{PG_DB}' user='{PG_USER}'")
                conn = psycopg2.connect(
                    host=host,
                    port=PG_PORT,
                    dbname=PG_DB,
                    user=PG_USER,
                    password=PG_PASS,
                )
                conn.autocommit = False
                print(f"[connect] connected to {host}")
                return conn
            except Exception as e:
                last_exc = e
                print(f"[connect] host='{host}' failed: {e}")
        sleep = RETRY_SLEEP_SECONDS * attempt
        print(f"[connect] waiting {sleep:.1f}s before next retry...")
        time.sleep(sleep)
    raise last_exc


def run_query(cur, sql: str, params: tuple = None) -> List[tuple]:
    cur.execute(sql, params or ())
    return cur.fetchall()


def run_scalar(cur, sql: str, params: tuple = None):
    cur.execute(sql, params or ())
    row = cur.fetchone()
    return row[0] if row else None


def explain_analyze_text(cur, sql: str, params: tuple = None) -> str:
    cur.execute("EXPLAIN (ANALYZE, VERBOSE, BUFFERS, FORMAT TEXT) " + sql, params or ())
    rows = cur.fetchall()
    return "\n".join(r[0] for r in rows)


# ---- individual tests ----
def test_table_exists(cur) -> TestResult:
    res = run_scalar(cur, "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name = %s)", ("profiles",))
    res2 = run_scalar(cur, "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name = %s)", ("levels",))
    ok = bool(res and res2)
    return {
        "name": "tables_exist",
        "severity": "critical",
        "ok": ok,
        "details": {"profiles_exists": bool(res), "levels_exists": bool(res2)},
        "message": "Both 'profiles' and 'levels' tables must exist."
    }


def test_row_counts(cur) -> TestResult:
    p = run_scalar(cur, "SELECT COUNT(*) FROM profiles;")
    l = run_scalar(cur, "SELECT COUNT(*) FROM levels;")
    ok = (p is not None and p > 0) and (l is not None and l > 0)
    return {
        "name": "row_counts",
        "severity": "critical",
        "ok": ok,
        "details": {"profiles": p, "levels": l},
        "message": "Expect >0 profiles and >0 levels."
    }


def test_fk_integrity(cur) -> TestResult:
    # levels that have no matching profile
    missing = run_scalar(cur,
                         "SELECT COUNT(*) FROM levels l LEFT JOIN profiles p ON l.profile_id = p.profile_id WHERE p.profile_id IS NULL;")
    ok = (missing == 0)
    return {
        "name": "fk_integrity",
        "severity": "critical",
        "ok": ok,
        "details": {"orphan_levels": missing},
        "message": "No level should reference a missing profile."
    }


def test_null_critical(cur) -> TestResult:
    null_profiles = run_scalar(cur, "SELECT COUNT(*) FROM profiles WHERE latitude IS NULL OR longitude IS NULL;")
    null_levels = run_scalar(cur, "SELECT COUNT(*) FROM levels WHERE temp_degC IS NULL AND psal_psu IS NULL;")
    # warn if many nulls, critical if all rows are missing
    ok = not (null_profiles == run_scalar(cur, "SELECT COUNT(*) FROM profiles;") or null_levels == run_scalar(cur, "SELECT COUNT(*) FROM levels;"))
    return {
        "name": "null_critical",
        "severity": "warning",
        "ok": ok,
        "details": {"null_profiles_latlon": null_profiles, "null_levels_both_missing": null_levels},
        "message": "Check critical nulls (latitude/longitude and measurements)."
    }


def test_ranges(cur) -> TestResult:
    # fetch min/max pairs using run_query (returns list of rows)
    try:
        row = run_query(cur, "SELECT MIN(latitude), MAX(latitude) FROM profiles;")
        lat_min, lat_max = row[0] if row else (None, None)

        row = run_query(cur, "SELECT MIN(longitude), MAX(longitude) FROM profiles;")
        lon_min, lon_max = row[0] if row else (None, None)

        row = run_query(cur, "SELECT MIN(pres_dbar), MAX(pres_dbar) FROM levels;")
        pres_min, pres_max = row[0] if row else (None, None)

        row = run_query(cur, "SELECT MIN(temp_degC), MAX(temp_degC) FROM levels;")
        temp_min, temp_max = row[0] if row else (None, None)

        row = run_query(cur, "SELECT MIN(psal_psu), MAX(psal_psu) FROM levels;")
        psal_min, psal_max = row[0] if row else (None, None)
    except Exception as e:
        return {
            "name": "value_ranges",
            "severity": "warning",
            "ok": False,
            "details": {"error": str(e)},
            "message": "Failed to compute min/max ranges."
        }

    issues = []
    if lat_min is None or lat_max is None:
        issues.append("latitude missing")
    else:
        if lat_min < LAT_MIN - 0.1 or lat_max > LAT_MAX + 0.1:
            issues.append(f"latitude out-of-range ({lat_min},{lat_max})")
    if lon_min is None or lon_max is None:
        issues.append("longitude missing")
    else:
        if lon_min < LON_MIN - 0.1 or lon_max > LON_MAX + 0.1:
            issues.append(f"longitude out-of-range ({lon_min},{lon_max})")
    if pres_min is not None and (pres_min < PRES_MIN - 1 or pres_max > PRES_MAX + 1):
        issues.append(f"pressure out-of-range ({pres_min},{pres_max})")
    if temp_min is not None and (temp_min < TEMP_MIN - 1 or temp_max > TEMP_MAX + 1):
        issues.append(f"temperature out-of-range ({temp_min},{temp_max})")
    if psal_min is not None and (psal_min < PSAL_MIN - 1 or psal_max > PSAL_MAX + 1):
        issues.append(f"salinity out-of-range ({psal_min},{psal_max})")

    ok = len(issues) == 0
    return {
        "name": "value_ranges",
        "severity": "warning",
        "ok": ok,
        "details": {"latitude": (lat_min, lat_max), "longitude": (lon_min, lon_max),
                    "pressure": (pres_min, pres_max), "temp": (temp_min, temp_max), "psal": (psal_min, psal_max)},
        "message": "Sanity check of min/max ranges.",
        "issues": issues
    }


def test_index_usage_geo(cur) -> TestResult:
    # small envelope roughly around equator (lon/lat)
    sql_q = """
      SELECT profile_id FROM profiles
      WHERE geom IS NOT NULL AND ST_Intersects(
        geom, ST_MakeEnvelope(-10, -5, 10, 5, 4326)
      )
      LIMIT 100;
    """
    try:
        plan = explain_analyze_text(cur, sql_q)
        used_index = ("Index Scan" in plan) or ("Bitmap Index Scan" in plan) or ("Bitmap Index" in plan)
        return {
            "name": "index_usage_geo",
            "severity": "warning",
            "ok": used_index,
            "details": {"plan": plan.splitlines()[:8]},
            "message": "Check if spatial (geom) index is used for spatial query (GIST)."
        }
    except Exception as e:
        return {
            "name": "index_usage_geo",
            "severity": "warning",
            "ok": False,
            "details": {"error": str(e)},
            "message": "Could not run EXPLAIN ANALYZE for geo index usage."
        }


def test_index_usage_time(cur) -> TestResult:
    q = "SELECT profile_id FROM profiles WHERE juld BETWEEN %s AND %s LIMIT 100;"
    start = "2022-01-01"
    end = "2022-01-31"
    try:
        plan = explain_analyze_text(cur, q, (start, end))
        used_index = ("Index Scan" in plan) or ("Bitmap Index Scan" in plan) or ("Index Cond" in plan)
        return {
            "name": "index_usage_time",
            "severity": "warning",
            "ok": used_index,
            "details": {"plan": plan.splitlines()[:8]},
            "message": "Check whether time index is used."
        }
    except Exception as e:
        return {
            "name": "index_usage_time",
            "severity": "warning",
            "ok": False,
            "details": {"error": str(e)},
            "message": "Could not run EXPLAIN ANALYZE for time index usage."
        }


def test_sample_analytics(cur) -> TestResult:
    # Average temperature near 1000 dbar (sane numeric result)
    try:
        avg_temp = run_scalar(cur, "SELECT AVG(temp_degC) FROM levels WHERE pres_dbar BETWEEN 995 AND 1005;")
        ok = avg_temp is not None
        return {
            "name": "sample_analytics_avg_temp_1000dbar",
            "severity": "warning",
            "ok": ok,
            "details": {"avg_temp_1000dbar": avg_temp},
            "message": "Average temperature around 1000 dbar computed."
        }
    except Exception as e:
        return {
            "name": "sample_analytics_avg_temp_1000dbar",
            "severity": "warning",
            "ok": False,
            "details": {"error": str(e)},
            "message": "Failed running sample analytics query."
        }


def test_sample_profile_query(cur) -> TestResult:
    try:
        sample = run_query(cur, "SELECT profile_id, platform_number, juld, latitude, longitude FROM profiles LIMIT 5;")
        ok = len(sample) > 0
        return {
            "name": "sample_profiles",
            "severity": "critical",
            "ok": ok,
            "details": {"sample_rows": sample},
            "message": "Sample profiles query should return rows."
        }
    except Exception as e:
        return {
            "name": "sample_profiles",
            "severity": "critical",
            "ok": False,
            "details": {"error": str(e)},
            "message": "Failed sample profiles query."
        }


# ---- runner & reporting ----
def run_all_tests(cur) -> List[TestResult]:
    tests = [
        test_table_exists,
        test_row_counts,
        test_fk_integrity,
        test_sample_profile_query,
        test_null_critical,
        test_ranges,
        test_index_usage_geo,
        test_index_usage_time,
        test_sample_analytics,
    ]
    results = []
    for t in tests:
        try:
            res = t(cur)
            results.append(res)
            status = "OK" if res["ok"] else "FAIL"
            print(f"[test] {res['name']:35s} | {status} | severity={res.get('severity')}")
        except Exception as e:
            # unexpected crash of a test
            results.append({
                "name": getattr(t, "__name__", str(t)),
                "severity": "warning",
                "ok": False,
                "details": {"error": str(e)},
                "message": "Test function crashed."
            })
            print(f"[test] {t.__name__:35s} | CRASH | error={e}")
    return results


def summarize(results: List[TestResult]) -> int:
    critical_failures = [r for r in results if (r["severity"] == "critical" and not r["ok"])]
    warning_failures = [r for r in results if (r["severity"] == "warning" and not r["ok"])]
    print("\n\n===== SUMMARY =====")
    print(f"Total tests: {len(results)}")
    print(f"Critical failures: {len(critical_failures)}")
    print(f"Warning failures: {len(warning_failures)}")

    if critical_failures:
        print("\n-- Critical failures detail:")
        for r in critical_failures:
            print(f"* {r['name']}: {r.get('message')}")
            if r.get("details"):
                print("  details:", r["details"])

    if warning_failures:
        print("\n-- Warnings detail:")
        for r in warning_failures:
            print(f"* {r['name']}: {r.get('message')}")
            if r.get("details"):
                # print a compact summary
                d = r["details"]
                short = {k: d[k] for k in list(d)[:3]}
                print("  sample details:", short)

    if not critical_failures and not warning_failures:
        print("\nAll tests passed ✅")
        return 0
    if critical_failures:
        return 2
    return 1


def main():
    print("Starting extensive DB tests:", datetime.utcnow().isoformat())
    try:
        conn = connect_with_retry()
    except OperationalError as e:
        print("[ERROR] Could not connect to Postgres:", e)
        sys.exit(2)
    except Exception as e:
        print("[ERROR] Unexpected error connecting:", e)
        sys.exit(2)

    cur = conn.cursor()
    try:
        results = run_all_tests(cur)
        rc = summarize(results)
    finally:
        try:
            cur.close()
            conn.close()
        except Exception:
            pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
