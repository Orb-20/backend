#!/usr/bin/env python3
"""
test_floatchat.py

Purpose
-------
A comprehensive, defensive test harness to validate your `floatchat` Chroma
collection and its usefulness for the pipeline (NL -> schema/context retrieval -> SQL).

What it does
------------
- Lists collections and counts
- Runs a suite of "golden" semantic queries against the target collection
- Evaluates whether expected schema tokens (e.g., psal, juld, latitude) are retrieved
- Attempts a simple SQL-generation heuristic from retrieved schema docs
- Optionally validates the generated SQL against Postgres (if connection info present)
- Reports a clear pass/fail summary and saves a JSON report if desired

Usage
-----
1) Ensure dependencies: pip install chromadb sentence-transformers psycopg2-binary python-dotenv tqdm
2) Fill .env (optional) for CHROMA host/port and Postgres details if you want SQL validation.
3) Run: python test_floatchat.py [--collection floatchat] [--report report.json] [--no-sql-test]

Notes
-----
- The script is defensive: it will not modify collections.
- For SQL validation the script uses a lightweight heuristic to construct SQL. It's
  intended as a functional smoke-test, not a replacement for an LLM SQL generator.

"""

import os
import sys
import json
import argparse
import traceback
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

# Config
CHROMA_HOST = os.getenv("CHROMA_SERVER_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_SERVER_HTTP_PORT", "8000"))
TARGET_COLLECTION = os.getenv("TEST_CHROMA_COLLECTION", "floatchat")
CHROMA_DATA_PATH = os.getenv("CHROMA_DATA_PATH", "/var/lib/docker/volumes/configs_chroma_data/_data")

PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "argo")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

# Optional: small set of golden tests
GOLDEN_TESTS = [
    {
        "name": "Find salinity column",
        "query": "How do I query salinity columns?",
        "expected_tokens": ["psal", "psal_psu", "salinity"],
        "n_results": 5
    },
    {
        "name": "Find time column (juld)",
        "query": "What column stores profile time?",
        "expected_tokens": ["juld", "date", "time"],
        "n_results": 5
    },
    {
        "name": "Find lat/lon",
        "query": "Which columns contain latitude and longitude?",
        "expected_tokens": ["latitude", "longitude", "lon"],
        "n_results": 5
    },
    {
        "name": "Find join example",
        "query": "How to join profiles and levels?",
        "expected_tokens": ["join", "profile_id", "levels", "profiles"],
        "n_results": 5
    }
]

# Defensive imports
try:
    import chromadb
    from chromadb.config import Settings
except Exception as e:
    print("Missing chromadb package. Install with: pip install chromadb")
    raise

# psycopg2 optional
try:
    import psycopg2
    import psycopg2.extras
    HAS_PG = True
except Exception:
    HAS_PG = False

# Utilities

def humanize_size_mb(path: str) -> float:
    """Return approximate directory size in MB. If path doesn't exist returns -1."""
    total = 0
    if not os.path.exists(path):
        return -1
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except Exception:
                pass
    return round(total / (1024 * 1024), 2)


def connect_chroma(host: str, port: int):
    try:
        client = chromadb.HttpClient(host=host, port=port)
        client.heartbeat()
        return client
    except Exception as e:
        raise RuntimeError(f"Could not connect to Chroma at {host}:{port} - {e}")


def list_collections(client) -> List[Dict]:
    cols = client.list_collections()
    out = []
    for c in cols:
        try:
            coll = client.get_collection(c.name)
            count = coll.count()
        except Exception:
            count = None
        out.append({"name": c.name, "count": count})
    return out


def run_golden_test(client, collection_name: str, test: Dict) -> Dict:
    """Run a single golden test and return a dict with results."""
    coll = client.get_collection(collection_name)
    query = test["query"]
    n = test.get("n_results", 5)
    expected = test.get("expected_tokens", [])

    # Query
    try:
        res = coll.query(query_texts=[query], n_results=n)
    except Exception as e:
        # Try alternative call signature
        try:
            res = coll.query(query_texts=[query], n_results=n, include=['documents', 'metadatas', 'ids'])
        except Exception as e2:
            return {"ok": False, "error": f"Query failed: {e} / {e2}"}

    docs = []
    metas = []
    ids = []
    # resilient extraction
    try:
        docs = res['documents'][0]
    except Exception:
        docs = []
    try:
        metas = res['metadatas'][0]
    except Exception:
        metas = []
    try:
        ids = res['ids'][0]
    except Exception:
        ids = []

    preview_texts = []
    for i in range(len(docs)):
        parts = []
        if docs[i]:
            parts.append(str(docs[i])[:800])
        if i < len(metas) and metas[i]:
            parts.append(str(metas[i]))
        preview_texts.append(" | ".join(parts))

    # Check expected tokens presence (case-insensitive) in top-K previews
    found_tokens = {t: False for t in expected}
    for txt in preview_texts:
        low = txt.lower()
        for t in expected:
            if t.lower() in low:
                found_tokens[t] = True

    # pass condition: at least one expected token found OR a configurable threshold
    pass_any = any(found_tokens.values())
    score = sum(1 for v in found_tokens.values() if v) / max(1, len(found_tokens))

    return {
        "ok": True,
        "query": query,
        "n_results": n,
        "ids": ids,
        "previews": preview_texts,
        "found_tokens": found_tokens,
        "pass_any": pass_any,
        "score": score
    }


def heuristic_generate_sql_from_collection(client, collection_name: str) -> Dict:
    """A tiny heuristic that inspects collection docs/metas to find column names like psal, pres, juld, latitude, longitude
       and returns a simple SQL template using profiles + levels join. This is a smoke-test only.
    """
    coll = client.get_collection(collection_name)
    # fetch many docs to search for tokens
    try:
        res = coll.query(query_texts=["schema overview"], n_results=200)
        texts = []
        try:
            texts = res['documents'][0]
        except Exception:
            texts = []
        try:
            metas = res['metadatas'][0]
        except Exception:
            metas = []
    except Exception:
        texts = []
        metas = []

    combined = []
    for i, t in enumerate(texts):
        s = ""
        if t:
            s += str(t)
        if i < len(metas) and metas[i]:
            s += " " + str(metas[i])
        combined.append(s.lower())

    # tokens to search for
    candidates = {
        'psal': ['psal', 'psal_psu', 'salinity'],
        'pres': ['pres', 'pres_dbar', 'depth'],
        'temp': ['temp', 'temp_degc', 'temperature'],
        'juld': ['juld', 'date', 'time'],
        'lat': ['latitude', 'lat'],
        'lon': ['longitude', 'lon', 'long']
    }

    found = {}
    for name, toks in candidates.items():
        for c in combined:
            for tok in toks:
                if tok in c:
                    found[name] = tok
                    break
            if name in found:
                break

    # Choose best column names (fallbacks)
    psal_col = found.get('psal', 'psal_psu')
    pres_col = found.get('pres', 'pres_dbar')
    lat_col = found.get('lat', 'latitude')
    lon_col = found.get('lon', 'longitude')
    juld_col = found.get('juld', 'juld')

    sql = (
        f"SELECT p.profile_id, p.{juld_col} as juld, p.{lat_col} as latitude, p.{lon_col} as longitude, "
        f"l.{pres_col} as pres, l.{psal_col} as psal "
        f"FROM profiles p JOIN levels l ON p.profile_id = l.profile_id "
        f"WHERE p.{lat_col} BETWEEN -2 AND 2 AND p.{juld_col} BETWEEN '<START_DATE>' AND '<END_DATE>' LIMIT 100;"
    )

    return {"sql": sql, "found": found}


def test_sql_on_postgres(sql: str, limit_rows: int = 5) -> Dict:
    if not HAS_PG:
        return {"ok": False, "error": "psycopg2 not installed"}
    try:
        conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASS)
    except Exception as e:
        return {"ok": False, "error": f"Could not connect to Postgres: {e}"}

    cur = conn.cursor()
    try:
        # Replace placeholders with a short test range (one day) if possible
        sql_test = sql.replace("<START_DATE>", "'2022-03-01'").replace("<END_DATE>", "'2022-03-02'")
        cur.execute(sql_test)
        rows = cur.fetchmany(limit_rows)
        count = len(rows)
        conn.close()
        return {"ok": True, "rows_sampled": count, "sample_rows": rows}
    except Exception as e:
        conn.close()
        return {"ok": False, "error": f"SQL execution failed: {e}", "sql": sql_test}


def main():
    parser = argparse.ArgumentParser(description="Test the floatchat Chroma collection for semantic retrieval and SQL-smoke tests.")
    parser.add_argument('--collection', '-c', default=TARGET_COLLECTION, help='Chroma collection name to test')
    parser.add_argument('--report', '-r', help='Optional JSON file to save report')
    parser.add_argument('--no-sql-test', action='store_true', help="Don't attempt to run generated SQL against Postgres")
    args = parser.parse_args()

    report = {"collection": args.collection, "checks": []}

    try:
        client = connect_chroma(CHROMA_HOST, CHROMA_PORT)
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)

    # List collections and counts
    cols = list_collections(client)
    print("\n=== Collections (name -> count) ===")
    for c in cols:
        print(f"- {c['name']} -> {c['count']}")

    # size on disk (best effort)
    coll_path = os.path.join(CHROMA_DATA_PATH, args.collection)
    size_mb = humanize_size_mb(coll_path)
    print(f"\nCollection '{args.collection}' on-disk size (approx): {size_mb if size_mb>=0 else '?'} MB (path: {coll_path})")
    report['collection_size_mb'] = size_mb

    # Run golden tests
    print("\n=== Running golden semantic retrieval tests ===")
    passed = 0
    for t in GOLDEN_TESTS:
        print(f"\n-- Test: {t['name']} --")
        try:
            res = run_golden_test(client, args.collection, t)
        except Exception as e:
            res = {"ok": False, "error": str(e)}
        print(json.dumps(res, indent=2, default=str))
        report['checks'].append({"name": t['name'], "result": res})
        if res.get('pass_any'):
            passed += 1

    print(f"\nSummary: {passed}/{len(GOLDEN_TESTS)} golden tests passed.")
    report['summary'] = {"passed": passed, "total": len(GOLDEN_TESTS)}

    # SQL heuristic generation
    print("\n=== Heuristic SQL generation (smoke-test) ===")
    try:
        h = heuristic_generate_sql_from_collection(client, args.collection)
        print("Generated SQL (preview):\n", h['sql'])
        report['generated_sql'] = h
    except Exception as e:
        print("SQL generation failed:", e)
        report['generated_sql'] = {"error": str(e)}

    # Test SQL on Postgres if desired
    if not args.no_sql_test:
        print("\n=== Attempting to execute generated SQL on Postgres (smoke) ===")
        sql = report.get('generated_sql', {}).get('sql')
        if not sql:
            print("No SQL to test.")
            report['sql_test'] = {"ok": False, "error": "No generated SQL"}
        else:
            res_sql = test_sql_on_postgres(sql)
            print(json.dumps(res_sql, indent=2, default=str))
            report['sql_test'] = res_sql
    else:
        print("Skipping SQL test as requested.")

    # Write report if requested
    if args.report:
        try:
            with open(args.report, 'w', encoding='utf-8') as fh:
                json.dump(report, fh, indent=2, default=str)
            print(f"Report saved to {args.report}")
        except Exception as e:
            print("Could not save report:", e)

    print("\nDone.")


if __name__ == '__main__':
    try:
        main()
    except Exception as ex:
        print("Fatal error:", ex)
        traceback.print_exc()
        sys.exit(1)
