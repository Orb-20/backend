#!/usr/bin/env python3
"""
chat_gemini_sql_fixed.py

- Fully rewritten robust Gemini -> SQL REPL.
- Hard-coded API key for quick local testing (as requested): GEMINI_API_KEY = "12345"
- Fixes the `%(<name>)s` vs psql problem by expanding placeholders into safely quoted literals
  when printing a psql-ready single-line SQL (with trailing semicolon).
- Also supports safe execution (--execute) using psycopg2 if you provide DB connection details.

Requirements:
    pip install google-genai
Optional (for direct execute):
    pip install psycopg2-binary

Usage examples:
    python chat_gemini_sql_fixed.py
    python chat_gemini_sql_fixed.py --execute --pguri "postgresql://user:pass@localhost:5432/dbname"
"""

from __future__ import annotations
import os
import re
import sys
import json
import textwrap
import argparse
from datetime import datetime
from typing import Dict, Tuple, Any

# ---------- USER-HARD-CODED CONFIG ----------
GEMINI_API_KEY = "AIzaSyDyIKmq3Fl8gPfw8_TeJRGG_kyH4c8DgYI"                      # <--- hard-coded key for local testing
DEFAULT_MODEL = "gemini-2.5-flash-lite"
# -------------------------------------------

# google-genai imports
try:
    from google import genai
    from google.genai import types
except Exception as e:
    raise SystemExit("Missing dependency: google-genai SDK. Install via `pip install google-genai`.\n" + str(e))

# optional Postgres execution
try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except Exception:
    psycopg2 = None

# Optional sqlparse for extra safety-checking (not required)
try:
    import sqlparse
except Exception:
    sqlparse = None

# Allowed schema (read-only)
ALLOWED_TABLES = {"profiles", "levels"}
ALLOWED_COLUMNS = {
    "profiles": {
        "profile_id","source_file","profile_index_in_file","platform_number",
        "cycle_number","juld","latitude","longitude","direction","data_mode",
        "project_name","geom"
    },
    "levels": {
        "level_id","profile_id","level_index","pres_dbar","temp_degc","psal_psu"
    }
}

DISALLOWED_PATTERNS = re.compile(
    r'\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|VACUUM|COPY|EXEC|MERGE|REPLACE)\b',
    re.I
)

# ---------------- Helpers --------------------
def build_prompt(nl_query: str) -> str:
    """Developer-grade, defensive prompt that forces JSON-only output."""
    schema_card = textwrap.dedent(f"""
    SYSTEM: You are a SQL generation assistant. RESPOND WITH JSON ONLY, EXACTLY:
    {{ "sql": "<single SELECT statement>", "params": {{ "p1": "...", ... }} }}

    RULES:
     - Output valid JSON only (double quotes). No commentary, no extra keys.
     - 'sql' must be a single SELECT (no semicolons for the returned 'sql' field).
     - Use parameter placeholders like %(p1)s, %(p2)s, ... and list them in params.
     - NEVER generate DDL/DML or administrative SQL.
     - For numeric fields, always exclude missing values with "< 9000" when referenced.
     - Months/dates must be returned as start/end params (inclusive start, exclusive end).
     -if dates are ambiguous, use full month names and 4-digit years.
     -we have dataset of january 2022 only.                                                          
     - Use conservative defaults if ambiguous; prefer safe queries over unsafe guesses.
                            

    SCHEMA (read-only):
      TABLE profiles: {', '.join(sorted(ALLOWED_COLUMNS['profiles']))}
      TABLE levels:   {', '.join(sorted(ALLOWED_COLUMNS['levels']))}

    EDGE-CASES:
      - Map common misspellings: \"temprature\" -> temp_degc
      - Region mapping: \"equator\" => latitude BETWEEN -5 AND 5
      - Month mapping example: \"January 2022\" -> p1='2022-01-01', p2='2022-02-01'
      - Aggregates must return a single scalar with an alias.
      - If you cannot safely produce a SELECT, return:
         {{ "sql": "SELECT COUNT(*) AS cnt FROM profiles WHERE 1=0", "params": {{}} }}

    EXAMPLE (model template - do NOT print this in outputs):
      {{ "sql":"SELECT AVG(t2.temp_degc) AS avg_temp FROM profiles t1 JOIN levels t2 ON t1.profile_id = t2.profile_id WHERE t1.juld >= %(p1)s AND t1.juld < %(p2)s AND t2.temp_degc < 9000", "params":{{"p1":"2022-01-01","p2":"2022-02-01"}} }}

    FINAL: Respond with JSON only, no extra text.
    """)
    return schema_card + "\nUser request: " + nl_query.strip() + "\n\nRespond with JSON only."

def stream_gemini_response(api_key: str, model: str, prompt_text: str, max_output_tokens: int = 1024) -> str:
    client = genai.Client(api_key=api_key)
    contents = [ types.Content(role="user", parts=[ types.Part.from_text(text=prompt_text) ]) ]
    gen_config = types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_output_tokens,
                                            thinking_config=types.ThinkingConfig(thinking_budget=0))
    collected = []
    try:
        stream = client.models.generate_content_stream(model=model, contents=contents, config=gen_config)
        for chunk in stream:
            txt = getattr(chunk, "text", None)
            if txt:
                collected.append(txt)
    except Exception as e:
        raise RuntimeError(f"ERROR streaming from Gemini: {e}") from e
    return "".join(collected)

def find_json_candidates(text: str):
    starts = []
    candidates = []
    for i, ch in enumerate(text):
        if ch == '{':
            starts.append(i)
        elif ch == '}' and starts:
            start = starts.pop()
            cand = text[start:i+1]
            candidates.append(cand)
    candidates.append(text)
    return candidates

def extract_json(text: str) -> Dict[str, Any]:
    """Find JSON object containing 'sql' key. Save raw output to file on failure."""
    text = text.strip()
    if '"sql"' in text:
        idx = text.find('"sql"')
        start = text.rfind('{', 0, idx)
        end = text.find('}', idx)
        if start != -1 and end != -1:
            cand = text[start:end+1]
            try:
                j = json.loads(cand)
                if isinstance(j, dict) and "sql" in j:
                    return j
            except Exception:
                pass

    for cand in find_json_candidates(text):
        try:
            j = json.loads(cand)
            if isinstance(j, dict) and "sql" in j:
                return j
        except Exception:
            s = cand.replace("'", '"')
            s = re.sub(r',\s*([}\]])', r'\1', s)
            try:
                j = json.loads(s)
                if isinstance(j, dict) and "sql" in j:
                    return j
            except Exception:
                continue

    with open('last_model_output.txt', 'w', encoding='utf8') as fh:
        fh.write(text)
    raise ValueError("Could not find a JSON object with key 'sql' in model output. Saved raw output to last_model_output.txt.")

# Basic alias detection (don't tag aliases as suspicious)
def is_alias_like(tok: str) -> bool:
    if re.match(r'^[a-zA-Z]\d*$', tok): return True
    if re.match(r'^[tp]\d+$', tok): return True
    if '_' in tok: return True
    return False

def is_safe_sql(sql: str) -> Tuple[bool, str]:
    """
    Safety checks:
     - remove semicolons for checks (we allow a trailing semicolon for psql output)
     - forbid DDL/DML keywords
     - must start with SELECT
     - optionally check single statement with sqlparse
     - ensure not referencing many unknown tokens (best-effort)
    """
    sql_check = sql.replace(';', ' ')
    if DISALLOWED_PATTERNS.search(sql_check):
        return False, "Disallowed SQL keyword (DDL/DML) detected."
    if not re.match(r'^\s*SELECT\b', sql_check, re.I | re.S):
        return False, "Query does not start with SELECT."

    if sqlparse:
        try:
            stmts = [s for s in sqlparse.parse(sql_check) if s.token_first()]
            if len(stmts) != 1:
                return False, "Multiple statements detected."
        except Exception:
            pass

    tokens = re.findall(r'\b([a-z_][a-z0-9_]*)\b', sql_check, re.I)
    tokens_set = set(tok.lower() for tok in tokens)
    present_tables = tokens_set & ALLOWED_TABLES
    if present_tables and not present_tables.issubset(ALLOWED_TABLES):
        return False, f"Query references tables outside whitelist: {present_tables - ALLOWED_TABLES}"

    allowed_cols_lower = set(c.lower() for cols in ALLOWED_COLUMNS.values() for c in cols)
    suspicious = []
    for tok in tokens_set:
        if tok in ALLOWED_TABLES: continue
        if tok in allowed_cols_lower: continue
        if tok in {"select","from","where","and","or","join","on","as","group","by","order","limit","offset",
                   "avg","min","max","count","sum","between","in","not","null","is","like","ilike","case",
                   "when","then","else","end","distinct","cast","timestamp","with","timezone","over","partition"}:
            continue
        if is_alias_like(tok): continue
        if re.match(r'^\d+$', tok): continue
        suspicious.append(tok)
    if len(suspicious) > 6:
        return False, f"Query contains many tokens not recognized against whitelist (suspicious): {suspicious[:10]}"
    return True, f"Basic safety checks passed. Suspicious tokens (best-effort): {suspicious[:10]}"

def psql_quote_literal(value: Any) -> str:
    """Return a safely quoted SQL literal suitable for psql copy/paste.
    - numeric: as-is
    - boolean: true/false
    - string: single-quote escaped
    - None: NULL
    """
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    s = str(value)
    s = s.replace("'", "''")
    return f"'{s}'"

def expand_placeholders_to_literals(sql: str, params: Dict[str, Any]) -> str:
    """
    Replace %(p)s placeholders with safely-quoted literals for psql copy/paste.
    Works for placeholders matching: %(p1)s, %(p)s, %(anything)s
    """
    if not params:
        # No params to expand; simply return sql
        return sql

    out = sql
    # Sort param keys longest-first to avoid partial replacement issues (p1 before p)
    for k in sorted(params.keys(), key=lambda x: -len(x)):
        placeholder = "%(" + k + ")s"
        if placeholder in out:
            repl = psql_quote_literal(params[k])
            out = out.replace(placeholder, repl)
    # Replace any leftover %(...)s with a safe literal NULL to avoid psql errors (defensive)
    out = re.sub(r'%\([^)]+\)s', "NULL", out)
    return out

def has_param_placeholders(sql: str) -> bool:
    return "%(" in sql and ")s" in sql

def safe_execute_pg(pguri: str, sql: str, params: Dict[str, Any]) -> Tuple[bool, Any]:
    """Execute parameterized SQL using psycopg2 (safe) and return (ok, result or error)."""
    if not psycopg2:
        return False, "psycopg2 not installed. Install psycopg2-binary to use --execute."
    try:
        conn = psycopg2.connect(pguri)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        # Use parameterized execution if placeholders present, otherwise run raw SQL
        if has_param_placeholders(sql):
            cur.execute(sql, params)
        else:
            cur.execute(sql)
        # try fetching results
        try:
            rows = cur.fetchall()
        except Exception:
            rows = None
        conn.commit()
        cur.close()
        conn.close()
        return True, rows
    except Exception as e:
        return False, str(e)

# ---------------- Main REPL -------------------
def main():
    parser = argparse.ArgumentParser(prog="chat_gemini_sql_fixed")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name.")
    parser.add_argument("--execute", action="store_true", help="Attempt to execute parameterized SQL against Postgres (requires --pguri).")
    parser.add_argument("--pguri", type=str, default=None, help="Postgres URI for --execute, e.g. postgresql://user:pass@host:5432/db")
    parser.add_argument("--save-dir", type=str, default=None, help="Optional dir to save expanded SQL files.")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    api_key = GEMINI_API_KEY
    if not api_key:
        print("No GEMINI_API_KEY configured. Exiting.", file=sys.stderr)
        sys.exit(1)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    # quick genai client check
    try:
        _ = genai.Client(api_key=api_key)
    except Exception as e:
        print("Could not initialize genai client:", e, file=sys.stderr)
        sys.exit(1)

    print("Gemini SQL REPL (fixed). Type NL queries. Ctrl-C / Ctrl-D to exit.")
    while True:
        try:
            nl = input("\nNL> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not nl:
            continue

        prompt_text = build_prompt(nl)
        try:
            raw = stream_gemini_response(api_key=api_key, model=args.model, prompt_text=prompt_text, max_output_tokens=args.max_tokens)
        except Exception as e:
            print("ERROR: model stream failed:", e, file=sys.stderr)
            continue

        # Save raw for debug always (overwritten each time)
        with open("last_model_output.txt", "w", encoding="utf8") as fh:
            fh.write(raw)

        try:
            j = extract_json(raw)
        except Exception as e:
            print(f"ERROR: Could not parse JSON: {e}", file=sys.stderr)
            print("Raw output saved to last_model_output.txt", file=sys.stderr)
            continue

        if "sql" not in j:
            print("ERROR: JSON missing 'sql' field. JSON:", json.dumps(j, indent=2), file=sys.stderr)
            continue

        sql = j["sql"].strip()
        params = j.get("params", {}) or {}

        ok, msg = is_safe_sql(sql)
        if not ok:
            print("SQL failed safety checks:", msg, file=sys.stderr)
            print("SQL (raw):", sql, file=sys.stderr)
            continue

        # Print compact JSON first (machine-friendly)
        compact = {"sql": sql, "params": params}
        sys.stdout.write(json.dumps(compact, separators=(",", ":")) + "\n")

        # Build psql-ready expanded SQL for copy/paste: expand placeholders
        expanded = expand_placeholders_to_literals(sql, params)
        expanded = expanded.strip()
        if not expanded.endswith(";"):
            expanded = expanded + ";"

        # Print expanded SQL (single-line ready for psql)
        sys.stdout.write(expanded + "\n")
        sys.stdout.flush()

        # Save expanded SQL to file if requested
        if args.save_dir:
            ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            fname = os.path.join(args.save_dir, f"query_{ts}.sql")
            header = f"-- Generated: {datetime.utcnow().isoformat()}Z\n-- NL query: {nl}\n\n"
            try:
                with open(fname, "w", encoding="utf8") as fh:
                    fh.write(header)
                    fh.write(expanded + "\n")
            except Exception as e:
                print("WARNING: could not save expanded SQL:", e, file=sys.stderr)

        # Optionally execute parametrized SQL safely using psycopg2 if requested.
        if args.execute:
            if not args.pguri:
                print("ERROR: --execute requires --pguri to be set.", file=sys.stderr)
                continue
            ok_exec, result = safe_execute_pg(args.pguri, sql, params)
            if not ok_exec:
                print("ERROR executing query:", result, file=sys.stderr)
            else:
                # Print result in JSON-friendly form
                print(json.dumps({"execute_result": result}, default=str))

if __name__ == "__main__":
    main()
