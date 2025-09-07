"""
FloatChat RAG backend — Analyst v9

This file is an evolution of v8 with integrated conversational follow-up handling.
Features included:
- Robust NL -> SQL translation (LLM-first, rule-based fallback).
- Schema-driven qualification and missing-value filtering (< 9000 treated as valid).
- Deterministic, unit-aware answers for single-cell aggregates (avg/min/max/count).
- Stateful follow-up option generation and a small in-memory follow-up store (TTL).
- Follow-up handlers for `profile_count` and `depth_breakdown` (100 dbar bins).
- /explain endpoint to show generated SQL and diagnostics.

Notes:
- For production, replace the in-memory FOLLOWUP_STORE with Redis or another persistent store.
- Ensure your Postgres `profiles` and `levels` tables match the schema expectations.
"""

from __future__ import annotations
import os
import re
import json
import logging
import datetime as dt
import time
from typing import Optional, List, Tuple, Dict, Any, Set
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Optional LLM / vector imports (best-effort)
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    from langchain_community.vectorstores import Chroma
    import google.generativeai as genai
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except Exception:
    CHROMADB_AVAILABLE = False

# SQL
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.exc import SQLAlchemyError

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("floatchat.api.analyst.v9")

# -----------------------------
# Configuration
# -----------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DB_USER = os.getenv("POSTGRES_USER", "agro")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "password")
DB_NAME = os.getenv("POSTGRES_DB", "agro")
DB_HOST = os.getenv("POSTGRES_HOST", "db")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "floatchat")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
DEFAULT_LIMIT = int(os.getenv("DEFAULT_LIMIT", "200"))
MISSING_THRESHOLD = 9000
FILL_VALUE = int(os.getenv("FILL_VALUE", "99999"))
FOLLOWUP_TTL_SECONDS = 10 * 60  # 10 minutes


print(">>> USING NEW rag.py <<<")

# -----------------------------
# Schema & synonyms
# -----------------------------
# -----------------------------
# Schema & synonyms
# -----------------------------
# Map each canonical column to its correct table
CANONICAL_COLUMNS: Dict[str, str] = {
    # Profiles table
    "profile_id": "profiles",
    "source_file": "profiles",
    "profile_index_in_file": "profiles",
    "platform_number": "profiles",
    "cycle_number": "profiles",
    "juld": "profiles",
    "latitude": "profiles",
    "longitude": "profiles",
    "direction": "profiles",
    "data_mode": "profiles",
    "project_name": "profiles",
    "geom": "profiles",

    # Levels table
    "level_id": "levels",
    "level_index": "levels",
    "pres_dbar": "levels",   # ✅ fix
    "temp_degc": "levels",   # ✅ fix
    "psal_psu": "levels"     # ✅ fix
}


SYNONYMS: Dict[str, str] = {
    # salinity
    "salinity": "psal_psu",
    "sal": "psal_psu",
    "psu": "psal_psu",
    "salanity": "psal_psu",

    # temperature
    "temperature": "temp_degc",
    "temprature": "temp_degc",
    "temp": "temp_degc",
    "t": "temp_degc",

    # depth / pressure
    "pressure": "pres_dbar",
    "pres": "pres_dbar",
    "depth": "pres_dbar",
    "deep": "pres_dbar",
    "d": "pres_dbar",

    # time
    "time": "juld",
    "date": "juld",
    "year": "juld",
    "month": "juld",

    # location
    "lat": "latitude",
    "latitude": "latitude",
    "lon": "longitude",
    "long": "longitude",
    "longitude": "longitude",
    "location": "geom"
}

SAFE_IDENTIFIERS = {
    "argo", "float", "floats", "dataset", "data",
    "profile", "profiles", "levels"
}


SQL_KEYWORDS_AND_FUNCTIONS = {k.upper() for k in [
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "ORDER", "HAVING", "LIMIT", "OFFSET", "FETCH",
    "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "ON", "USING",
    "UNION", "ALL", "INTERSECT", "EXCEPT",
    "AS", "AND", "OR", "NOT", "IN", "BETWEEN", "LIKE", "IS", "NULL", "ANY", "SOME",
    "CASE", "WHEN", "THEN", "ELSE", "END",
    "WITH", "RECURSIVE", "DISTINCT", "ASC", "DESC",
    "COUNT", "SUM", "AVG", "MIN", "MAX",
    "LOWER", "UPPER", "CONCAT", "SUBSTRING", "TRIM", "LENGTH",
    "ABS", "ROUND", "CEIL", "FLOOR", "MOD",
    "NOW", "CURRENT_DATE", "EXTRACT", "DATE_TRUNC", "CAST", "OVER", "PARTITION",
    "TRUE", "FALSE"
]}

# -----------------------------
# Follow-up state (in-memory)
# -----------------------------
# Structure: { conversation_id: { "ts": epoch_seconds, "filtered_sql": str, "filtered_sql_where": str, "last_sql": str, "options": [ {id, text} ] } }
FOLLOWUP_STORE: Dict[str, Dict[str, Any]] = {}

# -----------------------------
# DB & vector init
# -----------------------------
engine = None
try:
    db_url = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(db_url)
    logger.info("SQL engine configured for database: %s", DB_NAME)
except Exception as e:
    logger.exception("Failed to configure DB engine: %s", e)

retriever = None
if LANGCHAIN_AVAILABLE and GOOGLE_API_KEY and CHROMADB_AVAILABLE:
    try:
        chroma_client = chromadb.HttpClient(host=str(CHROMA_HOST), port=int(CHROMA_PORT))
        chroma_client.heartbeat()
        embedding_function = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
        vector_store = Chroma(client=chroma_client, collection_name=CHROMA_COLLECTION, embedding_function=embedding_function)
        retriever = vector_store.as_retriever(search_kwargs={"k": 1})
        logger.info("Connected to Chroma collection '%s'", CHROMA_COLLECTION)
    except Exception as e:
        logger.warning("Chroma init failed: %s", e)
else:
    logger.info("Vector retrieval not configured or not available")

LLM_CHAIN = None
if LANGCHAIN_AVAILABLE and GOOGLE_API_KEY:
    try:
        llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.0)
        SQL_PROMPT = """You are a strict SQL generator for an ARGO float PostgreSQL schema (profiles, levels).
Rules:
- Output only a single SELECT statement (no trailing semicolon).
- Qualify columns with table names.
- Use profiles.juld for date filtering.
- Use aggregates in SQL when asked.
Context: {context}
Question: {question}
SQL:
"""
        PROMPT = PromptTemplate(template=SQL_PROMPT, input_variables=["context", "question"])
        LLM_CHAIN = LLMChain(llm=llm, prompt=PROMPT)
        logger.info("LLM chain configured with model %s", GEMINI_MODEL)
    except Exception as e:
        logger.exception("LLM chain setup failed: %s", e)

# -----------------------------
# Utilities
# -----------------------------
MONTHS = {
    'jan':1,'january':1,'feb':2,'february':2,'mar':3,'march':3,'apr':4,'april':4,'may':5,'jun':6,'june':6,
    'jul':7,'july':7,'aug':8,'august':8,'sep':9,'sept':9,'september':9,'oct':10,'october':10,'nov':11,'november':11,'dec':12,'december':12
}


def sanitize_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(';')).strip()


def is_safe_select(sql: str) -> bool:
    if not sql:
        return False
    su = sql.upper()
    if not (su.startswith("SELECT") or su.startswith("WITH")):
        return False
    if any(k in su for k in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE", ";", "--", "/*"]):
        return False
    return len(sql) < 20000


def parse_month_year_from_text(text: str) -> Optional[Tuple[str,str]]:
    text_l = text.lower()
    m = re.search(r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t)?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{4})", text_l)
    if m:
        mon = MONTHS.get(m.group(1)[:3], None)
        year = int(m.group(2))
        if mon:
            start = dt.date(year, mon, 1)
            if mon == 12:
                end = dt.date(year+1, 1, 1)
            else:
                end = dt.date(year, mon+1, 1)
            return start.isoformat(), end.isoformat()
    m2 = re.search(r"(20[0-9]{2})-(0[1-9]|1[0-2])(?:-(0[1-9]|[12][0-9]|3[01]))?", text)
    if m2:
        year = int(m2.group(1)); mon = int(m2.group(2))
        start = dt.date(year, mon, 1)
        if mon == 12:
            end = dt.date(year+1, 1, 1)
        else:
            end = dt.date(year, mon+1, 1)
        return start.isoformat(), end.isoformat()
    return None


def detect_date_range_in_text(text: str) -> Optional[Tuple[str,str]]:
    m = re.search(r"from\s+(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})", text.lower())
    if m:
        return m.group(1), m.group(2)
    return parse_month_year_from_text(text)

# -----------------------------
# Schema helpers
# -----------------------------

def introspect_schema(engine) -> Dict[str, List[str]]:
    schema = {}
    if not engine:
        return schema
    try:
        inspector = inspect(engine)
        for t in inspector.get_table_names():
            cols = [c['name'] for c in inspector.get_columns(t)]
            schema[t] = cols
    except Exception as e:
        logger.warning("Schema introspection failed: %s", e)
    return schema


def get_juld_range(engine) -> Tuple[Optional[str], Optional[str]]:
    if not engine:
        return None, None
    try:
        with engine.connect() as conn:
            r = conn.execute(text("SELECT MIN(juld) as minj, MAX(juld) as maxj FROM profiles"))
            row = r.fetchone()
            if row and row['minj'] is not None:
                return str(row['minj']), str(row['maxj'])
    except Exception as e:
        logger.debug("get_juld_range failed: %s", e)
    return None, None

# -----------------------------
# SQL generation
# -----------------------------

def try_generate_sql_with_llm(context: str, question: str) -> str:
    if not LLM_CHAIN:
        return ""
    try:
        raw = LLM_CHAIN.run({"context": context or "", "question": question})
        raw = sanitize_sql(raw)
        if re.search(r"\bargo\b", raw, flags=re.I):
            logger.warning("LLM attempted to reference 'argo' - rejecting LLM SQL")
            return ""
        if is_safe_select(raw):
            return raw
        logger.warning("LLM produced unsafe SQL: %s", raw)
    except Exception as e:
        logger.exception("LLM SQL generation failed: %s", e)
    return ""


def rule_based_translator(question: str, schema: Dict[str, List[str]]) -> Tuple[str, List[str]]:
    """
    A more robust rule-based translator that can handle multiple aggregate columns
    and correctly assembles the final SQL query.
    """
    q = question.lower()
    diagnostics: List[str] = []

    # --- Step 1: Detect Aggregate Intent ---
    agg = None
    if any(k in q for k in ["max","maximum","highest","peak"]): agg='MAX'
    elif any(k in q for k in ["min","minimum","lowest"]): agg='MIN'
    elif any(k in q for k in ["avg","average","mean"]): agg='AVG'
    elif any(k in q for k in ["count","how many","number of"]): agg='COUNT'

    # --- Step 2: Identify All Requested Columns ---
    cols = []
    # Use a dictionary to avoid duplicate canonical columns while preserving order
    detected_cols = {}
    for token, canon in SYNONYMS.items():
        if re.search(rf"\b{re.escape(token)}\b", q):
            if canon not in detected_cols:
                detected_cols[canon] = None
    for c in CANONICAL_COLUMNS:
        if re.search(rf"\b{re.escape(c)}\b", q):
            if c not in detected_cols:
                detected_cols[c] = None
    
    cols = list(detected_cols.keys())
    
    if not cols:
        cols = ['profile_id', 'juld', 'latitude', 'longitude']
        diagnostics.append('No variable detected; defaulting to profile summary columns.')

    # --- Step 3: Build the SELECT clause ---
    needs_levels = any(c in ['temp_degc','psal_psu','pres_dbar'] for c in cols)
    
    select_parts = []
    if agg:
        # If there's an aggregate, apply it to all detected measurement columns
        for c in cols:
            if c in ['temp_degc', 'psal_psu', 'pres_dbar']:
                 select_parts.append(f"{agg}(levels.{c}) as {agg.lower()}_{c}")
            elif agg == 'COUNT': # Handle general counts
                 select_parts.append(f"COUNT(DISTINCT profiles.profile_id) as count_profiles")
                 break # Avoid adding other columns to a COUNT query
        if not select_parts: # Fallback if no specific column found for agg
            select_parts.append(f"{agg}(*) as result")
        diagnostics.append(f"Applying aggregate '{agg}' to columns: {', '.join(c for c in cols if c in ['temp_degc', 'psal_psu', 'pres_dbar'])}")
    else:
        # No aggregate, just select the columns
        for c in cols:
            table = CANONICAL_COLUMNS.get(c, "profiles")
            select_parts.append(f"{table}.{c}")

    select_clause = ', '.join(dict.fromkeys(select_parts)) # Use dict.fromkeys to remove duplicates

    # --- Step 4: Build FROM and JOIN clauses ---
    from_clause = 'profiles'
    join_clause = ''
    if needs_levels and 'levels' in schema:
        join_clause = ' JOIN levels ON profiles.profile_id = levels.profile_id'
    elif needs_levels:
        diagnostics.append('Levels table not found, query may fail or return partial results.')

    # --- Step 5: Build WHERE clause ---
    where_clauses = []
    dr = detect_date_range_in_text(q)
    if dr:
        st, en = dr
        where_clauses.append(f"profiles.juld >= '{st}' AND profiles.juld < '{en}'")

    m2 = re.search(r"near\s+(-?\d+\.?\d*)[, ]+(-?\d+\.?\d*)", q)
    if m2:
        lat, lon = float(m2.group(1)), float(m2.group(2))
        where_clauses.append(f"profiles.latitude BETWEEN {lat-1} AND {lat+1}")
        where_clauses.append(f"profiles.longitude BETWEEN {lon-1} AND {lon+1}")
        diagnostics.append('Applied 1° bounding box for provided coordinates')
    
    where_clause_str = ""
    if where_clauses:
        where_clause_str = " WHERE " + " AND ".join(where_clauses)

    # --- Step 6: Assemble the final query in the correct order ---
    limit_clause = f" LIMIT {DEFAULT_LIMIT}" if not agg else "" # Aggregates don't usually need a LIMIT

    sql = (
        f"SELECT {select_clause} "
        f"FROM {from_clause}{join_clause}"
        f"{where_clause_str}"
        f"{limit_clause}"
    )
    
    return sanitize_sql(sql), diagnostics



# -----------------------------
# Qualification & validation
# -----------------------------
# services/api/rag.py

def qualify_and_validate(sql: str, schema: Dict[str, List[str]]) -> Tuple[str, Dict[str, str], List[str]]:
    """
    Return (qualified_sql, mapping, unknown_list)
    This version is enhanced to recognize and allow dynamically generated aggregate
    aliases like 'avg_temp_degc', 'max_psal_psu', etc.
    """
    SAFE_IDENTIFIERS = {
        "argo", "float", "floats", "dataset", "data",
        "profile", "profiles", "levels", "result"
    }
    AGGREGATE_PREFIXES = ("avg_", "max_", "min_", "count_", "sum_")

    mapping: Dict[str, str] = {}
    unknown: Set[str] = set()
    if not sql:
        return "", mapping, []

    qualified_sql = sql

    def safe_replace_identifier(text: str, token: str, replacement: str) -> str:
        pattern = rf"\b{re.escape(token)}\b(?!\s*\()"
        return re.sub(pattern, replacement, text)

    identifiers = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_\.]*", sql))
    
    FORCED_LEVELS = {"temp_degc", "psal_psu", "pres_dbar", "level_index"}

    for ident in sorted(identifiers, key=len, reverse=True):
        base = ident.split('.')[-1]
        
        # --- THIS IS THE NEW, SMARTER LOGIC ---
        # 1. Check if it's a known safe word or table name
        if base.upper() in SQL_KEYWORDS_AND_FUNCTIONS or base.lower() in SAFE_IDENTIFIERS or base in schema.keys():
            continue
        # 2. Check if it's a dynamic aggregate alias (e.g., 'avg_temp_degc')
        if base.lower().startswith(AGGREGATE_PREFIXES):
            continue
        # --- END OF NEW LOGIC ---

        canon = SYNONYMS.get(base.lower(), base)
        if canon != base:
            mapping[ident] = canon

        if canon in FORCED_LEVELS:
            qualified_sql = safe_replace_identifier(qualified_sql, ident, f"levels.{canon}")
            continue

        if canon in CANONICAL_COLUMNS:
            if '.' not in ident:
                table = CANONICAL_COLUMNS.get(canon)
                if table:
                    qualified_sql = safe_replace_identifier(qualified_sql, ident, f"{table}.{canon}")
                else:
                    unknown.add(canon)
            continue

        if canon.lower() not in MONTHS and not canon.replace('.', '', 1).isdigit():
             unknown.add(ident)

    return qualified_sql, mapping, sorted(list(unknown))



# -----------------------------
# Inject missing-value filters
# -----------------------------

def inject_missing_filters(sql: str) -> str:
    """
    Append/insert missing-value filters for measurement columns.
    This is conservative: if levels.* columns are referenced, ensure we filter out sentinel values.
    """
    q = sql
    # if already qualified to levels.*, ensure < 9000 checks exist
    for col in ["levels.temp_degc", "levels.psal_psu", "levels.pres_dbar"]:
        if col in q.lower():
            # if simple check not already present, add a condition in WHERE
            # We add this conservatively: look for WHERE and append AND <col> < 9000
            if re.search(rf"\b{re.escape(col)}\b\s*<\s*9000", q, flags=re.IGNORECASE):
                continue
            if " where " in q.lower():
                q = re.sub(r"(?i)\bWHERE\b", lambda m: m.group(0) + f" ({col} IS NOT NULL AND {col} < 9000) AND ", q, count=1)
            else:
                # No WHERE — append one (rare)
                q = q.rstrip(";") + f" WHERE ({col} IS NOT NULL AND {col} < 9000)"
    return q


# -----------------------------
# Stats / polish improvements
# -----------------------------

def normalize_value(v):
    if pd.isna(v): return None
    if hasattr(v,'item'): return v.item()
    return v


def df_to_json(df: pd.DataFrame) -> List[dict]:
    return [{c: normalize_value(r[c]) for c in df.columns} for _, r in df.iterrows()]


def compute_stats_and_plots(df: pd.DataFrame) -> Tuple[Dict, List[Dict[str,Any]]]:
    stats, plots = {}, []
    if df is None or df.empty:
        return stats, plots
    try:
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        if numeric_cols:
            stats = df[numeric_cols].describe().round(3).apply(lambda s: s.map(normalize_value)).to_dict()
        if 'juld' in df.columns and numeric_cols:
            df['juld'] = pd.to_datetime(df['juld'])
            top = df[numeric_cols].var().nlargest(2).index.tolist()
            for col in top:
                pdx = df.dropna(subset=['juld', col]).sort_values('juld')
                if not pdx.empty:
                    plots.append({'type':'timeseries','title':f'{col} over time','data':{'x': pdx['juld'].dt.strftime('%Y-%m-%dT%H:%M:%SZ').tolist(), 'y': pdx[col].tolist(), 'name': col}})
        if 'latitude' in df.columns and 'longitude' in df.columns:
            geo = df.dropna(subset=['latitude','longitude'])
            if not geo.empty:
                plots.append({'type':'scattergeo','title':'Profile Locations','data':{'lat': geo['latitude'].tolist(),'lon': geo['longitude'].tolist(),'label': geo.get('profile_id', geo.index).astype(str).tolist()}})
    except Exception as e:
        logger.exception('compute_stats_and_plots error: %s', e)
    return stats, plots

# Plotting/ sampling safety constants
PLOT_MAX_ROWS = int(os.getenv("PLOT_MAX_ROWS", "3000"))        # max rows we will pull for plotting
PLOT_MAX_PROFILES = int(os.getenv("PLOT_MAX_PROFILES", "12"))  # max number of per-profile traces
PLOT_SAMPLE_PER_PROFILE = int(os.getenv("PLOT_SAMPLE_PER_PROFILE", "200"))  # per-profile max points
PLOT_DEPTH_BIN_SIZE = int(os.getenv("PLOT_DEPTH_BIN_SIZE", "10"))  # dbar bin size for aggregation fallback
PLOT_SQL_TIMEOUT_MS = int(os.getenv("PLOT_SQL_TIMEOUT_MS", "30000"))  # (optional) stmt timeout for sample queries, ms


def build_plot_specs_from_question(question: str, df: Optional[pd.DataFrame], filtered_sql: Optional[str] = None, engine_local=None) -> List[Dict[str, Any]]:
    """
    Robust plot-spec builder for temp vs depth requests.
    - Uses `df` if small enough.
    - Otherwise attempts a safe, limited, and RANDOMIZED SQL sample for better data representation.
    """
    plots: List[Dict[str, Any]] = []
    if not question or (df is None and not filtered_sql):
        return plots

    q = question.lower()
    wants_plot = any(tok in q for tok in ("plot", "graph", "show", "draw", "display", "vs", "versus"))
    mentions_temp = any(tok in q for tok in ("temp", "temperature", "temp_degc"))
    mentions_depth = any(tok in q for tok in ("depth", "pres", "pressure", "pres_dbar"))

    if not (wants_plot and mentions_temp and mentions_depth):
        return plots

    col_temp, col_pres = "temp_degc", "pres_dbar"
    use_df = None

    # STRATEGY 1: Use provided DataFrame if it's small and usable
    if df is not None and not df.empty and len(df) <= PLOT_MAX_ROWS:
        try:
            df_local = df.copy()
            temp_col_name = next((c for c in df_local.columns if "temp" in c.lower()), None)
            pres_col_name = next((c for c in df_local.columns if "pres" in c.lower() or "depth" in c.lower()), None)
            if temp_col_name and pres_col_name:
                df_local[temp_col_name] = pd.to_numeric(df_local[temp_col_name], errors='coerce')
                df_local[pres_col_name] = pd.to_numeric(df_local[pres_col_name], errors='coerce')
                use_df = df_local.rename(columns={temp_col_name: col_temp, pres_col_name: col_pres})
                use_df = use_df.dropna(subset=[col_temp, col_pres])
        except Exception as e:
            logger.warning("Error processing provided DataFrame for plotting: %s", e)
            use_df = None

    # STRATEGY 2: If df is large, empty, or unusable, sample directly from DB
    if (use_df is None or use_df.empty) and engine_local and filtered_sql:
        where_clause = _extract_where_clause(filtered_sql) or ""
        sample_sql = sanitize_sql(f"""
            SELECT profiles.profile_id, levels.{col_pres}, levels.{col_temp}
            FROM profiles JOIN levels ON profiles.profile_id = levels.profile_id
            {where_clause} ORDER BY RANDOM() LIMIT {PLOT_MAX_ROWS}
        """)
        try:
            with engine_local.connect() as conn:
                conn.execute(text(f"SET LOCAL statement_timeout = {int(PLOT_SQL_TIMEOUT_MS)}"))
                sample_df = pd.read_sql(text(sample_sql), conn)
                if not sample_df.empty:
                    sample_df[col_temp] = pd.to_numeric(sample_df[col_temp], errors='coerce')
                    sample_df[col_pres] = pd.to_numeric(sample_df[col_pres], errors='coerce')
                    use_df = sample_df.dropna(subset=[col_temp, col_pres])
        except Exception as e:
            logger.exception("Plot sampling query failed: %s", e)
            return plots

    if use_df is None or use_df.empty:
        return plots

    # Create a single, combined plot from the sampled data
    plot_df = use_df.sample(n=PLOT_MAX_ROWS) if len(use_df) > PLOT_MAX_ROWS else use_df
    plot_df = plot_df.sort_values(col_pres, ascending=False)
    x_vals = plot_df[col_temp].tolist()
    y_vals = plot_df[col_pres].tolist()

    if x_vals and y_vals:
        plots.append({
            "type": "scatter",
            "title": f"Temperature vs. Pressure (Sampled)",
            "x": x_vals,
            "y": y_vals,
            "name": "sampled_data"
        })
    return plots



def infer_variable_from_sql(sql: str) -> Tuple[Optional[str], Optional[str]]:
    if re.search(r"\btemp_degc\b", sql, flags=re.I):
        return 'temp_degc', '°C'
    if re.search(r"\bpsal_psu\b", sql, flags=re.I):
        return 'psal_psu', 'PSU'
    if re.search(r"\bpres_dbar\b", sql, flags=re.I):
        return 'pres_dbar', 'dbar'
    for tok, canon in SYNONYMS.items():
        if re.search(rf"\b{re.escape(tok)}\b", sql, flags=re.I):
            if canon=='temp_degc': return canon, '°C'
            if canon=='psal_psu': return canon, 'PSU'
            if canon=='pres_dbar': return canon, 'dbar'
    return None, None


def extract_date_range_from_sql(sql: str) -> Optional[Tuple[str,str]]:
    m = re.search(r"profiles\.juld\s*>=\s*'([^']+)'\s*AND\s*profiles\.juld\s*<\s*'([^']+)'", sql)
    if m:
        return m.group(1), m.group(2)
    m2 = re.search(r"profiles\.juld\s*>=\s*'([^']+)'\s*AND\s*profiles\.juld\s*<=\s*'([^']+)'", sql)
    if m2:
        return m2.group(1), m2.group(2)
    return None


def _detect_aggregate_type(sql: str, question: str) -> str:
    s = (sql or "").lower()
    q = (question or "").lower()
    if re.search(r"\b(avg|average)\b", s) or re.search(r"\bavg\(", s) or "average" in q:
        return "average"
    if re.search(r"\b(max|maximum|highest|peak)\b", s) or re.search(r"\bmax\(", s) or "maximum" in q or "highest" in q:
        return "maximum"
    if re.search(r"\b(min|minimum|lowest)\b", s) or re.search(r"\bmin\(", s) or "minimum" in q or "lowest" in q:
        return "minimum"
    if re.search(r"\b(count|how many|number of)\b", q) or re.search(r"\bcount\(", s):
        return "count"
    if re.search(r"\bsum\b|\bsum\(", s):
        return "sum"
    return "value"


def deterministic_aggregate_answer(question: str, df: pd.DataFrame, sql: str, provenance: Optional[List[dict]], diagnostics: Optional[List[str]]) -> Optional[str]:
    if df is None or df.empty:
        return None
    single_cell = (df.shape == (1, 1))
    single_result_col = (df.shape[0] == 1 and 'result' in df.columns)
    if not (single_cell or single_result_col):
        return None
    if 'result' in df.columns:
        val = normalize_value(df['result'].iloc[0])
    else:
        val = normalize_value(df.iloc[0, 0])
    if val is None:
        return None
    var, unit = infer_variable_from_sql(sql)
    agg_type = _detect_aggregate_type(sql, question)
    if var == 'temp_degc':
        var_label = 'temperature'
        unit = unit or '°C'
    elif var == 'psal_psu':
        var_label = 'salinity'
        unit = unit or 'PSU'
    elif var == 'pres_dbar':
        var_label = 'pressure'
        unit = unit or 'dbar'
    else:
        var_label = 'value'
    if isinstance(val, float):
        val_s = f"{val:.3f}" if abs(val) < 1 else f"{val:.2f}"
    else:
        val_s = str(val)
    date_range = extract_date_range_from_sql(sql)
    date_text = ""
    if date_range:
        start, end = date_range
        try:
            s_dt = dt.datetime.fromisoformat(start).date()
            e_dt = dt.datetime.fromisoformat(end).date()
            if (e_dt - s_dt).days in range(28, 32):
                date_text = f" between {s_dt.isoformat()} and {(e_dt - dt.timedelta(days=1)).isoformat()}"
            else:
                date_text = f" between {s_dt.isoformat()} and {e_dt.isoformat()}"
        except Exception:
            date_text = ""
    if agg_type == "average":
        phrase = f"The average {var_label}{date_text} was {val_s}"
    elif agg_type == "maximum":
        phrase = f"The maximum {var_label}{date_text} was {val_s}"
    elif agg_type == "minimum":
        phrase = f"The minimum {var_label}{date_text} was {val_s}"
    elif agg_type == "count":
        phrase = f"The count is {val_s}{date_text}"
    elif agg_type == "sum":
        phrase = f"The sum of {var_label}{date_text} is {val_s}"
    else:
        phrase = f"{var_label.capitalize()}{date_text}: {val_s}"
    if unit:
        phrase = f"{phrase} {unit}"
    follow_up = "Would you like the number of profiles used or a depth-binned breakdown?"
    return f"{phrase}. {follow_up}"


def generate_polished_answer(question: str, df: pd.DataFrame, sql: str, provenance: Optional[List[dict]] = None, diagnostics: Optional[List[str]] = None, override_summary: Optional[str] = None) -> str:
    try:
        det = deterministic_aggregate_answer(question, df, sql, provenance, diagnostics)
        if det:
            return det
    except Exception as e:
        logger.exception("deterministic_aggregate_answer error: %s", e)

    if LANGCHAIN_AVAILABLE and GOOGLE_API_KEY:
        try:
            if override_summary:
                ds = override_summary
            else:
                stats, _ = compute_stats_and_plots(df) if df is not None else ({}, [])
                ds = f"Rows: {len(df)}." if df is not None else "No data."
                if stats:
                    ds += f" Key stats: {json.dumps(stats)}"

            prov_ctx = json.dumps(provenance) if provenance else ""
            diag_ctx = json.dumps(diagnostics) if diagnostics else ""
            prompt = (
                "You are FloatChat, an expert data analyst for ARGO floats.\n"
                "Instructions:\n"
                "- Produce a concise (1-2 sentence) answer to the user's question. "
                "Do NOT include raw provenance or diagnostics in the answer — those are shown separately.\n"
                "- Use provenance/diagnostics only as context. Be explicit about limitations if any.\n"
                "- Suggest a single, useful follow-up.\n\n"
                f"User question: {question}\n"
                f"Executed SQL: {sql}\n"
                f"Provenance (context, DO NOT PRINT): {prov_ctx}\n"
                f"Diagnostics (context, DO NOT PRINT): {diag_ctx}\n"
                f"Data summary: {ds}\n\nAnswer:"
            )
            response_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.1)
            out = response_llm.invoke(prompt).content.strip()
            out = re.sub(r"\s*Provenance:.*", "", out, flags=re.I | re.S)
            out = re.sub(r"\s*Diagnostics:.*", "", out, flags=re.I | re.S)
            return out.strip()
        except Exception as e:
            logger.exception("LLM polish failed: %s", e)

    if df is None or df.empty:
        return "No results found for your query. Try broadening the date range or checking available columns via /help."
    stats, _ = compute_stats_and_plots(df)
    base = f"The query returned {len(df)} rows."
    if stats:
        base += " Key numeric statistics are available."
    follow = "You can ask to visualize these results, request aggregates (max/min/avg), or narrow by date/location."
    return f"{base} {follow}"
    
# -----------------------------
# Follow-up helpers
# -----------------------------

def _prune_followups():
    now = time.time()
    expired = [cid for cid, v in FOLLOWUP_STORE.items() if now - v.get("ts", 0) > FOLLOWUP_TTL_SECONDS]
    for cid in expired:
        FOLLOWUP_STORE.pop(cid, None)


def build_followup_options(sql: str, question: str, df: pd.DataFrame) -> List[Dict[str,str]]:
    options: List[Dict[str,str]] = []
    agg_type = _detect_aggregate_type(sql, question)
    if agg_type in ("average", "maximum", "minimum", "count", "sum", "value"):
        options.append({"id":"profile_count", "text":"number of profiles used"})
        options.append({"id":"depth_breakdown", "text":"depth-binned breakdown (100 dbar bins)"})
    if df is not None and 'juld' in df.columns:
        options.append({"id":"timeseries_plot", "text":"plot timeseries"})
    return options


def _extract_where_clause(sql: str) -> str:
    mwhere = re.search(r"(WHERE\s+.+?)(?:\bGROUP BY\b|\bORDER BY\b|\bLIMIT\b|$)", sql, flags=re.I | re.S)
    return mwhere.group(1) if mwhere else ""


def store_followups(conversation_id: str, filtered_sql: str, raw_sql: str, options: List[Dict[str,str]]):
    _prune_followups()
    where_clause = _extract_where_clause(filtered_sql)
    FOLLOWUP_STORE[conversation_id] = {"ts": time.time(), "filtered_sql": filtered_sql, "filtered_sql_where": where_clause, "last_sql": raw_sql, "options": options}


def _match_followup_choice(user_text: str, options: List[Dict[str,str]]) -> Optional[str]:
    t = user_text.strip().lower()
    if t in ("yes","yeah","y","ok","sure","please","do it","show me"):
        return options[0]["id"] if options else None
    for o in options:
        if o["text"].lower() in t or any(tok in t for tok in o["text"].lower().split()):
            return o["id"]
    for o in options:
        if o["id"] == t:
            return t
    return None

# -----------------------------
# Follow-up execution
# -----------------------------

def handle_followup(conversation_id: str, user_text: str, schema: Dict[str, List[str]], provenance: List[dict]) -> Optional["QueryResponse"]:
    entry = FOLLOWUP_STORE.get(conversation_id)
    if not entry:
        return QueryResponse(natural_language_response="No active follow-up was found for this conversation. Please ask your question again.")
    options = entry.get("options", [])
    chosen = _match_followup_choice(user_text, options)
    if not chosen:
        choices_txt = ", ".join([o["text"] for o in options]) if options else "no follow-ups available"
        follow_items = [FollowUpItem(**o) for o in options] if options else None
        return QueryResponse(natural_language_response=f"I didn't understand which follow-up you want. Available options: {choices_txt}. Please say one of them or 'yes' to accept the first.", conversation_id=conversation_id, follow_ups=follow_items)
    where_clause = entry.get("filtered_sql_where", "")
    # profile_count
    if chosen == "profile_count":
        sql = f"SELECT COUNT(DISTINCT profiles.profile_id) as result FROM profiles JOIN levels ON profiles.profile_id = levels.profile_id {where_clause}"
        sql = sanitize_sql(sql)
        sql = inject_missing_filters(sql)
        try:
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn)
        except Exception as e:
            return QueryResponse(natural_language_response=f"Error running follow-up: {e}", error=str(e))
        polished = generate_polished_answer("How many profiles were used?", df, sql, provenance, ["followup:profile_count"])
        return QueryResponse(natural_language_response=polished, sql_query=sql, data=df_to_json(df), conversation_id=conversation_id, provenance=provenance)
    if chosen == "depth_breakdown":
        sql = (
            "SELECT (floor(levels.pres_dbar/100)*100) AS depth_bin, "
            "AVG(levels.psal_psu) AS avg_psal, COUNT(*) AS n_points "
            "FROM profiles JOIN levels ON profiles.profile_id = levels.profile_id "
            f"{where_clause} GROUP BY depth_bin ORDER BY depth_bin"
        )
        sql = sanitize_sql(sql)
        sql = inject_missing_filters(sql)
        try:
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn)
        except Exception as e:
            return QueryResponse(natural_language_response=f"Error running follow-up: {e}", error=str(e))
        
    if chosen == "timeseries_plot":
        # simple timeseries for top numeric columns
        # We'll return the underlying data and let the client plot
        raw_sql = entry.get("filtered_sql", "")
        try:
            with engine.connect() as conn:
                df = pd.read_sql(text(raw_sql), conn)
        except Exception as e:
            return QueryResponse(natural_language_response=f"Error running follow-up: {e}", error=str(e))
        stats, plots = compute_stats_and_plots(df)
        polished = generate_polished_answer("Timeseries plot", df, raw_sql, provenance, ["followup:timeseries_plot"])
        return QueryResponse(natural_language_response=polished, sql_query=raw_sql, data=df_to_json(df), stats=stats, plots=plots, conversation_id=conversation_id, provenance=provenance)
    return QueryResponse(natural_language_response="Follow-up not implemented yet.")

# -----------------------------
# API
# -----------------------------
app = FastAPI(title='FloatChat API (analyst v9)')

class QueryRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None

class FollowUpItem(BaseModel):
    id: str
    text: str

class QueryResponse(BaseModel):
    natural_language_response: str
    sql_query: Optional[str] = None
    data: Optional[List[dict]] = None
    error: Optional[str] = None
    plots: Optional[List[Dict[str,Any]]] = None
    stats: Optional[Dict[str,Any]] = None
    provenance: Optional[List[dict]] = None
    diagnostics: Optional[List[str]] = None
    follow_ups: Optional[List[FollowUpItem]] = None
    conversation_id: Optional[str] = None


def build_context_from_docs(docs: List[Any]) -> Tuple[str, List[dict]]:
    parts, prov = [], []
    if not docs:
        return '', []
    for d in docs:
        md = getattr(d, 'metadata', {})
        content = f"Column: {md.get('column')}, Table: {md.get('table')}, Description: {md.get('description')}"
        parts.append(content)
        prov.append({'source': md.get('source', md.get('table')), 'content': content})
    return '\n'.join(parts), prov

@app.get('/')
def root():
    return {'message':'FloatChat API (analyst v9) is running.'}

@app.post('/query', response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    if not engine:
        raise HTTPException(status_code=503, detail='Database not configured')
    q = req.question.strip()
    if not q:
        return QueryResponse(natural_language_response='Please provide a question about ARGO float data.')

    # smalltalk
    if re.match(r"^\s*(hi|hello|hey|thanks|bye)\b", q.lower()):
        return QueryResponse(natural_language_response='Hello! Ask about ARGO float data or use /help for examples.')

    # Build context & schema early so follow-ups can use them
    context, provenance = '', []
    if retriever:
        try:
            docs = retriever.get_relevant_documents(q)
            context, provenance = build_context_from_docs(docs)
        except Exception as e:
            logger.warning('Retriever error: %s', e)
    else:
        context = f"Known columns: {', '.join(sorted(CANONICAL_COLUMNS))}"
        provenance = [{'source':'schema','content':context}]

    schema = introspect_schema(engine)
    min_juld, max_juld = get_juld_range(engine)
    diagnostics: List[str] = []

    # -- Follow-up resolution (if conversation_id supplied)
    conv_id = req.conversation_id
    if conv_id:
        _prune_followups()
        entry = FOLLOWUP_STORE.get(conv_id)
        if entry:
            # treat short user messages as follow-up attempts
            if len(q.split()) <= 3:
                resp_follow = handle_followup(conv_id, q, schema, provenance)
                if resp_follow:
                    # ensure conversation_id in response
                    resp_follow.conversation_id = conv_id
                    return resp_follow

    # 1) Generate SQL (LLM first, fallback to rules)
    sql = try_generate_sql_with_llm(context, q)
    if not sql:
        sql, diag = rule_based_translator(q, schema)
        diagnostics.extend(diag)

    if not sql:
        return QueryResponse(natural_language_response='Could not generate SQL for your question. Please rephrase.', error='sql_generation_failed')

    # 2) Qualify & validate
    sql_q, mapping, unknown = qualify_and_validate(sql, schema)
    if mapping:
        diagnostics.append(f'Applied mappings: {mapping}')
    if unknown:
        unknown_filtered = [u for u in unknown if u.lower() not in SAFE_IDENTIFIERS and u.lower() not in MONTHS]
        if unknown_filtered:
            return QueryResponse(natural_language_response=f'Unrecognized identifiers: {unknown_filtered}. Please use known columns or check /help.', sql_query=sql_q, error=f'Unknown: {unknown_filtered}', diagnostics=diagnostics, provenance=provenance)

    # 3) Ensure JOIN to levels when needed
    if re.search(r"\blevels\.", sql_q) and 'JOIN levels' not in sql_q:
        sql_q = sql_q.replace('FROM profiles', 'FROM profiles JOIN levels ON profiles.profile_id = levels.profile_id')
        diagnostics.append('Added JOIN levels ON profiles.profile_id = levels.profile_id')

    # 4) Clamp date ranges to available DB range
    try:
        if min_juld and max_juld:
            m = re.search(r"profiles\.juld\s*>=\s*'([^']+)'\s*AND\s*profiles\.juld\s*<\s*'([^']+)'", sql_q)
            if m:
                start, end = m.group(1), m.group(2)
                if end <= min_juld or start >= max_juld:
                    diagnostics.append(f'Requested dates ({start} to {end}) fall outside available range ({min_juld} to {max_juld}). Restricting to available range.')
                    sql_q = re.sub(r"profiles\.juld\s*>=\s*'[^']+'\s*AND\s*profiles\.juld\s*<\s*'[^']+'", f"profiles.juld >= '{min_juld}' AND profiles.juld < '{max_juld}'", sql_q)
                else:
                    clamped_start = max(start, min_juld)
                    clamped_end = min(end, max_juld)
                    if clamped_start != start or clamped_end != end:
                        diagnostics.append(f'Clamped date range to available data ({min_juld} to {max_juld}).')
                        sql_q = re.sub(r"profiles\.juld\s*>=\s*'[^']+'\s*AND\s*profiles\.juld\s*<\s*'[^']+'", f"profiles.juld >= '{clamped_start}' AND profiles.juld < '{clamped_end}'", sql_q)
    except Exception:
        logger.exception('Date clamping failed')

    # 5) Inject missing-value filters
    filtered_sql = inject_missing_filters(sql_q)
    if not is_safe_select(filtered_sql):
        return QueryResponse(natural_language_response='Generated SQL failed safety checks.', sql_query=filtered_sql, error='safety_failed')

    # 6) Execute
    df = pd.DataFrame()
    try:
        with engine.connect() as conn:
            logger.info('Executing SQL: %s', filtered_sql)
            df = pd.read_sql(text(filtered_sql), conn)
    except SQLAlchemyError as e:
        logger.exception('SQL execution error: %s', e)
        return QueryResponse(natural_language_response=f'There was an error executing the query: {e}', sql_query=filtered_sql, error=str(e), diagnostics=diagnostics, provenance=provenance)

    # 7) Post-query aggregate fallback
    agg_intent = None
    if any(k in q.lower() for k in ['max','minimum','min','average','avg','count','how many']):
        if any(x in q.lower() for x in ['max','maximum','highest','peak']): agg_intent='max'
        if any(x in q.lower() for x in ['min','minimum','lowest']): agg_intent='min'
        if any(x in q.lower() for x in ['avg','average','mean']): agg_intent='avg'
        if any(x in q.lower() for x in ['count','how many','number of']): agg_intent='count'
    if agg_intent and not re.search(r"\b(MAX|MIN|AVG|COUNT|SUM)\(", filtered_sql, flags=re.I) and not df.empty:
        numeric_cols = df.select_dtypes(include='number').columns
        relevant_col = next((c for c in ['temp_degc','psal_psu','pres_dbar'] if c in numeric_cols), numeric_cols[0] if len(numeric_cols)>0 else None)
        if relevant_col:
            col_data = pd.to_numeric(df[relevant_col], errors='coerce').dropna()
            result = None
            if not col_data.empty:
                if agg_intent=='max': result = col_data.max()
                elif agg_intent=='min': result = col_data.min()
                elif agg_intent=='avg': result = col_data.mean()
            if agg_intent=='count': result = len(df)
            if result is not None:
                df_agg = pd.DataFrame([{'result': result}])
                polished = generate_polished_answer(q, df_agg, f"-- Fallback pandas {agg_intent} on {relevant_col}\n{filtered_sql}", provenance, diagnostics)
                stats, plots = compute_stats_and_plots(df)
                # store follow-ups
                follow_options = build_followup_options(filtered_sql, q, df)
                conv_id = req.conversation_id or str(uuid4())
                store_followups(conv_id, filtered_sql, sql_q, follow_options)
                follow_items = [FollowUpItem(**o) for o in follow_options] if follow_options else None
                return QueryResponse(natural_language_response=polished, sql_query=filtered_sql, data=df_to_json(df), stats=stats, plots=plots, provenance=provenance, diagnostics=diagnostics, follow_ups=follow_items, conversation_id=conv_id)

    # 8) Normal path: polish results, store follow-ups, return
    stats, plots = compute_stats_and_plots(df)
    # Add robust plot specs (safe sampling if DB large)
    extra_plots = []
    try:
        extra_plots = build_plot_specs_from_question(q, df, filtered_sql=filtered_sql, engine_local=engine)
    except Exception:
        logger.exception("build_plot_specs_from_question failed")
    # merge, avoid duplicates (simple)
    for p in (extra_plots or []):
        if p not in plots:
            plots.append(p)

    polished = generate_polished_answer(q, df, filtered_sql, provenance, diagnostics)
    follow_options = build_followup_options(filtered_sql, q, df)
    conv_id = req.conversation_id or str(uuid4())
    store_followups(conv_id, filtered_sql, sql_q, follow_options)
    follow_items = [FollowUpItem(**o) for o in follow_options] if follow_options else None
    return QueryResponse(natural_language_response=polished, sql_query=filtered_sql, data=df_to_json(df), stats=stats, plots=plots, provenance=provenance, diagnostics=diagnostics, follow_ups=follow_items, conversation_id=conv_id)


@app.post('/explain')
async def explain(req: QueryRequest):
    q = req.question.strip()
    if not q:
        return {'explain': 'Provide a question.'}
    context = f"Known columns: {', '.join(sorted(CANONICAL_COLUMNS))}"
    schema = introspect_schema(engine)
    sql = try_generate_sql_with_llm(context, q)
    diagnostics = []
    if not sql:
        sql, diag = rule_based_translator(q, schema)
        diagnostics.extend(diag)
    sql_q, mapping, unknown = qualify_and_validate(sql, schema)
    if mapping:
        diagnostics.append(f'Mappings applied: {mapping}')
    if unknown:
        diagnostics.append(f'Unknown identifiers: {unknown}')
    filtered_sql = inject_missing_filters(sql_q)
    return {'sql': filtered_sql, 'diagnostics': diagnostics, 'schema_snapshot': schema}

# --- end of file ---
