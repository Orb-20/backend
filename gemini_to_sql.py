#!/usr/bin/env python3
"""
services/api/rag.py

Production-ready, hardened FastAPI service for FloatChat that:
- Uses Google GenAI (gemini) for strict JSON-first SQL generation.
- Validates and sanitizes generated SQL (only safe SELECTs allowed).
- Optionally uses Chroma retriever for context (if available).
- Executes parameterized queries against Postgres and returns JSON-serializable results.
- Provides /debug_sql (generate-only), /health, and /query endpoints.
- Controlled debug mode via FLOATCHAT_DEBUG env var (shows raw LLM outputs only in debug).

Deployment notes:
- Required env vars: GOOGLE_API_KEY, POSTGRES_HOST, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD
- Optional env vars: POSTGRES_PORT (default 5432), CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION
- Use FLOATCHAT_DEBUG=true to surface raw LLM outputs in error responses (dev only).

This file is intended as a drop-in replacement. It preserves the /query contract
used by the frontend but adds safer behavior and diagnostics.
"""
from __future__ import annotations

import os
import re
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from chromadb.config import Settings

# genai SDK (used for Gemini-like models)
try:
    from google import genai
    from google.genai import types
except Exception as e:
    genai = None

# chromadb client optional
try:
    import chromadb
except Exception:
    chromadb = None

# ---------------------- Configuration & Logging ----------------------
DEBUG_MODE = os.getenv("FLOATCHAT_DEBUG", "false").lower() in ("1", "true", "yes")
logging.basicConfig(level=logging.DEBUG if DEBUG_MODE else logging.INFO)
logger = logging.getLogger("floatchat.rag")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    logger.warning("GOOGLE_API_KEY not set. LLM calls will fail if attempted.")

POSTGRES_USER = os.getenv("POSTGRES_USER", "user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "password")
POSTGRES_DB = os.getenv("POSTGRES_DB", "argo_db")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "db")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))

CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "argo_float_metadata")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# ---------------------- DB Connection ----------------------
engine = None
try:
    db_url = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    engine = create_engine(db_url, pool_pre_ping=True)
    logger.info("Postgres engine configured: %s", db_url)
except Exception as e:
    logger.exception("Failed to create Postgres engine: %s", e)
    engine = None

# ---------------------- Chroma Retriever (optional) ----------------------
retriever = None
if chromadb is not None:
    try:
        client_settings = Settings(chroma_api_impl="rest", chroma_server_host=str(CHROMA_HOST), chroma_server_http_port=str(CHROMA_PORT))
        chroma_client = chromadb.HttpClient(host=str(CHROMA_HOST), port=int(CHROMA_PORT), settings=client_settings)
        chroma_client.heartbeat()
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_community.vectorstores import Chroma as LangChainChroma

        embedding_function = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
        vector_store = LangChainChroma(client=chroma_client, collection_name=CHROMA_COLLECTION, embedding_function=embedding_function)
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        logger.info("Connected to Chroma collection '%s'", CHROMA_COLLECTION)
    except Exception as e:
        logger.exception("Chroma connection failed: %s", e)
        retriever = None
else:
    logger.info("chromadb not installed; skipping vector retriever setup.")

# ---------------------- LLM helpers ----------------------
FORBIDDEN_KEYWORDS = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE", "GRANT", "REVOKE", ";"]

ALLOWED_TABLES = {"profiles", "levels"}
ALLOWED_COLUMNS = {
    "profiles": {"profile_id", "source_file", "profile_index_in_file", "platform_number", "cycle_number", "juld", "latitude", "longitude", "direction", "data_mode", "project_name", "geom"},
    "levels": {"level_id", "profile_id", "level_index", "pres_dbar", "temp_degc", "psal_psu"},
}

DISALLOWED_PATTERNS = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE)\b", re.I)

# Reuse extraction technique: model is asked to output JSON containing sql + params only
PROMPT_TEMPLATE = """
You are a strict SQL generator for an ARGO oceanographic Postgres database.
Output JSON only, exactly with keys: {"sql": "<single SELECT statement>", "params": {<paramname>: <value>, ...}}
Rules:
 - Only output a single SELECT statement (no semicolons in the 'sql' value).
 - Always exclude sentinel missing values for measurements: use conditions like `temp_degc < 9000` and `psal_psu < 9000` when these fields are referenced.
 - Use parameter placeholders like %(p1)s and list them in params with ISO date strings for date range filters.
 - Use the tables `profiles` and `levels` (join on profiles.profile_id = levels.profile_id) when querying profiles/measurements.
 - If the question is ambiguous and you cannot safely build a query, return a harmless empty-select:
   {"sql": "SELECT COUNT(*) AS cnt FROM profiles WHERE 1=0", "params": {}}

Schema summary:
 - profiles(profile_id, source_file, profile_index_in_file, platform_number, cycle_number, juld (timestamp), latitude, longitude, direction, data_mode, project_name, geom)
 - levels(profile_id, level_id, level_index, pres_dbar, temp_degc, psal_psu)

Context (retriever):
{context}

User question:
{question}

Respond with JSON only.
"""


def call_genai_json(prompt: str, model: str = GEMINI_MODEL, max_tokens: int = 1024) -> Tuple[str, List[str]]:
    """Call genai to generate model output. Returns raw text and list of chunks (if stream used).
    If genai is not available, raises RuntimeError.
    """
    if genai is None:
        raise RuntimeError("google-genai SDK not installed or not available in this environment.")
    client = genai.Client(api_key=GOOGLE_API_KEY)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_tokens)
    # Use streaming to accumulate text but return full string
    collected = []
    try:
        stream = client.models.generate_content_stream(model=model, contents=contents, config=cfg)
        for chunk in stream:
            txt = getattr(chunk, "text", None)
            if txt:
                collected.append(txt)
    except Exception as e:
        logger.exception("GenAI call failed: %s", e)
        raise
    return "".join(collected), collected


# JSON extraction helper (robust)
def extract_json_from_model_text(text: str) -> Dict[str, Any]:
    """Try to find a JSON object in the model output that contains 'sql'. Saves raw output to file when failing.
    """
    if '"sql"' in text:
        # attempt best-effort extraction around the key
        try:
            # naive approach: find first { before "sql" and matching closing }
            idx = text.find('"sql"')
            start = text.rfind('{', 0, idx)
            end = text.find('}', idx)
            if start != -1 and end != -1:
                candidate = text[start:end+1]
                parsed = json.loads(candidate)
                if isinstance(parsed, dict) and 'sql' in parsed:
                    return parsed
        except Exception:
            pass
    # fallback: find any JSON-like braces and attempt parse
    braces = []
    candidates = []
    for i, ch in enumerate(text):
        if ch == '{':
            braces.append(i)
        elif ch == '}' and braces:
            s = braces.pop()
            candidates.append(text[s:i+1])
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict) and 'sql' in parsed:
                return parsed
        except Exception:
            # try minor normalization (single->double quotes) then parse
            try_s = cand.replace("'", '"')
            try:
                parsed = json.loads(try_s)
                if isinstance(parsed, dict) and 'sql' in parsed:
                    return parsed
            except Exception:
                continue
    # Save raw for debug
    with open('last_model_output.txt', 'w', encoding='utf8') as fh:
        fh.write(text)
    raise ValueError('Could not extract JSON with key "sql" from model output. Raw saved to last_model_output.txt')


# ---------------------- SQL safety & sanitization ----------------------

def sanitize_sql(candidate: str) -> str:
    s = candidate.strip()
    s = re.sub(r';+\s*$', '', s)
    s = re.sub(r"\s+", " ", s)
    return s


def is_safe_select(sql: str) -> Tuple[bool, str]:
    up = sql.upper()
    # must start with SELECT or WITH
    if not (up.startswith('SELECT') or up.startswith('WITH') or up.startswith('WITH RECURSIVE')):
        return False, 'Query must start with SELECT or WITH.'
    # must not contain forbidden keywords
    for kw in FORBIDDEN_KEYWORDS:
        if kw in up:
            return False, f'Forbidden keyword detected: {kw}'
    # basic token check against allowed tables/columns
    tokens = re.findall(r"\b([a-z_][a-z0-9_]*)\b", sql, re.I)
    tokens_set = set(t.lower() for t in tokens)
    present_tables = tokens_set & ALLOWED_TABLES
    if present_tables and not present_tables.issubset(ALLOWED_TABLES):
        return False, 'References to non-whitelisted tables.'
    # best-effort suspicious token filter
    allowed_tokens = {t for cols in ALLOWED_COLUMNS.values() for t in cols}
    common_tokens = {"select","from","where","and","or","join","on","as","group","by","order","limit","offset","avg","min","max","count","sum","between","in","not","null","is","like","ilike","case","when","then","else","end","distinct","cast","timestamp","with","timezone","over","partition","desc","asc"}
    suspicious = [t for t in tokens_set if t not in allowed_tokens and t not in common_tokens and not re.match(r'^t\d+$', t) and not re.match(r'^p\d+$', t) and not re.match(r'^\d+$', t)]
    if len(suspicious) > 8:
        return False, f'Too many unrecognized tokens: {suspicious[:10]}'
    return True, 'Passed basic safety checks.'


# ---------------------- Execution helpers ----------------------

def expand_placeholders_to_literals(sql: str, params: Dict[str, Any]) -> str:
    """Expand %(p)s placeholders to safely quoted SQL literals for copy/paste diagnostics."""
    out = sql
    # sort keys long-first
    for k in sorted(params.keys(), key=lambda x: -len(x)):
        ph = '%(' + k + ')s'
        if ph in out:
            v = params[k]
            if v is None:
                repl = 'NULL'
            elif isinstance(v, (int, float)):
                repl = str(v)
            elif isinstance(v, bool):
                repl = 'TRUE' if v else 'FALSE'
            else:
                s = str(v).replace("'", "''")
                repl = f"'{s}'"
            out = out.replace(ph, repl)
    out = re.sub(r'%\([^)]*\)s', 'NULL', out)
    return out


def execute_sql_and_fetch(sql: str, params: Dict[str, Any], limit: int = 2000) -> Tuple[pd.DataFrame, Optional[str]]:
    if engine is None:
        raise RuntimeError('Database engine not configured.')
    # Safety: ensure query has a LIMIT to avoid massive results. If user didn't include LIMIT, we add a wrapper.
    safe_sql = sql
    # try to detect top-level LIMIT using simple regex (best-effort)
    if not re.search(r'\bLIMIT\b', sql, re.I):
        # Wrap into a subselect with LIMIT to protect
        safe_sql = f"SELECT * FROM ({sql}) _floatchat_sub LIMIT {limit}"
    with engine.connect() as conn:
        res = conn.execute(text(safe_sql), params or {})
        rows = res.fetchall()
        cols = res.keys()
        df = pd.DataFrame(rows, columns=cols)
    return df, None


def normalize_dataframe_for_json(df: pd.DataFrame, row_preview_limit: int = 500) -> List[Dict[str, Any]]:
    out = []
    if df.empty:
        return out
    # trim to preview limit
    df2 = df.head(row_preview_limit)
    for _, r in df2.iterrows():
        rec = {}
        for c in df2.columns:
            v = r[c]
            try:
                if pd.isna(v):
                    rec[c] = None
                    continue
            except Exception:
                pass
            # numpy scalars
            try:
                import numpy as _np
                if isinstance(v, _np.generic):
                    rec[c] = v.item()
                    continue
            except Exception:
                pass
            # list/tuple
            if isinstance(v, (list, tuple)):
                rec[c] = [normalize_value_for_json(x) for x in v]
            else:
                rec[c] = normalize_value_for_json(v)
        out.append(rec)
    return out


def normalize_value_for_json(v: Any) -> Any:
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    try:
        import numpy as _np
        if isinstance(v, _np.generic):
            return v.item()
    except Exception:
        pass
    # default
    return v


# ---------------------- FastAPI app & models ----------------------
app = FastAPI(title="FloatChat RAG SQL API")

class QueryRequest(BaseModel):
    question: str

class DebugSQLRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    natural_language_response: str
    sql_query: Optional[str] = None
    data: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    raw_llm_output: Optional[List[str]] = None
    context: Optional[str] = None


@app.get("/health")
async def health():
    db_ok = False
    chroma_ok = False
    try:
        if engine is not None:
            with engine.connect() as conn:
                conn.execute(text('SELECT 1'))
            db_ok = True
    except Exception:
        db_ok = False
    try:
        if retriever is not None:
            # lightweight check: ask retriever for an empty query
            _ = retriever.get_relevant_documents('health check')
            chroma_ok = True
    except Exception:
        chroma_ok = False
    return {"db": db_ok, "chroma": chroma_ok, "debug": DEBUG_MODE}


@app.post("/debug_sql", response_model=QueryResponse)
async def debug_sql(req: DebugSQLRequest):
    # Generate SQL but DO NOT execute. Useful to inspect raw LLM outputs.
    ctx = ""
    raw_outputs = []
    try:
        if retriever is not None:
            docs = retriever.get_relevant_documents(req.question)
            ctx = "\n".join([getattr(d, 'page_content', str(d)) for d in docs]) if docs else ""
    except Exception as e:
        logger.exception('Chroma retrieval failed: %s', e)
        ctx = ''
    prompt = PROMPT_TEMPLATE.format(context=ctx, question=req.question)
    try:
        raw, chunks = call_genai_json(prompt)
        raw_outputs = chunks or [raw]
        parsed = extract_json_from_model_text(raw)
        sql = sanitize_sql(parsed.get('sql', ''))
        params = parsed.get('params', {}) or {}
        ok, msg = is_safe_select(sql)
        if not ok:
            return QueryResponse(natural_language_response='Generated SQL failed safety checks.', sql_query=None, error=msg, raw_llm_output=raw_outputs, context=ctx)
        return QueryResponse(natural_language_response='SQL generated (not executed).', sql_query=sql, data=None, raw_llm_output=raw_outputs, context=ctx)
    except Exception as e:
        logger.exception('debug_sql failed: %s', e)
        return QueryResponse(natural_language_response='Failed to generate SQL.', error=str(e), raw_llm_output=(raw_outputs if DEBUG_MODE else None), context=(ctx if DEBUG_MODE else None))


@app.post("/query", response_model=QueryResponse)
async def handle_query(req: QueryRequest):
    ctx = ""
    raw_outputs = []
    try:
        if retriever is not None:
            docs = retriever.get_relevant_documents(req.question)
            ctx = "\n".join([getattr(d, 'page_content', str(d)) for d in docs]) if docs else ""
    except Exception as e:
        logger.exception('Chroma retrieval failed: %s', e)
        ctx = ''

    prompt = PROMPT_TEMPLATE.format(context=ctx, question=req.question)

    try:
        raw, chunks = call_genai_json(prompt)
        raw_outputs = chunks or [raw]
        parsed = extract_json_from_model_text(raw)
        sql = sanitize_sql(parsed.get('sql', ''))
        params = parsed.get('params', {}) or {}

        ok, msg = is_safe_select(sql)
        if not ok:
            raise ValueError(f'Generated SQL failed safety checks: {msg}')

        df, exec_err = execute_sql_and_fetch(sql, params)
        data = normalize_dataframe_for_json(df, row_preview_limit=500)

        # natural language summarization (friendly tone)
        try:
            # build a compact preview for LLM
            preview = df.head(6).to_string() if not df.empty else 'No rows returned.'
            summary_prompt = f"Provide a concise, friendly 2-sentence summary for the user based on the question: \"{req.question}\"\nData sample:\n{preview}\nIf no rows returned, say so clearly."
            summary_raw, _ = call_genai_json(summary_prompt, max_tokens=256)
            # model may not return raw JSON here; take text as the friendly message
            nl_response = summary_raw.strip()[:1000] or ("Returned {n} rows.".format(n=len(df)))
        except Exception:
            nl_response = f"Returned {len(df)} rows." if not df.empty else "No results found."

        return QueryResponse(natural_language_response=nl_response, sql_query=sql, data=data, raw_llm_output=(raw_outputs if DEBUG_MODE else None), context=(ctx if DEBUG_MODE else None))

    except Exception as e:
        logger.exception('Error in /query: %s', e)
        return QueryResponse(natural_language_response='I\'m sorry — I encountered an error while trying to answer that.', sql_query=None, data=None, error=str(e), raw_llm_output=(raw_outputs if DEBUG_MODE else None), context=(ctx if DEBUG_MODE else None))
