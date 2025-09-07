# services/api/app.py
from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Import your rag module (make sure services/api/rag.py is importable)
import services.api.rag as rag

import pandas as pd

app = FastAPI(title="FloatChat Visual Designer API (services.api.app)")

# ----------------------------
# Request / Response models
# ----------------------------
class QueryRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None

class QueryResponse(BaseModel):
    natural_language_response: str
    sql_query: Optional[str] = None
    data: Optional[List[Dict[str, Any]]] = None
    stats: Optional[Dict[str, Any]] = None
    plots: Optional[List[Dict[str, Any]]] = None
    diagnostics: Optional[List[str]] = None
    provenance: Optional[List[Dict[str, Any]]] = None
    follow_ups: Optional[List[Dict[str, Any]]] = None
    conversation_id: Optional[str] = None
    error: Optional[str] = None

# ----------------------------
# Utilities
# ----------------------------
def execute_sql_return_df(sql: str) -> pd.DataFrame:
    """Execute SQL using rag.engine and return a DataFrame."""
    if not rag.engine:
        raise RuntimeError("Database engine not configured.")
    try:
        with rag.engine.connect() as conn:
            df = pd.read_sql(rag.text(sql), conn)
        return df
    except Exception as e:
        rag.logger.exception("SQL execution failed: %s", e)
        raise

def df_to_json_rows(df: Optional[pd.DataFrame]) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    return rag.df_to_json(df)

# Small designer to create complementary visuals (in addition to rag.compute_stats_and_plots)
def design_visuals(df: pd.DataFrame, sql: str, question: str) -> List[Dict[str, Any]]:
    """Heuristic plot generator to complement compute_stats_and_plots output."""
    plots: List[Dict[str, Any]] = []
    if df is None or df.empty:
        return plots

    # ensure juld parsed if present
    if 'juld' in df.columns:
        try:
            df['juld'] = pd.to_datetime(df['juld'], errors='coerce')
        except Exception:
            pass

    numeric_cols = df.select_dtypes(include='number').columns.tolist()

    # timeseries if juld present
    if 'juld' in df.columns and numeric_cols:
        # pick up to two highest-variance numeric cols
        try:
            varcols = df[numeric_cols].var().nlargest(2).index.tolist()
        except Exception:
            varcols = numeric_cols[:2]
        for c in varcols:
            sub = df.dropna(subset=['juld', c]).sort_values('juld')
            if sub.empty:
                continue
            plots.append({
                "type": "timeseries",
                "title": f"{c} over time",
                "x": sub['juld'].dt.strftime('%Y-%m-%dT%H:%M:%SZ').tolist(),
                "y": sub[c].tolist(),
                "y_label": c
            })

    # geo scatter if lat/lon present
    if 'latitude' in df.columns and 'longitude' in df.columns:
        geo = df.dropna(subset=['latitude', 'longitude'])
        if not geo.empty:
            color_col = next((c for c in numeric_cols if c not in ['latitude', 'longitude']), None)
            plots.append({
                "type": "scattergeo",
                "title": "Map of points",
                "lat": geo['latitude'].astype(float).tolist(),
                "lon": geo['longitude'].astype(float).tolist(),
                "label": geo.get('profile_id', geo.index).astype(str).tolist(),
                "color": geo[color_col].tolist() if color_col is not None else None,
                "color_label": color_col
            })

    # histograms/boxplots for up to 3 numeric columns
    if numeric_cols:
        for c in numeric_cols[:3]:
            vals = pd.to_numeric(df[c], errors='coerce').dropna().tolist()
            if not vals:
                continue
            plots.append({
                "type": "histogram",
                "title": f"Distribution of {c}",
                "column": c,
                "values": vals,
                "bins": min(50, max(10, int(len(vals) ** 0.5)))
            })
            plots.append({
                "type": "boxplot",
                "title": f"Boxplot of {c}",
                "column": c,
                "values": vals
            })

    # scatter matrix for small-ish datasets
    if len(numeric_cols) >= 2 and len(df) <= 5000:
        subset = numeric_cols[:5]
        matrix_data = df[subset].dropna().to_dict(orient='list')
        if matrix_data and any(matrix_data.values()):
            plots.append({
                "type": "scatter_matrix",
                "title": "Pairwise scatter matrix",
                "columns": subset,
                "data": matrix_data
            })

    return plots

# ----------------------------
# Endpoints
# ----------------------------
@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    # quick health check for DB
    if rag.engine is None:
        raise HTTPException(status_code=503, detail="Database engine not configured on server.")

    # Build context & provenance from retriever if available
    context = ""
    provenance: List[Dict[str, Any]] = []
    if rag.retriever:
        try:
            docs = rag.retriever.get_relevant_documents(question)
            context, provenance = rag.build_context_from_docs(docs)
        except Exception as e:
            rag.logger.warning("Retriever error: %s", e)
            provenance = [{'source': 'schema', 'content': f"Known columns: {', '.join(sorted(rag.CANONICAL_COLUMNS))}"}]
    else:
        provenance = [{'source': 'schema', 'content': f"Known columns: {', '.join(sorted(rag.CANONICAL_COLUMNS))}"}]

    schema = rag.introspect_schema(rag.engine)
    diagnostics: List[str] = []

    # Follow-up short-resolution (if conversation_id provided)
    conv_id = req.conversation_id
    if conv_id:
        # prune stale followups first
        rag._prune_followups()
        entry = rag.FOLLOWUP_STORE.get(conv_id)
        if entry:
            # treat short user words as follow-up actions
            if len(question.split()) <= 3:
                try:
                    resp_follow = rag.handle_followup(conv_id, question, schema, provenance)
                    if resp_follow:
                        # resp_follow is a rag.QueryResponse (pydantic model defined in rag)
                        # Convert to plain dict for response
                        out = {
                            "natural_language_response": resp_follow.natural_language_response,
                            "sql_query": getattr(resp_follow, "sql_query", None),
                            "data": getattr(resp_follow, "data", None),
                            "stats": getattr(resp_follow, "stats", None),
                            "plots": getattr(resp_follow, "plots", None),
                            "diagnostics": getattr(resp_follow, "diagnostics", None),
                            "provenance": getattr(resp_follow, "provenance", None),
                            "follow_ups": getattr(resp_follow, "follow_ups", None),
                            "conversation_id": conv_id
                        }
                        return out
                except Exception as e:
                    rag.logger.exception("Follow-up handling failed: %s", e)
                    # fallthrough to normal processing

    # 1) SQL generation: try LLM, fallback to rule-based
    sql = rag.try_generate_sql_with_llm(context, question)
    if not sql:
        sql, diag = rag.rule_based_translator(question, schema)
        diagnostics.extend(diag or [])

    if not sql:
        return QueryResponse(natural_language_response="Could not generate SQL for your question. Please rephrase.", error="sql_generation_failed")

    # 2) Qualify & validate identifiers
    sql_q, mapping, unknown = rag.qualify_and_validate(sql, schema)
    if mapping:
        diagnostics.append(f"Applied mappings: {mapping}")
    if unknown:
        unknown_filtered = [u for u in unknown if u.lower() not in rag.SAFE_IDENTIFIERS and u.lower() not in rag.MONTHS]
        if unknown_filtered:
            return QueryResponse(
                natural_language_response=f"Unrecognized identifiers: {unknown_filtered}. Please use known columns or check /help.",
                sql_query=sql_q,
                error=f"Unknown: {unknown_filtered}",
                diagnostics=diagnostics,
                provenance=provenance
            )

    # 3) Ensure JOIN to levels when measurement variables are used
    needs_levels = any(col in sql_q.lower() for col in ["levels.temp_degc", "levels.psal_psu", "levels.pres_dbar", "levels.level_index"])

    if needs_levels and "join levels" not in sql_q.lower():
    # Prefer to replace the first FROM ... occurrence; handle common variants
        if re.search(r"(?i)\bFROM\s+profiles\b", sql_q):
            sql_q = re.sub(r"(?i)\bFROM\s+profiles\b", "FROM profiles JOIN levels ON profiles.profile_id = levels.profile_id", sql_q, count=1)
    else:
        # Fallback: if FROM profiles not found, append a JOIN directly after FROM <table>
        sql_q = re.sub(r"(?i)\bFROM\s+([a-zA-Z0-9_\.]+)", lambda m: f"FROM {m.group(1)} JOIN levels ON {m.group(1)}.profile_id = levels.profile_id", sql_q, count=1)
    diagnostics.append("Added JOIN levels ON profiles.profile_id = levels.profile_id")


    # 4) Clamp date ranges to available DB data
    try:
        min_juld, max_juld = rag.get_juld_range(rag.engine)
        if min_juld and max_juld:
            m = rag.re.search(r"profiles\.juld\s*>=\s*'([^']+)'\s*AND\s*profiles\.juld\s*<\s*'([^']+)'", sql_q)
            if m:
                start, end = m.group(1), m.group(2)
                if end <= min_juld or start >= max_juld:
                    diagnostics.append(f"Requested dates ({start} to {end}) fall outside available range ({min_juld} to {max_juld}). Restricting to available range.")
                    sql_q = rag.re.sub(r"profiles\.juld\s*>=\s*'[^']+'\s*AND\s*profiles\.juld\s*<\s*'[^']+'", f"profiles.juld >= '{min_juld}' AND profiles.juld < '{max_juld}'", sql_q)
                else:
                    clamped_start = max(start, min_juld)
                    clamped_end = min(end, max_juld)
                    if clamped_start != start or clamped_end != end:
                        diagnostics.append(f"Clamped date range to available data ({min_juld} to {max_juld}).")
                        sql_q = rag.re.sub(r"profiles\.juld\s*>=\s*'[^']+'\s*AND\s*profiles\.juld\s*<\s*'[^']+'", f"profiles.juld >= '{clamped_start}' AND profiles.juld < '{clamped_end}'", sql_q)
    except Exception:
        rag.logger.exception("Date clamping failed.")

    # 5) Inject missing-value filters (e.g., treat >MISSING_THRESHOLD as null)
    filtered_sql = rag.inject_missing_filters(sql_q)
    if not rag.is_safe_select(filtered_sql):
        return QueryResponse(natural_language_response="Generated SQL failed safety checks.", sql_query=filtered_sql, error="safety_failed")

    # 6) Execute SQL
# 6) Execute SQL
    try:
        print("FINAL SQL:", filtered_sql)  # <-- add this
        df = execute_sql_return_df(filtered_sql)
    except Exception as e:
        return QueryResponse(natural_language_response=f"There was an error executing the query: {e}", sql_query=filtered_sql, error=str(e), diagnostics=diagnostics, provenance=provenance)

# 7) Post-processing: stats + plots (IMPROVED LOGIC)
    plots: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    
    # Step 7.1: Prioritize specific plot requests like "plot temp vs pressure"
    try:
        specific_plots = rag.build_plot_specs_from_question(
            question, df, filtered_sql=filtered_sql, engine_local=rag.engine
        )
        if specific_plots:
            plots.extend(specific_plots)
            # If we found a specific plot, we can assume the stats from the original df are relevant
            stats, _ = rag.compute_stats_and_plots(df)

    except Exception as e:
        rag.logger.exception("build_plot_specs_from_question failed: %s", e)
        # Ensure stats is initialized even if plotting fails
        stats, _ = rag.compute_stats_and_plots(df)


    # Step 7.2: If no specific plots were made, fall back to general-purpose plots
    if not plots:
        try:
            # Note: compute_stats_and_plots returns (stats, plots)
            stats, compute_plots = rag.compute_stats_and_plots(df)
            if compute_plots:
                plots.extend(compute_plots)
        except Exception as e:
            rag.logger.exception("compute_stats_and_plots failed: %s", e)

        try:
            designer_plots = design_visuals(df, filtered_sql, question)
            if designer_plots:
                plots.extend(designer_plots)
        except Exception as e:
            rag.logger.exception("design_visuals failed: %s", e)

    # Step 7.3: Deduplicate all generated plots to be safe
    final_plots: List[Dict[str, Any]] = []
    seen = set()
    for p in plots:
        # Use a hashable representation of the plot dict for deduplication
        h = json.dumps(p, sort_keys=True, default=str)
        if h not in seen:
            seen.add(h)
            final_plots.append(p)

    # 8) Polished natural language summary
    try:
        polished = rag.generate_polished_answer(question, df, filtered_sql, provenance, diagnostics)
    except Exception:
        rag.logger.exception("generate_polished_answer failed")
        polished = "Query executed. See results."

    # 9) Follow-ups: persist options for conversation chaining
    follow_options = rag.build_followup_options(filtered_sql, question, df)
    conv_id = req.conversation_id or str(uuid4())
    try:
        rag.store_followups(conv_id, filtered_sql, sql_q, follow_options)
    except Exception:
        rag.logger.exception("store_followups failed")

    # 10) Return structured response matching frontend expectations
    return QueryResponse(
        natural_language_response=polished,
        sql_query=filtered_sql,
        data=df_to_json_rows(df),
        stats=stats,
        plots=final_plots, # Use the new, prioritized list of plots
        diagnostics=diagnostics,
        provenance=provenance,
        follow_ups=follow_options,
        conversation_id=conv_id
    )

@app.post("/query/dry", response_model=QueryResponse)
async def dry_run(req: QueryRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    # Build context & provenance
    context = ""
    provenance: List[Dict[str, Any]] = []
    if rag.retriever:
        try:
            docs = rag.retriever.get_relevant_documents(question)
            context, provenance = rag.build_context_from_docs(docs)
        except Exception as e:
            rag.logger.warning("Retriever error (dry-run): %s", e)
            provenance = [{'source': 'schema', 'content': f"Known columns: {', '.join(sorted(rag.CANONICAL_COLUMNS))}"}]
    else:
        provenance = [{'source': 'schema', 'content': f"Known columns: {', '.join(sorted(rag.CANONICAL_COLUMNS))}"}]

    schema = rag.introspect_schema(rag.engine)
    diagnostics: List[str] = []

    sql = rag.try_generate_sql_with_llm(context, question)
    if not sql:
        sql, diag = rag.rule_based_translator(question, schema)
        diagnostics.extend(diag or [])

    sql_q, mapping, unknown = rag.qualify_and_validate(sql, schema)
    if mapping:
        diagnostics.append(f"Applied mappings: {mapping}")
    if unknown:
        diagnostics.append(f"Unknown identifiers: {unknown}")

    filtered_sql = rag.inject_missing_filters(sql_q)

    # attempt to create basic plot specs from the SQL without executing by heuristics:
    # (we keep this minimal; frontend will simply render empty if none)
    plots = []

    return QueryResponse(
        natural_language_response="Dry-run: generated SQL (not executed).",
        sql_query=filtered_sql,
        data=[],
        stats={},
        plots=plots,
        diagnostics=diagnostics,
        provenance=provenance
    )

@app.get("/health")
def health():
    status = {"status": "ok", "message": "FloatChat Visual Designer API healthy."}
    msgs: List[str] = []
    ok = True
    if rag.engine is None:
        ok = False
        msgs.append("DB engine not configured.")
    else:
        try:
            schema = rag.introspect_schema(rag.engine)
            # quick DB ping
            with rag.engine.connect() as conn:
                conn.execute(rag.text("SELECT 1"))
        except Exception as e:
            ok = False
            msgs.append(f"DB ping failed: {e}")

    if not ok:
        return {"status": "error", "message": "; ".join(msgs)}
    return status
