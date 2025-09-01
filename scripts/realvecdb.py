#!/usr/bin/env python
"""
seed_chroma.py

Purpose
-------
Create a *small, focused* Chroma vector collection containing **schema descriptions**,
**column glossaries**, **table relationships**, and **example SQL templates** for your
FloatChat / Argo pipeline.

Design goals
------------
- Keep Chroma small and fast (no row-level embeddings)
- Optionally introspect a Postgres database to auto-generate accurate column docs
- Idempotent: can re-run safely (use --force to wipe & recreate)
- Robust error handling and helpful logs
- Works offline using sentence-transformers; GPU used when available

Usage
-----
1) Fill `.env` with your settings (example keys below) or export env vars:
   POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD
   CHROMA_SERVER_HOST, CHROMA_SERVER_HTTP_PORT, CHROMA_COLLECTION, EMBED_MODEL

2) Install dependencies (recommended in a virtualenv):
   pip install chromadb sentence-transformers torch psycopg2-binary python-dotenv tqdm

3) Run:
   python seed_chroma.py            # seed using auto-introspection if Postgres is reachable
   python seed_chroma.py --force    # drop existing collection and recreate

Notes
-----
- If Postgres is unreachable, the script will still seed sensible, hand-authored
  schema & examples for common ARGO column names (psal, temp, pres, latitude, ...).
- This script intentionally does NOT embed every ARGO row. Keep Chroma as the
  "knowledge/schema" layer only.
"""

import argparse
import os
import sys
import traceback
import uuid
from typing import List, Dict, Tuple

from dotenv import load_dotenv

# Load optional DB introspection if available
try:
    import psycopg2
    import psycopg2.extras
    HAS_PSYCOPG2 = True
except Exception:
    HAS_PSYCOPG2 = False

try:
    import chromadb
    HAS_CHROMADB = True
except Exception:
    HAS_CHROMADB = False

try:
    import torch
    from sentence_transformers import SentenceTransformer
    HAS_SENTE = True
except Exception:
    HAS_SENTE = False

from tqdm import tqdm

# --- Environment / Defaults ---
load_dotenv()

CHROMA_HOST = os.getenv("CHROMA_SERVER_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_SERVER_HTTP_PORT", "8000"))
BASE_COLLECTION = os.getenv("CHROMA_COLLECTION", "floatchat_knowledge")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# Postgres (optional auto-introspection)
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "argo")
PG_USER = os.getenv("POSTGRES_USER", "agro")
PG_PASS = os.getenv("POSTGRES_PASSWORD", "agro")

# Small utilities
COMMON_AROG_COLUMNS = [
    ("profile_id", "primary key identifying profile"),
    ("platform_number", "ARGO float platform identifier"),
    ("cycle_number", "cycle or cast number"),
    ("juld", "timestamp of the profile in UTC"),
    ("latitude", "decimal degrees north"),
    ("longitude", "decimal degrees east"),
    ("direction", "A=ascending, D=descending"),
    ("pres_dbar", "pressure in decibars (approx depth)"),
    ("temp_degc", "in-situ temperature in °C"),
    ("psal_psu", "practical salinity (PSU)"),
]

# --- Helpers ---

def log(*args, **kwargs):
    print(*args, **kwargs)


def get_chroma_client(host: str, port: int):
    if not HAS_CHROMADB:
        raise RuntimeError("chromadb package not installed. `pip install chromadb`")
    try:
        client = chromadb.HttpClient(host=host, port=port)
        client.heartbeat()
        return client
    except Exception as e:
        raise RuntimeError(f"Failed to connect to ChromaDB server at {host}:{port} - {e}")


def ensure_collection(client, name: str, force: bool = False):
    # Use get_or_create_collection for idempotency
    try:
        if force:
            try:
                client.delete_collection(name)
                log(f"Deleted existing collection '{name}'.")
            except Exception:
                # Some Chroma versions may not have delete_collection; ignore if missing
                pass
        coll = client.get_or_create_collection(name=name)
        return coll
    except Exception as e:
        raise RuntimeError(f"Failed to create/get collection '{name}': {e}")


# --- Postgres introspection (optional) ---

def introspect_postgres_tables(conn) -> Dict[str, List[Tuple[str, str]]]:
    """Return a dict of table -> list of (column_name, data_type)."""
    tables = {}
    with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public' AND table_type='BASE TABLE'
            """
        )
        all_tables = [r[0] for r in cur.fetchall()]
        for t in all_tables:
            cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = %s",
                (t,)
            )
            cols = [(r[0], r[1]) for r in cur.fetchall()]
            tables[t] = cols
    return tables


def generate_docs_from_schema(schema: Dict[str, List[Tuple[str, str]]]) -> List[Dict]:
    docs = []
    # Table-level descriptions
    for tbl, cols in schema.items():
        docs.append({
            "id": f"table:{tbl}",
            "doc": f"Table '{tbl}' with columns: {', '.join([c for c,_ in cols])}.",
            "meta": {"table": tbl}
        })
        # Column-level descriptions
        for col, dtype in cols:
            meaning = ""
            # simple heuristic mappings
            cname = col.lower()
            if "psal" in cname or "sal" in cname:
                meaning = "practical salinity (PSU)"
            elif cname in ("temp", "temp_degc", "temperature") or "temp" in cname:
                meaning = "in-situ temperature in degC"
            elif "pres" in cname or "depth" in cname:
                meaning = "pressure in decibars (approx depth)"
            elif cname in ("latitude", "lon", "longitude"):
                meaning = "geographic coordinate"
            elif cname in ("juld", "date", "time"):
                meaning = "timestamp (UTC)"
            elif "profile" in cname:
                meaning = "profile identifier or metadata"

            desc = f"Column '{col}' ({dtype})."
            if meaning:
                desc += f" Typical meaning: {meaning}."

            docs.append({
                "id": f"col:{tbl}:{col}",
                "doc": desc,
                "meta": {"table": tbl, "column": col, "dtype": dtype}
            })

    # Relationship heuristics
    # If both 'profiles' and 'levels' exist, add a join example
    if 'profiles' in schema and 'levels' in schema:
        docs.append({
            "id": "rel:profiles_levels",
            "doc": "Join example: levels.profile_id joins profiles.profile_id. Use this to retrieve depth-level measurements for a given profile.",
            "meta": {"relationship": "profiles-levels"}
        })
    return docs


# --- Fallback static docs when Postgres not available ---

def static_schema_docs() -> List[Dict]:
    docs = []
    docs.append({
        "id": "schema_overview",
        "doc": "ARGO dataset: profiles (metadata per cast) and levels (depth measurements linked by profile_id).",
        "meta": {"source": "static"}
    })
    for col, meaning in COMMON_AROG_COLUMNS:
        docs.append({
            "id": f"col:static:{col}",
            "doc": f"Column '{col}'. Typical meaning: {meaning}.",
            "meta": {"column": col}
        })
    docs.append({
        "id": "rel:profiles_levels",
        "doc": "Join example: levels.profile_id joins profiles.profile_id. Use this to fetch measurements for profiles.",
        "meta": {"relationship": "profiles-levels"}
    })

    # SQL templates
    docs.append({
        "id": "sql:example_profile_salinity",
        "doc": "SQL example: SELECT p.profile_id, p.juld, p.latitude, p.longitude, l.pres_dbar, l.psal_psu FROM profiles p JOIN levels l ON p.profile_id = l.profile_id WHERE p.latitude BETWEEN -2 AND 2 AND p.juld BETWEEN '2023-03-01' AND '2023-03-31';",
        "meta": {"type": "sql_template"}
    })
    return docs


# --- Embedding + Upsert ---

def load_embedding_model(model_name: str):
    if not HAS_SENTE:
        raise RuntimeError("sentence-transformers (and torch) are required. `pip install sentence-transformers torch`")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f"Loading embedding model '{model_name}' on device {device}...")
    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}")
    return model


def embed_documents(model, docs: List[Dict], batch_size: int = 64) -> Tuple[List[str], List[List[float]], List[Dict]]:
    texts = [d['doc'] for d in docs]
    ids = [d.get('id', str(uuid.uuid4())) for d in docs]
    metadatas = [d.get('meta', {}) for d in docs]
    embeddings = []

    # encode in batches and show a small progress bar
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        emb = model.encode(batch, show_progress_bar=False, batch_size=batch_size)
        # Some models return numpy arrays; convert to list of lists
        embeddings.extend([e.tolist() if hasattr(e, 'tolist') else list(e) for e in emb])
    return ids, embeddings, metadatas


def upsert_to_chroma(collection, ids: List[str], embeddings: List[List[float]], documents: List[str], metadatas: List[Dict]):
    # collection.add or upsert - HttpClient collections expose upsert
    try:
        collection.add(documents=documents, embeddings=embeddings, ids=ids, metadatas=metadatas)
    except Exception:
        # Some versions expose upsert instead
        try:
            collection.upsert(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids)
        except Exception as e:
            raise RuntimeError(f"Failed to add/upsert documents to Chroma: {e}")


# --- Main ---

def main(force: bool = False):
    log("=== seed_chroma: starting ===")

    # 1) Connect to Chroma
    client = None
    try:
        client = get_chroma_client(CHROMA_HOST, CHROMA_PORT)
        log("Connected to ChromaDB server.")
    except Exception as e:
        log("ERROR: ", e)
        traceback.print_exc()
        sys.exit(1)

    coll = None
    try:
        coll = ensure_collection(client, BASE_COLLECTION, force=force)
        log(f"Using collection: {BASE_COLLECTION}")
    except Exception as e:
        log("ERROR creating collection:", e)
        traceback.print_exc()
        sys.exit(1)

    # 2) Try Postgres introspection if psycopg2 available
    docs = []
    used_postgres = False
    if HAS_PSYCOPG2:
        try:
            conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASS)
            log("Connected to Postgres - performing schema introspection...")
            schema = introspect_postgres_tables(conn)
            docs = generate_docs_from_schema(schema)
            used_postgres = True
            conn.close()
            log(f"Introspected {len(schema)} tables from Postgres.")
        except Exception as e:
            log("Warning: Postgres introspection failed:", e)
            traceback.print_exc()
            log("Falling back to static docs.")
            docs = static_schema_docs()
    else:
        log("psycopg2 not installed or unavailable; using static schema docs.")
        docs = static_schema_docs()

    # 3) Add a few high-quality hand-authored docs and SQL templates
    extras = [
        {
            "id": "glossary:psal",
            "doc": "psal_psu or psal commonly stores practical salinity (unit: PSU). In queries you can use psal_psu or psal depending on your schema.",
            "meta": {"topic": "glossary"}
        },
        {
            "id": "glossary:pres",
            "doc": "pres_dbar contains pressure in decibars which approximates water column depth. Use it to filter by depth (e.g., pres_dbar BETWEEN 0 AND 1000).",
            "meta": {"topic": "glossary"}
        },
        {
            "id": "sql:template_join_profiles_levels",
            "doc": (
                "Typical join: SELECT p.profile_id, p.juld, p.latitude, p.longitude, l.pres_dbar, l.psal_psu "
                "FROM profiles p JOIN levels l ON p.profile_id = l.profile_id WHERE p.latitude BETWEEN -2 AND 2 "
                "AND p.juld BETWEEN '<START_DATE>' AND '<END_DATE>'"
            ),
            "meta": {"type": "sql_template"}
        }
    ]
    docs.extend(extras)

    # Remove duplicates by id (keep first)
    seen = set()
    unique_docs = []
    for d in docs:
        if d['id'] in seen:
            continue
        seen.add(d['id'])
        unique_docs.append(d)

    docs = unique_docs

    if len(docs) == 0:
        log("No documents to embed. Exiting.")
        return

    # 4) Load embedding model
    try:
        model = load_embedding_model(EMBED_MODEL)
    except Exception as e:
        log("ERROR loading embedding model:", e)
        traceback.print_exc()
        sys.exit(1)

    # 5) Prepare payloads
    ids, embeddings, metadatas = embed_documents(model, docs, batch_size=64)
    documents = [d['doc'] for d in docs]

    # 6) Upsert to Chroma
    try:
        upsert_to_chroma(coll, ids, embeddings, documents, metadatas)
    except Exception as e:
        log("ERROR upserting to Chroma:", e)
        traceback.print_exc()
        sys.exit(1)

    # 7) Report
    log("\n--- Done seeding Chroma ---")
    try:
        count = coll.count()
        log(f"Collection '{BASE_COLLECTION}' contains approximately {count} entries.")
    except Exception:
        log("Seed complete. (Could not fetch collection.count() - your Chroma version may not expose it.)")

    # Show a few seeded documents
    log("\nSample documents seeded:")
    for i, d in enumerate(docs[:8]):
        log(f"[{i+1}] id={d['id']}, preview={d['doc'][:200].replace('\n',' ')}")

    log("=== seed_chroma: finished ===")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Seed Chroma with ARGO schema & SQL examples (no row-level embeddings).')
    parser.add_argument('--force', action='store_true', help='Delete and recreate the Chroma collection before seeding')
    args = parser.parse_args()
    try:
        main(force=args.force)
    except Exception as e:
        log('Fatal error:', e)
        traceback.print_exc()
        sys.exit(1)
