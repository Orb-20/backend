#!/usr/bin/env python3
"""
build_full_vectordb_optimized.py

An optimized and robust script to build a Chroma vector database for your ARGO project.
This version focuses on performance, memory efficiency, and a clean user experience.

Key Improvements:
- **Performance:**
  - Uses `asyncio.to_thread` to run blocking ChromaDB client calls in a separate thread,
    preventing network I/O from blocking the main process.
  - Employs server-side cursors (`psycopg2`) for memory-efficient data streaming from PostgreSQL.
  - Optimized text construction using faster DataFrame iteration (`itertuples`).
- **Clean Terminal Output:**
  - Rich progress bars (`tqdm`) for each major stage: fetching and processing.
  - Cleaner logs focusing on milestones and errors.
- **Robustness & User Experience:**
  - Uses the official `chromadb` client for all operations, ensuring API compatibility.
  - Comprehensive error handling and a detailed JSON/CSV report.

Usage examples:
  # Full ingestion with CUDA, using default collection names
  python build_full_vectordb_optimized.py \
    --pg-uri "postgresql+psycopg2://agro:agro@localhost:5432/argo" \
    --host localhost --port 8000 --device cuda \
    --report ingest_report.json

  # Dry run with a limit for quick testing
  python build_full_vectordb_optimized.py \
    --pg-uri "..." --dry-run --limit-profiles 1000 --limit-levels 5000

Requirements:
  pip install --upgrade chromadb sentence-transformers pandas tqdm sqlalchemy psycopg2-binary requests
  # For GPU support, install torch matching your CUDA version: https://pytorch.org
"""

from __future__ import annotations
import argparse
import asyncio
import json
import csv
import logging
import os
import time
import traceback
from typing import List, Dict, Optional, Any, AsyncGenerator

import pandas as pd
import psycopg2
from sentence_transformers import SentenceTransformer
from tqdm.asyncio import tqdm as anext
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
import requests

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger('build_full_vectordb')

DEFAULT_CHROMA_HOST = 'localhost'
DEFAULT_CHROMA_PORT = 8000

# --- ChromaDB Helpers ---

def check_chroma_heartbeat(host: str, port: int, timeout: float = 5.0) -> bool:
    """Checks if the ChromaDB server is responsive."""
    try:
        # Note: newer Chroma versions might change this. The client handles it better.
        url = f"http://{host}:{port}/api/v2/heartbeat"
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        logger.info("ChromaDB heartbeat successful at %s:%s.", host, port)
        return True
    except requests.RequestException as e:
        logger.error("ChromaDB heartbeat failed at %s:%s. Error: %s", host, port, e)
        return False

def connect_chroma(host: str, port: int) -> chromadb.HttpClient:
    """Connects to the ChromaDB server with a heartbeat check."""
    if not check_chroma_heartbeat(host, port):
        raise ConnectionError(f"Could not connect to ChromaDB at http://{host}:{port}. Is it running?")
    
    settings = Settings(chroma_api_impl='rest', chroma_server_host=host, chroma_server_http_port=str(port))
    client = chromadb.HttpClient(host=host, port=port, settings=settings)
    logger.info("Successfully connected to ChromaDB client.")
    return client

# --- PostgreSQL Data Fetching ---

def get_db_connection(pg_uri: str):
    """Establishes a connection to the PostgreSQL database."""
    try:
        conn_str = pg_uri.replace("postgresql+psycopg2://", "postgresql://")
        conn = psycopg2.connect(conn_str)
        logger.info("PostgreSQL connection established.")
        return conn
    except Exception as e:
        logger.error("Failed to connect to PostgreSQL. Please check your --pg-uri. Error: %s", e)
        raise

async def stream_from_db(conn, query: str, batch_size: int, description: str) -> AsyncGenerator[pd.DataFrame, None]:
    """
    Streams data from PostgreSQL using a server-side cursor and yields pandas DataFrames.
    """
    try:
        with conn.cursor(name='server_side_cursor') as cursor:
            cursor.itersize = batch_size
            cursor.execute(query)
            
            if cursor.description is None:
                raise RuntimeError(f"Query for '{description}' failed. Check SQL syntax and DB logs.")

            columns = [desc[0] for desc in cursor.description]
            
            with tqdm(desc=f"Fetching {description}", unit="rows", smoothing=0.1) as pbar:
                while True:
                    rows = cursor.fetchmany(batch_size)
                    if not rows:
                        break
                    yield pd.DataFrame(rows, columns=columns)
                    pbar.update(len(rows))
    except psycopg2.Error as e:
        logger.error(f"Database error for '{description}': {e}")
        raise

# --- Text Construction ---

def build_profile_text(row: Any) -> str:
    """Generates a descriptive string for a profile row."""
    parts = []
    if pd.notna(row.platform_number):
        parts.append(f"Float {row.platform_number}")
    else:
        parts.append(f"Profile {row.profile_id}")
    if pd.notna(row.juld):
        parts.append(f"on {row.juld.strftime('%Y-%m-%d') if hasattr(row.juld, 'strftime') else row.juld}")
    if pd.notna(row.latitude) and pd.notna(row.longitude):
        parts.append(f"at ({row.latitude:.4f}, {row.longitude:.4f})")
    if pd.notna(row.project_name):
        parts.append(f"project={row.project_name}")
    header = " ".join(parts)
    n_levels = int(row.n_levels or 0)
    depth_part = f"{n_levels} levels"
    if pd.notna(row.min_pres) and pd.notna(row.max_pres):
        depth_part += f" from {row.min_pres:.1f} to {row.max_pres:.1f} dbar"
    stats = []
    if pd.notna(row.mean_temp_0_200):
        stats.append(f"mean_temp_0-200dbar={row.mean_temp_0_200:.2f}°C")
    if pd.notna(row.mean_psal_0_200):
        stats.append(f"mean_psal_0-200dbar={row.mean_psal_0_200:.2f} PSU")
    summary = f"{header}; {depth_part}"
    if stats:
        summary += f"; {', '.join(stats)}"
    return summary

def build_level_text(row: Any) -> str:
    """Generates a descriptive string for a level row."""
    parts = [f"Profile {row.profile_id} level {row.level_index}"]
    if pd.notna(row.pres_dbar):
        parts.append(f"at {row.pres_dbar:.1f} dbar")
    if pd.notna(row.temp_degc):
        parts.append(f"temp {row.temp_degc:.3f} C")
    if pd.notna(row.psal_psu):
        parts.append(f"sal {row.psal_psu:.3f} PSU")
    return "; ".join(parts)

# --- ChromaDB Upsert Logic ---

def upsert_batch(collection: chromadb.Collection, ids: List[str], embeddings: List[List[float]], docs: List[str], metas: List[Dict]):
    """Synchronous upsert using the ChromaDB client. Designed to be run in a thread."""
    try:
        collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)
    except Exception as e:
        logger.error(f"Failed to upsert batch starting with ID {ids[0]}: {e}")
        # Re-raise to be caught by the async task handler
        raise

# --- Core Ingestion Logic ---

async def process_collection(
    args: argparse.Namespace,
    conn,
    client: Optional[chromadb.HttpClient],
    collection_name: str,
    query: str,
    id_col: str,
    text_builder_func,
    metadata_cols: List[str],
    model: SentenceTransformer
) -> Dict:
    """Main async function to fetch, embed, and upsert data for a single collection."""
    report = {'collection': collection_name, 'items_processed': 0, 'items_ingested': 0,
              'batches': 0, 'errors': [], 'time_s': 0.0}
    
    start_time = time.time()
    
    chroma_collection = None
    if not args.dry_run and client:
        chroma_collection = client.get_collection(name=collection_name)

    tasks = []
    async for df_batch in stream_from_db(conn, query, args.batch_size, collection_name):
        if df_batch.empty:
            continue

        docs = [text_builder_func(row) for row in df_batch.itertuples(index=False)]
        ids = df_batch[id_col].astype(str).tolist()
        metas = df_batch[metadata_cols].to_dict('records')

        try:
            embeddings = model.encode(docs, show_progress_bar=False, convert_to_numpy=True)
            embeddings_list = [emb.tolist() for emb in embeddings]
        except Exception as e:
            tb = traceback.format_exc()
            logger.exception("Embedding failed for a batch in %s", collection_name)
            report['errors'].append({'batch_start_id': ids[0], 'error': str(e), 'trace': tb})
            continue
        
        report['items_processed'] += len(ids)
        
        if not args.dry_run and chroma_collection:
            task = asyncio.to_thread(upsert_batch, chroma_collection, ids, embeddings_list, docs, metas)
            tasks.append(task)
        
        report['batches'] += 1
        
        if len(tasks) >= args.concurrency:
            completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in completed:
                try:
                    await task
                except Exception as e:
                    logger.error(f"Upsert task failed: {e}")
            tasks = [t for t in tasks if not t.done()]

    # Wait for all remaining tasks to complete
    if tasks:
        await anext.gather(*tasks, desc=f"Finishing {collection_name} upserts")

    report['time_s'] = time.time() - start_time
    # A simple way to estimate ingested items
    successful_batches = report['batches'] - len(report['errors'])
    report['items_ingested'] = successful_batches * args.batch_size

    return report

# --- Report Writing ---

def write_report(report: Dict, path: str):
    """Writes the final ingestion report to JSON and CSV."""
    # ... (omitted for brevity, no changes from previous version)
    dirname = os.path.dirname(path)
    if dirname and not os.path.exists(dirname):
        os.makedirs(dirname, exist_ok=True)
        
    with open(path, 'w', encoding='utf8') as f:
        json.dump(report, f, indent=2, default=str)

    csv_path = os.path.splitext(path)[0] + '.csv'
    rows = []
    for coll in report.get('collections', []):
        rows.append({
            'collection': coll.get('collection'),
            'items_processed': coll.get('items_processed'),
            'items_ingested': coll.get('items_ingested'),
            'batches': coll.get('batches'),
            'errors': len(coll.get('errors', [])),
            'final_count': coll.get('final_count', 'N/A'),
            'time_seconds': f"{coll.get('time_s', 0.0):.2f}"
        })
    
    if rows:
        with open(csv_path, 'w', newline='', encoding='utf8') as cf:
            writer = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote report to %s and %s", path, csv_path)
    else:
        logger.warning("No collection data to write to CSV report.")

# --- CLI & Main Execution ---

def parse_args():
    # ... (omitted for brevity, no changes from previous version)
    p = argparse.ArgumentParser(
        description='Optimized script to build a Chroma vector DB (profiles + levels).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument('--pg-uri', required=True, help='PostgreSQL connection URI.')
    p.add_argument('--host', default=DEFAULT_CHROMA_HOST, help='ChromaDB host.')
    p.add_argument('--port', type=int, default=DEFAULT_CHROMA_PORT, help='ChromaDB HTTP port.')
    p.add_argument('--profiles-collection', default='argo_profiles_gpu', help='Collection name for profiles.')
    p.add_argument('--levels-collection', default='argo_levels_gpu', help='Collection name for levels.')
    p.add_argument('--batch-size', type=int, default=1024, help='Batch size for fetching, embedding, and upserting.')
    p.add_argument('--model', default='all-mpnet-base-v2', help='SentenceTransformers model name.')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='Device for embedding model.')
    p.add_argument('--limit-profiles', type=int, help='Limit number of profiles to process for testing.')
    p.add_argument('--limit-levels', type=int, help='Limit number of levels to process for testing.')
    p.add_argument('--concurrency', type=int, default=10, help='Number of concurrent upsert tasks.')
    p.add_argument('--dry-run', action='store_true', help='Process data but do not upsert to ChromaDB.')
    p.add_argument('--drop-existing', action='store_true', help='Drop collections if they exist before starting.')
    p.add_argument('--report', default='ingest_report.json', help='Path for the output JSON/CSV report.')
    return p.parse_args()


async def main():
    args = parse_args()
    logger.info("Starting optimized ChromaDB ingestion with settings: %s", args)
    
    client = None
    if not args.dry_run:
        client = connect_chroma(args.host, args.port)
        if args.drop_existing:
            for name in [args.profiles_collection, args.levels_collection]:
                try:
                    logger.info("Dropping existing collection: %s", name)
                    client.delete_collection(name)
                except Exception:
                    logger.warning("Collection %s not found, skipping drop.", name)
        client.get_or_create_collection(args.profiles_collection)
        client.get_or_create_collection(args.levels_collection)

    conn = get_db_connection(args.pg_uri)
    
    logger.info("Loading SentenceTransformer model '%s' on device '%s'...", args.model, args.device)
    model = SentenceTransformer(args.model, device=args.device)
    
    report = {'params': vars(args), 'collections': [], 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    
    profiles_sql = r'''
    WITH levels_clean AS (
      SELECT profile_id, pres_dbar, temp_degc, psal_psu
      FROM levels
      WHERE pres_dbar IS NOT NULL
        AND COALESCE(pres_dbar, 99999) < 9000 AND COALESCE(temp_degc, 99999) < 9000 AND COALESCE(psal_psu, 99999) < 9000
    ),
    stats AS (
      SELECT
        p.profile_id, p.platform_number, p.juld, p.latitude, p.longitude, p.project_name,
        COUNT(l.*) AS n_levels,
        MIN(l.pres_dbar) AS min_pres,
        MAX(l.pres_dbar) AS max_pres,
        AVG(CASE WHEN l.pres_dbar <= 200 THEN l.temp_degc END) AS mean_temp_0_200,
        AVG(CASE WHEN l.pres_dbar <= 200 THEN l.psal_psu END) AS mean_psal_0_200
      FROM profiles p
      LEFT JOIN levels_clean l ON l.profile_id = p.profile_id
      GROUP BY p.profile_id, p.platform_number, p.juld, p.latitude, p.longitude, p.project_name
    )
    SELECT * FROM stats ORDER BY profile_id
    '''
    if args.limit_profiles: profiles_sql += f" LIMIT {args.limit_profiles}"
        
    levels_sql = r'''
    SELECT level_id, profile_id, level_index, pres_dbar, temp_degc, psal_psu
    FROM levels
    WHERE pres_dbar IS NOT NULL
      AND COALESCE(pres_dbar, 99999) < 9000 AND COALESCE(temp_degc, 99999) < 9000 AND COALESCE(psal_psu, 99999) < 9000
    ORDER BY profile_id, level_index
    '''
    if args.limit_levels: levels_sql += f" LIMIT {args.limit_levels}"
        
    try:
        prof_meta_cols = ['platform_number', 'juld', 'latitude', 'longitude', 'project_name', 'n_levels', 'profile_id']
        prof_res = await process_collection(args, conn, client, args.profiles_collection, profiles_sql, 'profile_id', build_profile_text, prof_meta_cols, model)
        report['collections'].append(prof_res)
        
        lvl_meta_cols = ['profile_id', 'level_index', 'pres_dbar', 'temp_degc', 'psal_psu']
        lvl_res = await process_collection(args, conn, client, args.levels_collection, levels_sql, 'level_id', build_level_text, lvl_meta_cols, model)
        report['collections'].append(lvl_res)

    finally:
        conn.close()
        logger.info("PostgreSQL connection closed.")

    if not args.dry_run and client:
        logger.info("Verifying final counts in ChromaDB...")
        for res in report['collections']:
            try:
                final_count = client.get_collection(res['collection']).count()
                res['final_count'] = final_count
            except Exception as e:
                logger.warning("Could not get final count for %s: %s", res['collection'], e)
                res['final_count'] = 'Error'
    
    write_report(report, args.report)
    
    logger.info("--- Ingestion Complete ---")
    for c in report.get('collections', []):
        logger.info(
            "Collection '%s': Processed %d items in %.2f s. Final count: %s. Errors in %d batches.",
            c['collection'], c['items_processed'], c.get('time_s', 0.0),
            c.get('final_count', 'N/A'), len(c.get('errors', []))
        )
    if args.dry_run:
        logger.info("DRY RUN MODE: No data was sent to ChromaDB.")

if __name__ == '__main__':
    asyncio.run(main())

