#!/usr/bin/env python3
"""
build_embeddings.py

Memory-efficient, robust embedding builder for ARGO parquet datasets -> ChromaDB.
Features:
 - Streams parquet/csv by row-groups / chunks to avoid OOM
 - Converts numeric ARGO rows to human-readable text for embedding
 - Resume capability via resume_progress.json (skip already-embedded ids)
 - Safe batching, progress bars, and error handling
 - Optional --reset-resume flag to start fresh

Usage (example):
  # inside api container (recommended):
  python scripts/build_embeddings.py \
    --data-path data/interim \
    --collection floatchat \
    --host chroma \
    --port 8000 \
    --embed-model all-MiniLM-L6-v2 \
    --batch-size 512 \
    --file-chunk-size 100000 \
    --verbose

"""

import os
import argparse
import json
import glob
import gc
from typing import List, Dict, Any

import tqdm
import torch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import chromadb
from sentence_transformers import SentenceTransformer


def stream_parquet_row_groups(path: str):
    """Yield pandas.DataFrame per row-group from a Parquet file."""
    try:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            yield pf.read_row_group(rg).to_pandas()
    except Exception:
        # fallback to pandas (may load whole file)
        yield pd.read_parquet(path)


def stream_csv_chunks(path: str, chunk_size: int = 100_000):
    for chunk in pd.read_csv(path, chunksize=chunk_size, on_bad_lines="warn"):
        yield chunk


def row_to_text_generic(row: Dict[str, Any]) -> str:
    """Convert a row (dict-like) to a concise natural-language sentence.

    Prioritizes common ARGO fields but falls back to joining values.
    """
    # Keys to try (common names across different pipelines)
    keys = {k.lower(): k for k in row.keys()}

    def get(klist):
        for k in klist:
            if k in keys:
                val = row[keys[k]]
                if pd.isna(val):
                    continue
                return val
        return None

    parts = []

    platform = get(["platform_number", "platform", "wmo_id", "float_id", "platformnumber"]) or get(["id"]) or None
    time = get(["date", "time", "timestamp", "datetime"]) or None
    lat = get(["latitude", "lat"]) or None
    lon = get(["longitude", "lon", "long"]) or None

    if platform is not None:
        parts.append(f"Float {platform}")
    if time is not None:
        parts.append(f"on {str(time)}")
    if lat is not None and lon is not None:
        parts.append(f"at ({float(lat):.4f}, {float(lon):.4f})")

    # measurement fields
    temp = get(["temperature", "temp", "t"])
    sal = get(["salinity", "psal", "s"])
    pres = get(["pressure", "pres", "p"])
    depth = get(["depth"]) or pres

    measures = []
    if temp is not None:
        measures.append(f"temperature {float(temp):.2f} °C")
    if sal is not None:
        measures.append(f"salinity {float(sal):.3f}")
    if pres is not None:
        measures.append(f"pressure {float(pres):.2f} dbar")

    if measures:
        parts.append("measured " + ", ".join(measures))

    # if we already have a reasonable sentence, return it
    if parts:
        return " ".join(parts)

    # fallback: join non-null columns up to a limited length
    fallback_parts = []
    for k, v in row.items():
        if pd.isna(v):
            continue
        # skip huge objects
        s = str(v)
        if len(s) > 200:
            s = s[:200]
        fallback_parts.append(f"{k}:{s}")
        if len(fallback_parts) >= 8:
            break
    return " ".join(fallback_parts) or "empty_row"


def chunked_iterable(lst: List[Any], n: int):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def load_resume(resume_path: str) -> set:
    if os.path.exists(resume_path):
        try:
            with open(resume_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return set(data)
        except Exception:
            pass
    return set()


def save_resume(resume_path: str, done_ids: set):
    with open(resume_path, "w", encoding="utf-8") as f:
        json.dump(list(done_ids), f)


def process_file(path: str, collection, model: SentenceTransformer, batch_size: int, resume_set: set, resume_path: str, verbose: bool):
    total_added = 0

    ext = path.lower()
    if ext.endswith(".parquet"):
        streamer = stream_parquet_row_groups(path)
    elif ext.endswith(".csv"):
        streamer = stream_csv_chunks(path)
    else:
        if verbose:
            print(f"Skipping unsupported file: {path}")
        return 0

    for df in streamer:
        if df is None or len(df) == 0:
            continue

        # create doc ids using a stable combination of an existing id column if present, else index+filename
        id_col = None
        for candidate in ["platform_number", "platform", "wmo_id", "float_id", "id", "index", "profile_id", "profile"]:
            if candidate in df.columns:
                id_col = candidate
                break

        # normalize column names to strings
        df = df.reset_index(drop=True)

        # build doc texts & ids
        docs = []
        ids = []
        metadatas = []

        for idx, row_series in df.iterrows():
            row = row_series.to_dict()

            if id_col is not None:
                base_id = str(row.get(id_col, ""))
            else:
                base_id = str(idx)

            doc_id = f"{base_id}_{os.path.basename(path)}"
            if doc_id in resume_set:
                continue

            text = row_to_text_generic(row)
            docs.append(text)
            ids.append(doc_id)
            # store a compact metadata dictionary (only non-null and short fields)
            md = {}
            for k, v in row.items():
                if pd.isna(v):
                    continue
                s = str(v)
                if len(s) > 400:
                    s = s[:400]
                md[k] = s
            metadatas.append(md)

        if not ids:
            if verbose:
                print(f"✅ No new docs in this chunk of {os.path.basename(path)}, skipping.")
            continue

        # embed & push to Chroma in batches
        for batch_ids in chunked_iterable(list(range(len(ids))), batch_size):
            i0, i1 = batch_ids[0], batch_ids[-1] + 1
            batch_docs = docs[i0:i1]
            batch_ids_list = [ids[i] for i in range(i0, i1)]
            batch_metadatas = metadatas[i0:i1]

            # create embeddings
            try:
                with torch.inference_mode():
                    embs = model.encode(batch_docs, show_progress_bar=False)
                    # ensure list of lists
                    if isinstance(embs, np.ndarray):
                        embs = embs.tolist()
            except Exception as e:
                print(f"❌ Embedding generation failed for batch {i0}:{i1} - {e}")
                gc.collect()
                continue

            # add to collection
            try:
                collection.add(ids=batch_ids_list, documents=batch_docs, embeddings=embs, metadatas=batch_metadatas)
                # update resume and counters
                for did in batch_ids_list:
                    resume_set.add(did)
                save_resume(resume_path, resume_set)
                total_added += len(batch_ids_list)
                if verbose:
                    print(f"➕ Added {len(batch_ids_list)} docs to Chroma (total_added={total_added})")
            except Exception as e:
                print(f"❌ Error adding to Chroma for batch {i0}:{i1} - {e}")
                # don't abort: continue with next batch
                continue

            # memory cleanup
            del embs
            gc.collect()

    return total_added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True, help="Directory with parquet/csv files")
    parser.add_argument("--collection", required=True, help="Chroma collection name")
    parser.add_argument("--host", default="localhost", help="Chroma host (use 'chroma' inside Docker)")
    parser.add_argument("--port", type=int, default=8000, help="Chroma port")
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2", help="SentenceTransformer model")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for embedding generation")
    parser.add_argument("--file-chunk-size", type=int, default=100_000, help="CSV chunk size")
    parser.add_argument("--resume-file", default="resume_progress.json", help="Resume JSON file path")
    parser.add_argument("--reset-resume", action="store_true", help="Delete resume file and start fresh")
    parser.add_argument("--reset", action="store_true", help="Drop collection before re-embedding")
    parser.add_argument("--preview", type=int, default=0, help="If >0, only process this many rows total (test run)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # reset resume if requested
    if args.reset_resume and os.path.exists(args.resume_file):
        os.remove(args.resume_file)
        print("🔁 Resume file removed; starting fresh.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"⚡ Using device: {device}")

    # connect to chroma
    try:
        client = chromadb.HttpClient(host=args.host, port=args.port)
        client.heartbeat()
        # optionally drop the collection if requested
        if args.reset:
            try:
                client.delete_collection(args.collection)
                print(f"✅ Dropped existing collection '{args.collection}'.")
            except Exception as e:
                print(f"⚠️ Could not drop collection '{args.collection}': {e}")
        collection = client.get_or_create_collection(name=args.collection)
        print(f"✅ Connected to Chroma at {args.host}:{args.port}, collection = {args.collection}")
    except Exception as e:
        print(f"❌ Could not connect to ChromaDB at {args.host}:{args.port}. Error: {e}")
        return


    # load model
    print(f"⚡ Loading embedding model: {args.embed_model} on {device.upper()}")
    model = SentenceTransformer(args.embed_model, device=device)

    # load resume progress
    resume_set = load_resume(args.resume_file)
    if resume_set:
        print(f"🔄 Resuming, {len(resume_set)} docs already processed.")

    # collect files
    files = sorted(glob.glob(os.path.join(args.data_path, "*.parquet")) + glob.glob(os.path.join(args.data_path, "*.csv")))
    if not files:
        print(f"❌ No .parquet or .csv files found in {args.data_path}")
        return

    total_new = 0
    processed_rows = 0

    for f in files:
        print(f"📂 Processing file: {f}")
        added = process_file(f, collection, model, args.batch_size, resume_set, args.resume_file, args.verbose)
        total_new += added
        if args.preview and processed_rows >= args.preview:
            break

    print(f"\n🎉 Finished embedding {total_new} new docs.")
    try:
        print(f"📈 Total docs in collection '{args.collection}': {collection.count()}")
    except Exception:
        print("📈 Could not fetch collection count (maybe collection does not support count)")


if __name__ == "__main__":
    main()
