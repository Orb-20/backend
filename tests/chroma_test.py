#!/usr/bin/env python3
"""
scripts/dump_chroma.py

Full inspection of Chroma collection:
 - List collections
 - Show collection size
 - Dump first N docs (text + metadata)
 - Run a few diagnostic queries and show top retrieved docs

Usage:
  python scripts/dump_chroma.py
"""

import os
import chromadb
from chromadb.config import Settings

# Env-driven config
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost").strip('"').strip("'")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "floatchat")

# Number of docs to show
DOC_LIMIT = int(os.getenv("DUMP_DOC_LIMIT", "20"))

def main():
    print(f"[info] Connecting to Chroma at {CHROMA_HOST}:{CHROMA_PORT}")
    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
        settings=Settings(
            chroma_api_impl="rest",
            chroma_server_host=CHROMA_HOST,
            chroma_server_http_port=CHROMA_PORT,
        ),
    )
    client.heartbeat()
    print("[ok] Chroma heartbeat successful")

    collections = client.list_collections()
    print(f"[info] Available collections: {[c.name for c in collections]}")

    if COLLECTION_NAME not in [c.name for c in collections]:
        print(f"[error] Collection '{COLLECTION_NAME}' not found.")
        return

    col = client.get_collection(COLLECTION_NAME)
    size = col.count()
    print(f"[ok] Collection '{COLLECTION_NAME}' has {size} documents")

    # Dump first N documents
    if size > 0:
        print(f"\n[info] Showing first {min(DOC_LIMIT, size)} documents...")
        results = col.get(include=["documents", "metadatas"], limit=DOC_LIMIT)
        for i, doc in enumerate(results["documents"]):
            print(f"\n--- Document {i+1} ---")
            print("Text:", (doc[:500] + "...") if len(doc) > 500 else doc)
            print("Metadata:", results["metadatas"][i])

    # Diagnostic queries
    test_queries = [
        "average salinity in Jan 2022",
        "maximum temperature in March 2021",
        "oxygen levels in Arabian Sea",
        "profile locations near 10N 70E",
    ]
    for q in test_queries:
        print(f"\n[test] Query: {q}")
        res = col.query(query_texts=[q], n_results=3)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        for idx, doc in enumerate(docs):
            print(f"  {idx+1}. Text: {(doc[:200] + '...') if len(doc) > 200 else doc}")
            print(f"     Metadata: {metas[idx]}")

if __name__ == "__main__":
    main()
