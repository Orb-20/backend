"""
chroma_floatchat_audit.py
Run: python chroma_floatchat_audit.py
Requires: chromadb (pip install chromadb)
"""
import time
import json
import statistics
from chromadb import HttpClient

CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
COLLECTION_NAME = "floatchat"
REPORT_OUT = "chroma_floatchat_audit_results.json"

def safe_connect():
    try:
        client = HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        return client
    except Exception as e:
        raise SystemExit(f"ERROR: cannot connect to Chroma at {CHROMA_HOST}:{CHROMA_PORT} -> {e}")

def list_collections(client):
    cols = client.list_collections()
    return [c.name for c in cols]

def collection_count(client, name):
    coll = client.get_collection(name)
    return coll.count()

def sample_documents(client, name, limit=5):
    coll = client.get_collection(name)
    res = coll.get(limit=limit)
    return res

def check_vector_dims(client, name, sample_limit=100):
    coll = client.get_collection(name)
    res = coll.get(limit=sample_limit)
    dims = set()
    for md in res.get("metadatas", []):
        if md and isinstance(md, dict) and "vector_dim" in md:
            dims.add(md["vector_dim"])
    return list(dims)

def retrieval_latency_test(client, name, queries, k=3, runs=3):
    coll = client.get_collection(name)
    latencies = []
    examples = []
    for q in queries:
        out = None
        for _ in range(runs):
            t0 = time.time()
            try:
                out = client.query(collections=[name], query_texts=[q], n_results=k)
            except Exception as e:
                out = {"documents":[[]], "ids":[[]]}
            t1 = time.time()
            latencies.append((t1-t0)*1000)
        examples.append({"query": q, "top_docs": out.get("documents", [[]])[0][:k], "top_ids": out.get("ids",[[]])[0][:k]})
    return {"median_ms": statistics.median(latencies) if latencies else None,
            "mean_ms": statistics.mean(latencies) if latencies else None,
            "samples": examples,
            "all_latencies_ms": latencies}

def precision_at_k_manual(client, name, test_cases, k=3):
    coll = client.get_collection(name)
    results = []
    for tc in test_cases:
        try:
            out = client.query(collections=[name], query_texts=[tc["query"]], n_results=k)
            retrieved_ids = out.get("ids", [[]])[0][:k]
        except Exception:
            retrieved_ids = []
        relevant = set(tc.get("relevant_doc_ids", []))
        hits = len(set(retrieved_ids) & relevant)
        precision = hits / k if k>0 else None
        results.append({"query": tc["query"], "precision_at_{}".format(k): precision,
                        "retrieved_ids": retrieved_ids})
    avg = sum(r["precision_at_{}".format(k)] for r in results) / len(results) if results else None
    return {"cases": results, "avg_precision_at_{}".format(k): avg}

def main():
    client = safe_connect()
    report = {}
    report["collections"] = list_collections(client)
    if COLLECTION_NAME not in report["collections"]:
        print(f"ERROR: {COLLECTION_NAME} not found among collections: {report['collections']}")
        return

    report["count"] = collection_count(client, COLLECTION_NAME)
    report["sample_docs"] = sample_documents(client, COLLECTION_NAME, limit=5)
    report["vector_dims_samples"] = check_vector_dims(client, COLLECTION_NAME)

    queries = [
        "What columns are in the levels table?",
        "How are missing values represented?",
        "How to join profiles and levels?"
    ]
    report["retrieval_latency"] = retrieval_latency_test(client, COLLECTION_NAME, queries, k=3, runs=3)

    # Example precision test - replace 'relevant_doc_ids' with actual IDs from your collection for meaningful metrics
    test_cases = [
        {"query": "Which column stores salinity?", "relevant_doc_ids": []}
    ]
    report["precision_at_k"] = precision_at_k_manual(client, COLLECTION_NAME, test_cases, k=3)

    with open(REPORT_OUT, "w", encoding="utf8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Audit finished. Report written to", REPORT_OUT)

if __name__ == "__main__":
    main()
