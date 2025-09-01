# scripts/build_embeddings_chroma.py
import os
import time
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sentence_transformers import SentenceTransformer
import chromadb
import torch

load_dotenv()

# ---------- Config ----------
# Use 'localhost' when running the script directly on your machine.
# The Docker services (API, frontend) will use the service names from docker-compose.
PG = {
    "host": os.getenv("POSTRES_HOST", "localhost"),
    "port": os.getenv("POSTRES_PORT", "5432"),
    "db": os.getenv("POSTRES_DB", "argo"),
    "user": os.getenv("POSTRES_USER", "argo"),
    "pw": os.getenv("POSTRES_PASSWORD", "argo"),
}
PG_URL = f"postgresql+psycopg2://{PG['user']}:{PG['pw']}@{PG['host']}:{PG['port']}/{PG['db']}"

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "argo_profiles")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
BATCH_SIZE = int(os.getenv("EMBED_BATCH", "512"))

# ---------- Helpers ----------
def create_db_engine():
    """Creates a new SQLAlchemy engine."""
    return create_engine(PG_URL, future=True)

def create_chroma_client(host=CHROMA_HOST, port=CHROMA_PORT):
    """Creates a ChromaDB client."""
    try:
        client = chromadb.HttpClient(host=host, port=port)
        print(f"Using chromadb.HttpClient -> {host}:{port}")
        return client
    except Exception as e:
        raise RuntimeError(f"Failed to create chromadb.HttpClient: {e}")

def sanitize_value(v):
    """Sanitizes values for metadata."""
    if v is None or pd.isna(v):
        return None
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if not np.isnan(v) else None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return str(v)

def row_to_metadata(row_dict):
    """Converts a dictionary to a metadata dictionary with sanitized values."""
    return {k: sanitize_value(v) for k, v in row_dict.items()}

# ---------- Core ----------
def fetch_profiles(limit=None):
    """Fetches profiles from the database."""
    print("Connecting to database...")
    engine = create_db_engine()
    sql = "SELECT profile_id, platform_number, cycle_number, juld, latitude, longitude, data_mode, source_file FROM profiles ORDER BY profile_id"
    if limit:
        sql += f" LIMIT {int(limit)}"
    with engine.connect() as conn:
        print("Successfully connected to the database. Fetching profiles...")
        df = pd.read_sql(sql, conn)
    print(f"Found {len(df)} profiles.")
    return df

def build_text_for_row(row):
    """Builds a descriptive text string for a given profile row."""
    juld_str = pd.to_datetime(row.get("juld")).isoformat() if pd.notnull(row.get("juld")) else "unknown"
    lat = sanitize_value(row.get("latitude"))
    lon = sanitize_value(row.get("longitude"))
    plat = sanitize_value(row.get("platform_number"))
    cyc = sanitize_value(row.get("cycle_number"))
    pid = sanitize_value(row.get("profile_id"))
    return f"profile {pid} | platform {plat} | cycle {cyc} | date {juld_str} | location {lat},{lon}"

def compute_and_upsert_embeddings(limit=None):
    """
    Fetches profiles, computes embeddings, and upserts them into ChromaDB.
    This function will first delete the existing collection to ensure a fresh start.
    """
    df = fetch_profiles(limit=limit)
    if df.empty:
        print("No profiles found to embed.")
        return

    ids = [str(int(x)) for x in df["profile_id"]]
    texts = [build_text_for_row(r) for _, r in df.iterrows()]
    metadatas = [row_to_metadata(r.to_dict()) for _, r in df.iterrows()]

    print(f"Loaded {len(texts)} profiles for embedding.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    print(f"Model '{EMBED_MODEL_NAME}' loaded on {device}.")

    client = create_chroma_client()

    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"Successfully deleted existing collection: '{COLLECTION_NAME}'")
    except Exception:
        print(f"Collection '{COLLECTION_NAME}' not found, creating a new one.")

    collection = client.create_collection(name=COLLECTION_NAME)
    print(f"Created new collection: '{COLLECTION_NAME}'")

    for i in range(0, len(texts), BATCH_SIZE):
        batch_end = min(i + BATCH_SIZE, len(texts))
        batch_texts = texts[i:batch_end]
        batch_ids = ids[i:batch_end]
        batch_meta = metadatas[i:batch_end]

        print(f"Encoding batch {i//BATCH_SIZE + 1}... (size: {len(batch_texts)})")

        embeddings = model.encode(
            batch_texts, show_progress_bar=True, convert_to_numpy=True
        )
        emb_list = [emb.tolist() for emb in embeddings]

        print(f"Upserting batch {i//BATCH_SIZE + 1} into ChromaDB...")
        collection.upsert(
            ids=batch_ids,
            embeddings=emb_list,
            metadatas=batch_meta,
            documents=batch_texts,
        )
        print(f"Batch {i//BATCH_SIZE + 1} done.")
        time.sleep(0.05)

    try:
        size = collection.count()
        print(f"Done. Final collection size: {size}")
    except Exception:
        print("Done. Collection size not available.")

def main():
    """Main function to run the embedding process."""
    compute_and_upsert_embeddings()

if __name__ == "__main__":
    main()