#!/usr/bin/env python
import os
import sys
import time
from contextlib import contextmanager

import chromadb
import psycopg2
import psycopg2.extras
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# --- Configuration ---
# Load environment variables from .env file
load_dotenv()

# PostgreSQL Connection Details from .env
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "argo") # Defaulted to argo from your DATABASE_URL
DB_USER = os.getenv("POSTGRES_USER", "agro")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "agro")

# ChromaDB Connection Details from .env
CHROMA_HOST = os.getenv("CHROMA_SERVER_HOST", "localhost")
CHROMA_PORT = os.getenv("CHROMA_SERVER_HTTP_PORT", "8000")
# Per .env, we'll create two collections from this base name
BASE_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "floatchat")
PROFILES_COLLECTION_NAME = f"{BASE_COLLECTION_NAME}_profiles"
LEVELS_COLLECTION_NAME = f"{BASE_COLLECTION_NAME}_levels"

# Embedding Model Configuration from .env
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# --- OPTIMIZATION: BATCH SIZE TUNING ---
# This is a critical parameter for performance.
# - A larger batch size is better for GPU utilization, but only up to a point.
# - If the batch is too large, it will exceed your GPU's VRAM, causing a massive slowdown
#   as the system swaps memory with slower system RAM.
# - A value between 256 and 1024 is usually a good sweet spot for most GPUs.
# - We are resetting it to 512, which is a robust default.
BATCH_SIZE = 512

# --- Main Script Logic ---

@contextmanager
def get_db_connection():
    """Provides a PostgreSQL database connection using a context manager."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        yield conn
    except psycopg2.OperationalError as e:
        print(f"❌ Could not connect to PostgreSQL database: {e}", file=sys.stderr)
        print("   Please check your .env configuration and ensure the database container is running.", file=sys.stderr)
        sys.exit(1)
    finally:
        if conn:
            conn.close()
            print("\nPostgreSQL connection closed.")

def setup_chroma_client():
    """Initializes and returns a ChromaDB client and the two collections."""
    print(f"Connecting to ChromaDB server at {CHROMA_HOST}:{CHROMA_PORT}...")
    try:
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        # Ping the server to check the connection
        client.heartbeat()
        print("✅ ChromaDB connection successful.")
    except Exception as e:
        print(f"❌ Could not connect to ChromaDB server: {e}", file=sys.stderr)
        print("   Please ensure the ChromaDB container is running and accessible.", file=sys.stderr)
        sys.exit(1)

    print(f"Getting or creating collection: '{PROFILES_COLLECTION_NAME}'")
    profiles_collection = client.get_or_create_collection(name=PROFILES_COLLECTION_NAME)

    print(f"Getting or creating collection: '{LEVELS_COLLECTION_NAME}'")
    levels_collection = client.get_or_create_collection(name=LEVELS_COLLECTION_NAME)

    return profiles_collection, levels_collection

def create_profile_document(profile):
    """Creates a descriptive text document for a single profile."""
    return (
        f"Argo float profile from platform {profile['platform_number']}, cycle {profile['cycle_number']}. "
        f"Observed on {profile['juld'].strftime('%Y-%m-%d %H:%M:%S UTC')} at location "
        f"({profile['latitude']:.3f}, {profile['longitude']:.3f}). "
        f"Data is in '{profile['data_mode']}' mode from project {profile['project_name']}. "
        f"Profile direction was {'ascending' if profile['direction'] == 'A' else 'descending'}."
    )

def create_level_document(level):
    """Creates a descriptive text document for a single level, including its parent profile's context."""
    return (
        f"A measurement from Argo float platform {level['platform_number']} during cycle {level['cycle_number']}. "
        f"The observation was made on {level['juld'].strftime('%Y-%m-%d %H:%M:%S UTC')} at location "
        f"({level['latitude']:.3f}, {level['longitude']:.3f}). "
        f"At a pressure of {level['pres_dbar']:.1f} dbar, the in-situ temperature was recorded as "
        f"{level['temp_degc']:.3f}°C and the practical salinity was {level['psal_psu']:.3f} PSU."
    )

def process_data(conn, collection, model, query_builder_func, doc_creator_func, progress_desc, id_key):
    """
    Generic function to process and vectorize data from a table.
    The `id_key` parameter explicitly defines which column to use for the document ID.
    """
    table_name, count_query, fetch_query = query_builder_func()
    print(f"\n--- Processing {table_name.capitalize()} ---")

    with conn.cursor() as count_cur:
        count_cur.execute(count_query)
        total_records = count_cur.fetchone()[0]

    if total_records == 0:
        print(f"No valid records found in '{table_name}' to process.")
        return
    
    print(f"Found {total_records} valid records to process.")

    with conn.cursor(cursor_factory=psycopg2.extras.DictCursor, name=f'{table_name}_cursor') as cur:
        cur.itersize = BATCH_SIZE
        cur.execute(fetch_query)

        with tqdm(total=total_records, desc=progress_desc) as pbar:
            while True:
                records_batch = cur.fetchmany(BATCH_SIZE)
                if not records_batch:
                    break

                documents = [doc_creator_func(r) for r in records_batch]
                metadatas = [dict(r) for r in records_batch]
                
                # FIX: Use the explicitly provided id_key for generating unique IDs.
                ids = [str(r[id_key]) for r in records_batch]

                for meta in metadatas:
                    meta['juld'] = meta['juld'].isoformat()

                embeddings = model.encode(
                    documents, 
                    show_progress_bar=False,
                    batch_size=BATCH_SIZE # Pass batch_size to encode for efficiency
                ).tolist()

                collection.upsert(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids)
                pbar.update(len(records_batch))

def get_profile_queries():
    """Returns the table name and queries for processing profiles."""
    return (
        "profiles",
        "SELECT COUNT(*) FROM profiles;",
        """
        SELECT profile_id, platform_number, cycle_number, juld, latitude, longitude, direction, data_mode, project_name
        FROM profiles ORDER BY profile_id;
        """
    )

def get_level_queries():
    """Returns the table name and queries for processing levels."""
    return (
        "levels",
        "SELECT COUNT(*) FROM levels WHERE pres_dbar < 9000 AND temp_degc < 9000 AND psal_psu < 9000;",
        """
        SELECT
            l.level_id, l.pres_dbar, l.temp_degc, l.psal_psu,
            p.profile_id, p.platform_number, p.cycle_number, p.juld, p.latitude, p.longitude
        FROM levels l
        JOIN profiles p ON l.profile_id = p.profile_id
        WHERE l.pres_dbar < 9000 AND l.temp_degc < 9000 AND l.psal_psu < 9000
        ORDER BY l.level_id;
        """
    )


def main():
    """Main function to run the ETL process."""
    start_time = time.time()

    # --- OPTIMIZATION: Check for CUDA GPU and set device automatically ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"PyTorch is using device: '{device.upper()}'")
    if device == 'cpu':
        print("⚠️  Warning: No GPU detected. Processing will be slow. For a significant speedup, run this on a machine with an NVIDIA GPU.")
    
    # 1. Load Sentence Transformer model onto the determined device
    print(f"Loading sentence-transformer model: '{EMBED_MODEL}'...")
    try:
        model = SentenceTransformer(EMBED_MODEL, device=device)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load model '{EMBED_MODEL}'. Error: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Setup ChromaDB
    profiles_collection, levels_collection = setup_chroma_client()
    
    # 3. Connect to PostgreSQL and process data
    with get_db_connection() as conn:
        # FIX: Explicitly pass the correct ID key for each collection.
        process_data(conn, profiles_collection, model, get_profile_queries, create_profile_document, "Vectorizing Profiles", 'profile_id')
        process_data(conn, levels_collection, model, get_level_queries, create_level_document, "Vectorizing Levels", 'level_id')

    end_time = time.time()
    print(f"\n✨ Script finished in {end_time - start_time:.2f} seconds.")
    print(f"✅ Collection '{PROFILES_COLLECTION_NAME}' now contains {profiles_collection.count()} entries.")
    print(f"✅ Collection '{LEVELS_COLLECTION_NAME}' now contains {levels_collection.count()} entries.")

if __name__ == "__main__":
    # Ensure you have the required packages:
    # pip install psycopg2-binary chromadb sentence-transformers tqdm python-dotenv torch
    # For GPU support, install PyTorch with CUDA: https://pytorch.org/get-started/locally/
    main()

