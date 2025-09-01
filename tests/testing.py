import psycopg2
import chromadb

# ---------------------
# Postgres Verification
# ---------------------
try:
    conn = psycopg2.connect(
        dbname="argo",
        user="agro",
        password="agro",
        host="localhost",
        port=5432
    )
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM argo_profiles;")
    row_count = cur.fetchone()[0]
    print(f"[Postgres] argo_profiles row count: {row_count}")

    cur.execute("SELECT * FROM argo_profiles LIMIT 3;")
    sample_rows = cur.fetchall()
    print("[Postgres] Sample rows:", sample_rows)

    cur.close()
    conn.close()
except Exception as e:
    print("[Postgres] ERROR:", e)

# ---------------------
# Chroma Verification
# ---------------------
try:
    client = chromadb.HttpClient(host="chroma", port=8000)

    collections = client.list_collections()
    print("[Chroma] Available collections:", collections)

    collection = client.get_collection("floatchat")
    print(f"[Chroma] Collection 'floatchat' count: {collection.count()}")

    docs = collection.peek(3)
    print("[Chroma] Sample docs:", docs)
except Exception as e:
    print("[Chroma] ERROR:", e)
