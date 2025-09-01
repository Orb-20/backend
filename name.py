import os
import chromadb

# Force host override (important when running from Windows host)
os.environ["CHROMA_SERVER_HOST"] = "localhost"

# Connect to Chroma
client = chromadb.HttpClient(host="localhost", port=8000)

# List collections
collections = client.list_collections()

print("Available collections:")
for c in collections:
    print("-", c.name)
