# manage_collections.py
import os
import chromadb

CHROMA_DATA_PATH = "/var/lib/docker/volumes/configs_chroma_data/_data"  # mounted path on host

def get_dir_size_mb(path):
    """Return directory size in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except FileNotFoundError:
                pass
    return round(total / (1024 * 1024), 2)

def main():
    client = chromadb.HttpClient(host="localhost", port=8000)

    print("=== Existing Chroma Collections ===")
    collections = client.list_collections()

    if not collections:
        print("No collections found.")
        return

    for idx, col in enumerate(collections, start=1):
        collection = client.get_collection(col.name)
        count = collection.count()

        # Try to measure disk size
        collection_path = os.path.join(CHROMA_DATA_PATH, col.name)
        size_mb = get_dir_size_mb(collection_path) if os.path.exists(collection_path) else "?"
        print(f"[{idx}] {col.name} → {count} entries, ~{size_mb} MB")

    # Ask user if they want to delete
    choice = input("\nDo you want to delete any collection? (y/n): ").strip().lower()
    if choice != "y":
        print("No deletion performed.")
        return

    delete_input = input("Enter collection numbers to delete (comma separated): ").strip()
    try:
        indexes = [int(x) for x in delete_input.split(",") if x.strip().isdigit()]
    except ValueError:
        print("Invalid input. Exiting without deletion.")
        return

    for idx in indexes:
        if 1 <= idx <= len(collections):
            name = collections[idx - 1].name
            try:
                client.delete_collection(name)
                print(f"✅ Deleted collection: {name}")
            except Exception as e:
                print(f"❌ Could not delete {name}: {e}")
        else:
            print(f"⚠️ Invalid index: {idx}")

if __name__ == "__main__":
    main()
