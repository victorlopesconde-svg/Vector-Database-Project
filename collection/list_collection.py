import chromadb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root, independent of cwd

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))

collection = client.list_collections()

print("Collections in Chroma DB:")
for collections in collection:
    print(f" - {collections.name}")