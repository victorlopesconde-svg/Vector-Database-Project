#PROBLEM & SOLUTION: IA students and beginners struggle to find clear concept definitions scattered across books, 
# docs and slides. The solution centralizes these concepts and lets users ask questions in natural language, 
# finding the right explanation even when they use different words from the original text.” 
import json, chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root, independent of cwd

archive = json.load(open(ROOT / "archive.json", encoding="utf-8"))

ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))

collection = client.get_or_create_collection(
    name = 'AI_Concepts',
    embedding_function = ef,
    configuration={
        "hnsw": {
            "space": "cosine",
            "ef_construction": 100,
            "ef_search": 100,
            "max_neighbors": 16
        }
    })

collection.upsert(                                # insert or update data into the collection
    ids=[t["id"] for t in archive],
    documents=[t["text"] for t in archive],
    metadatas=[{"category": t["category"], "source": t["source"]} for t in archive],
)