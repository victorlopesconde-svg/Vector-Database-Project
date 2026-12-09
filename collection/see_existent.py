import chromadb 
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root, independent of cwd

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))

collection = client.get_collection("AI_Concepts")

data = collection.get() #Retrieve all data from the collection

print("Data in the 'AI_Concepts' collection:")
for i in range(len(data['ids'])):
    print(f"ID: {data['ids'][i]}")
    print(f"Document: {data['documents'][i]}")
    print(f"Metadata: {data['metadatas'][i]}")
    print("-" * 40)