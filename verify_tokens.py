import json
from sentence_transformers import SentenceTransformer
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # project root, independent of cwd

model = SentenceTransformer("all-MiniLM-L6-v2")
limit = model.max_seq_length           

archive = json.load(open(ROOT / "archive.json", encoding="utf-8"))

for t in archive:
    n = len(model.tokenizer.encode(t["text"]))  # count all tokens 
    status = "OK" if n <= limit else "EXCEEDED THE LIMIT!"
    print(f"{t['id']:8s} {n:4d} tokens  {status}")
#Limit of tokens for the model is 256 tokens