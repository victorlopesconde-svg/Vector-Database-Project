# Commands to run the project

Vector database project (ChromaDB) with semantic search and RAG over Artificial Intelligence concepts.

- **Embedding model:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Vector database:** persistent ChromaDB, collection `AI_Concepts` (cosine distance)
- **Data:** `archive.json` (text chunks with `id`, `text`, `category`, `source`)

## Structure

```
Trabalho Banco Vetorial/
├── archive.json                 # concept knowledge base (chunks)
├── verify_tokens.py             # checks that each chunk fits the model's limit
├── collection/
│   ├── create_collection.py     # creates the collection and inserts the data into ChromaDB
│   ├── list_collection.py       # lists existing collections
│   └── see_existent.py          # shows all data in the collection
├── search/
│   ├── search.py                # semantic vs. keyword search, Top-K, filter, limitations
│   └── rag.py                   # retrieval + context + prompt (RAG)
├── chroma_db/                   # persisted vector database (generated)
└── results/                     # generated outputs (CSVs and rag_cases.txt)
```

## Requirements

- Python 3.14.3 (version used in development; 3.10 or higher should work)
- Internet **only on the first run**, to download the `all-MiniLM-L6-v2` model

### Dependencies and tested versions

| Package                 | Version | Purpose                                          |
|-------------------------|---------|--------------------------------------------------|
| `chromadb`              | 1.5.9   | vector database                                  |
| `sentence-transformers` | 6.3.0   | `all-MiniLM-L6-v2` embedding model               |
| `torch`                 | 2.15.0  | sentence-transformers backend (installed as a dependency) |
| `transformers`          | 5.23.0  | tokenizer/models (installed as a dependency)     |
| `numpy`                 | 2.5.5   | installed as a dependency                        |
| `scikit-learn`          | 1.9.1   | installed as a dependency                        |

Only `chromadb` and `sentence-transformers` need to be installed manually; the rest come with them.

## 1. Set up the environment

Open a terminal in the project folder:

```bash
cd "Trabalho Banco Vetorial"
```

### Option A: use the `.venv` virtual environment already included in the project

```bash
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows (cmd/PowerShell)
```

### Option B: create a new environment from scratch

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

pip install chromadb==1.5.9 sentence-transformers==6.3.0
```

To reproduce the full environment exactly, you can also install all the versions above at once:

```bash
pip install chromadb==1.5.9 sentence-transformers==6.3.0 torch==2.15.0 transformers==5.23.0 numpy==2.5.5 scikit-learn==1.9.1
```

## 2. Run (in this order)

The scripts use paths relative to the project root, so they work from any folder.

### Step 1: check chunk sizes (optional)

```bash
python verify_tokens.py
```

The model accepts at most 256 tokens. Every line should show `OK`.

### Step 2: create the collection and insert the data into the vector database

```bash
python collection/create_collection.py
```

Generates the `chroma_db/` folder with the `AI_Concepts` collection. It can be run again without duplicating data (it uses `upsert`).

### Step 3: confirm the collection was created

```bash
python collection/list_collection.py
```

Expected output:

```
Collections in Chroma DB:
 - AI_Concepts
```

### Step 4: view all stored documents

```bash
python collection/see_existent.py
```

### Step 5: run the search experiments

```bash
python search/search.py
```

Runs: (a) semantic search, (b) keyword search, (c) Top-K variation, (d) category filter, (e) limitations with a threshold, and the improvement (stopword removal). Saves:

- `results/results.csv`
- `results/hit_rate.csv`

Expected hit rate: semantic 100% (6/6) and keyword 83.3% (5/6).

### Step 6: run the RAG demonstration

```bash
python search/rag.py
```

Runs 3 cases (direct question, paraphrase and out of scope): retrieves the Top-3, builds the context and the prompt that would be sent to the LLM. Saves to `results/rag_cases.txt`.

## Summary (copy and paste)

```bash
cd "Trabalho Banco Vetorial"
source .venv/bin/activate
python verify_tokens.py
python collection/create_collection.py
python collection/list_collection.py
python collection/see_existent.py
python search/search.py
python search/rag.py
```

## Notes

- On the first run the model is downloaded (~90 MB) and may take a while. It is cached afterwards.
- The warnings `Warning: You are sending unauthenticated requests to the HF Hub` and `Redirects are currently not supported in MacOs` are harmless and can be ignored.
- To rebuild the database from scratch: delete the `chroma_db/` folder and run Step 2 again.
- No API key is needed. `rag.py` only builds the prompt and does not call any LLM.
