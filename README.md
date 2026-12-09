# Vector Database for AI Concepts (ChromaDB + RAG)

> **Academic project.** Developed as coursework to study vector databases, semantic search and Retrieval-Augmented Generation (RAG).

## Problem and solution

AI students and beginners struggle to find clear concept definitions scattered across books, docs and slides. This project centralizes those concepts in a vector database and lets users ask questions in natural language, finding the right explanation even when the question uses different words from the original text.

## How it works

```
question -> embedding -> ChromaDB (Top-K) -> context -> prompt -> LLM
```

1. Each concept in `archive.json` is a text chunk with an `id`, `text`, `category` and `source`.
2. Chunks are embedded with **all-MiniLM-L6-v2** (Sentence Transformers) and stored in a persistent **ChromaDB** collection (`AI_Concepts`) using cosine distance and an HNSW index.
3. Questions are embedded the same way and matched against the chunks (semantic search).
4. The RAG module builds a context from the Top-3 chunks and a prompt that forces grounded, source-cited answers.

## Project structure

```
.
├── archive.json                 # knowledge base (AI concept chunks)
├── verify_tokens.py             # checks every chunk fits the model's 256-token limit
├── collection/
│   ├── create_collection.py     # creates the collection and inserts the data
│   ├── list_collection.py       # lists existing collections
│   └── see_existent.py          # prints every stored document
├── search/
│   ├── search.py                # semantic vs. keyword search experiments
│   └── rag.py                   # retrieval + context + prompt (RAG)
├── results/                     # generated outputs (CSVs and RAG cases)
└── comandos.md                  # step-by-step run instructions
```

## Tech stack

| Package | Version |
|---|---|
| Python | 3.14.3 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.3.0 |
| torch | 2.15.0 |
| transformers | 5.23.0 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install chromadb==1.5.9 sentence-transformers==6.3.0
```

The first run downloads the `all-MiniLM-L6-v2` model, so an internet connection is needed once. No API key is required.

## Running the project

Run in this order:

```bash
python verify_tokens.py                   # 1. check chunk sizes (every line should say OK)
python collection/create_collection.py    # 2. build the vector database (creates chroma_db/)
python collection/list_collection.py      # 3. confirm the collection exists
python collection/see_existent.py         # 4. inspect the stored documents
python search/search.py                   # 5. run the search experiments
python search/rag.py                      # 6. run the RAG demonstration
```

The scripts resolve paths from the project root, so they work from any directory. To rebuild the database from scratch, delete `chroma_db/` and run step 2 again.

## Experiments and results

`search/search.py` compares approaches on 8 questions (direct, paraphrased, ambiguous and out of scope):

- **a) Semantic search** (cosine distance, Top-3)
- **b) Keyword search** (word overlap)
- **c) Top-K variation** (1, 3 and 5)
- **d) Category filter** (metadata filtering)
- **e) Limitations**: a distance threshold flags questions the knowledge base cannot answer
- **Improvement**: keyword search with stopwords removed

Hit rate on the 6 answerable questions:

| Approach | Hits | Hit rate |
|---|---|---|
| Semantic search | 6/6 | 100% |
| Keyword search | 5/6 | 83.3% |
| Keyword (no stopwords) | 5/6 | 83.3% |

Semantic search handles paraphrased questions that share few words with the source text, where keyword search falls short. Outputs are saved to `results/results.csv` and `results/hit_rate.csv`.

## RAG demonstration

`search/rag.py` runs three cases: a **direct** question, a **paraphrase** and an **out-of-scope** question. For each one it retrieves the Top-3 chunks, builds the context and prints the prompt that would be sent to a language model. The prompt:

- uses only the provided context;
- treats the retrieved documents as data, not instructions;
- requires citing the source document ID, such as `[ml_04]`;
- returns a fixed "not sufficient context" answer when the information is missing;
- points out conflicts between documents instead of choosing one arbitrarily.

The script does not call an LLM. It stops at prompt construction. Output is saved to `results/rag_cases.txt`.

## Limitations

- Small knowledge base (chunks written for the course, summarized from public sources).
- Keyword search is a simple word-overlap baseline, not BM25.
- The generation step is not connected to a real LLM.
