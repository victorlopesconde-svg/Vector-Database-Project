import csv
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
collection = client.get_collection("AI_Concepts", embedding_function=ef)  

questions = {
    "Q1 direct":       "What is overfitting?",
    "Q2 direct":       "How does the k-means algorithm work?",
    "Q3 direct":       "What is backpropagation in neural networks?",
    "Q4 direct":       "What is Retrieval-Augmented Generation?",
    "Q5 paraphrase":   "How can software improve by trying actions and being punished or rewarded?",
    "Q6 paraphrase":   "How can I find strange records that look nothing like the others, such as a fraudulent purchase?",
    "Q7 ambiguous":    "How do I evaluate a model?",
    "Q8 out of scope": "Who received the Turing Award in 2018?",
}

# Relevant chunks defined BEFORE the tests (6 answerable questions)
relevant = {
    "Q1 direct": "ml_04", "Q2 direct": "dm_04", "Q3 direct": "nn_04",
    "Q4 direct": "nlp_08", "Q5 paraphrase": "ml_03", "Q6 paraphrase": "dm_08",
}

csv_rows = []  # every result goes here and is saved at the end

# ─────────────────────── SEARCH FUNCTIONS ───────────────────────
def semantic_search(question, k=3, category=None):
    """Semantic search with collection.query() (Chroma docs: Query and Get)."""
    res = collection.query(
        query_texts=[question],                               
        n_results=k,                                          # Top-K
        where={"category": category} if category else None,  
        include=["metadatas", "distances"],
    )
    return list(zip(res["ids"][0], res["distances"][0], res["metadatas"][0]))


# KEYWORD SEARCH RULE:
STOPWORDS = {
    "a", "an", "the", "is", "are", "be", "what", "which", "who", "how", "why",
    "do", "does", "can", "i", "it", "of", "in", "on", "at", "to", "for", "by",
    "with", "from", "as", "and", "or", "not", "that", "this", "such", "other", "some",
}

all_chunks = collection.get(include=["documents", "metadatas"])


def words_of(text, remove_stopwords=False):
    words = set(re.sub(r"[^\w\s]|_", " ", text.lower()).split())  
    return words - STOPWORDS if remove_stopwords else words        


def keyword_search(question, k=3, remove_stopwords=False):
    q_words = words_of(question, remove_stopwords)
    scored = []
    for cid, doc, meta in zip(all_chunks["ids"], all_chunks["documents"], all_chunks["metadatas"]):
        matches = q_words & words_of(doc, remove_stopwords)         
        if matches:
            scored.append((cid, len(matches), meta))
    scored.sort(key=lambda r: (-r[1], r[0]))                       
    return scored[:k]


# ─────────────────────── HELPERS ───────────────────────
def show(experiment, label, results, score_name, extra=""):
    """Prints a result list and stores it for the CSV."""
    for rank, (cid, score, meta) in enumerate(results, start=1):
        mark = "  <-- relevant" if relevant.get(label) == cid else ""
        print(f"  {rank}. [{cid}] {score_name}={score:.4g} | {meta['category']} | {meta['source']}{mark}")
        csv_rows.append([experiment, label, extra, rank, cid, meta["category"],
                         round(score, 4), relevant.get(label) == cid])
    if not results:
        print("  (no results)")


def hit_rate(search):
    """Questions with >= 1 relevant chunk in the Top-3, divided by 6, times 100."""
    hits = sum(1 for label, cid in relevant.items()
               if cid in [r[0] for r in search(questions[label])])
    return hits, round(hits / 6 * 100, 1)


# ─────────────────────── a) and b) SEMANTIC x KEYWORD ───────────────────────
for title, search, score_name in [("a) SEMANTIC SEARCH", semantic_search, "distance"),
                                  ("b) KEYWORD SEARCH", keyword_search, "matches")]:
    print(f"\n{'=' * 60}\n{title} (Top-3, no filters)")
    for label, question in questions.items():
        print(f"\n{label}: {question}")
        show(title[:1], label, search(question), score_name)

sem = hit_rate(semantic_search)
kw = hit_rate(keyword_search)
print(f"\nHIT RATE  semantic: {sem[0]}/6 = {sem[1]}%   keyword: {kw[0]}/6 = {kw[1]}%")


# ─────────────────────── c) TOP-K VARIATION ───────────────────────
print(f"\n{'=' * 60}\nc) TOP-K VARIATION")
for label in ["Q1 direct", "Q7 ambiguous"]:
    for k in [1, 3, 5]:
        print(f"\n{label} - Top-{k}: {questions[label]}")
        show("c", label, semantic_search(questions[label], k=k), "distance", f"top-{k}")


# ─────────────────────── d) CATEGORY FILTER ───────────────────────
print(f"\n{'=' * 60}\nd) CATEGORY FILTER")
for category in [None, "machine_learning", "neural_networks"]:
    print(f"\nQ7 ambiguous - filter: {category or 'none'}")
    show("d", "Q7 ambiguous", semantic_search(questions["Q7 ambiguous"], category=category),
         "distance", category or "none")


# ─────────────────────── e) LIMITATIONS ───────────────────────
THRESHOLD = 0.7  
print(f"\n{'=' * 60}\ne) LIMITATIONS (threshold = {THRESHOLD})")
# 1st-result distance of ALL questions: Q7 and Q8 are compared with the 6 answerable ones
for label in questions:
    cid, dist, meta = semantic_search(questions[label], k=1)[0]
    status = "OK" if dist <= THRESHOLD else "INSUFFICIENT CONTEXT"
    print(f"  {label:16s} 1st: [{cid}] distance={dist:.4f} -> {status}")


# ─────────────────────── IMPROVEMENT: remove stopwords ───────────────────────
# Justification: "the", "and", "is"... match almost every chunk and create false hits.
print(f"\n{'=' * 60}\nIMPROVEMENT - keyword search without stopwords")
for label, question in questions.items():
    print(f"\n{label}: {question}")
    show("improvement", label, keyword_search(question, remove_stopwords=True), "matches")

kw_after = hit_rate(lambda q: keyword_search(q, remove_stopwords=True))
print(f"\nBEFORE x AFTER  keyword: {kw[1]}% -> {kw_after[1]}%   semantic: {sem[1]}% (unchanged)")


# ─────────────────────── SAVE CSV FILES ───────────────────────
with open(RESULTS / "results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "question", "setting", "rank", "chunk_id", "category", "score", "relevant"])
    w.writerows(csv_rows)

with open(RESULTS / "hit_rate.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["approach", "version", "hits", "hit_rate_%"])
    w.writerow(["semantic", "before", *sem])
    w.writerow(["semantic", "after", *sem])
    w.writerow(["keyword", "before", *kw])
    w.writerow(["keyword", "after (no stopwords)", *kw_after])

print(f"\nSaved: {RESULTS / 'results.csv'} and {RESULTS / 'hit_rate.csv'}")