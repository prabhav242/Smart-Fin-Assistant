"""
RAG pipeline — chunks and embeds the document store (EDGAR MD&A sections)
and retrieves the most relevant chunks for a query using HYBRID search:
dense (Chroma embeddings) + sparse (BM25 keyword) combined via Reciprocal
Rank Fusion. This catches cases pure embeddings miss — e.g. exact numbers,
tickers, or specific terms that are semantically unremarkable but need an
exact match.

Also implements Corrective RAG (CRAG): retrieved chunks are graded for
relevance before being trusted. If retrieval comes back weak, the query
is rewritten and retried before giving up.
"""
import os
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from src.llm_client import complete

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
COLLECTION_NAME = "company_filings"
MAX_RETRIES = 2
RRF_K = 60  # standard RRF damping constant

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

_bm25_index = None
_bm25_documents = None
_bm25_metadatas = None
_bm25_ids = None


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _get_bm25_index():
    """
    Builds a BM25 index from whatever's currently in Chroma. Built once
    per process and cached — if you re-ingest documents, restart the app
    to pick up the new corpus (this is a demo-scale simplification, not
    something you'd do with a large, frequently-updated corpus).
    """
    global _bm25_index, _bm25_documents, _bm25_metadatas, _bm25_ids
    if _bm25_index is None:
        collection = get_collection()
        all_data = collection.get()
        _bm25_documents = all_data["documents"]
        _bm25_metadatas = all_data["metadatas"]
        _bm25_ids = all_data["ids"]
        tokenized_corpus = [_tokenize(doc) for doc in _bm25_documents]
        _bm25_index = BM25Okapi(tokenized_corpus)
    return _bm25_index


def _dense_search(query: str, top_k: int) -> dict:
    """Pure vector similarity search via Chroma."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)
    return {
        "ids": results["ids"][0],
        "chunks": results["documents"][0],
        "metadatas": results["metadatas"][0],
    }


def _bm25_search(query: str, top_k: int) -> dict:
    """Keyword search via BM25 — good at exact terms/numbers dense search can miss."""
    index = _get_bm25_index()
    if not _bm25_documents:
        return {"ids": [], "chunks": [], "metadatas": []}

    scores = index.get_scores(_tokenize(query))
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return {
        "ids": [_bm25_ids[i] for i in top_indices],
        "chunks": [_bm25_documents[i] for i in top_indices],
        "metadatas": [_bm25_metadatas[i] for i in top_indices],
    }


def _reciprocal_rank_fusion(dense: dict, sparse: dict, top_k: int) -> dict:
    """
    Combines two ranked result lists by rank position, not raw score
    (dense distances and BM25 scores aren't on comparable scales, so
    fusing by rank is the standard, robust approach).
    """
    fused_scores: dict[str, float] = {}
    doc_lookup: dict[str, tuple] = {}

    for source in (dense, sparse):
        for rank, (doc_id, chunk, meta) in enumerate(zip(source["ids"], source["chunks"], source["metadatas"])):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            doc_lookup[doc_id] = (chunk, meta)

    ranked_ids = sorted(fused_scores, key=lambda d: fused_scores[d], reverse=True)[:top_k]

    return {
        "chunks": [doc_lookup[i][0] for i in ranked_ids],
        "metadatas": [doc_lookup[i][1] for i in ranked_ids],
        "distances": [0.0] * len(ranked_ids),  # not meaningful post-fusion; kept for interface compatibility
    }


def retrieve_context(query: str, top_k: int = 4) -> dict:
    """Hybrid retrieval entry point: dense + BM25, fused via RRF."""
    dense = _dense_search(query, top_k=top_k)
    sparse = _bm25_search(query, top_k=top_k)
    return _reciprocal_rank_fusion(dense, sparse, top_k=top_k)
def ingest_documents(chunks: list[str], metadatas: list[dict]) -> None:
    """Call this once from build_document_store.py after cleaning/chunking."""
    collection = get_collection()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, metadatas=metadatas, ids=ids)


def retrieve_context(query: str, top_k: int = 4) -> dict:
    """Raw vector similarity search — returns the top_k chunks, no grading."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)
    return {
        "chunks": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }


def grade_chunk_relevance(query: str, chunk: str) -> bool:
    """Asks the LLM a simple yes/no: does this chunk help answer the question?"""
    prompt = f"""Question: {query}

Retrieved passage:
\"\"\"{chunk[:800]}\"\"\"

Does this passage directly help answer the question — not just mention a similar
topic or keyword, but actually contain the specific information asked for?
Reply with exactly one word: YES or NO."""
    verdict = complete(prompt, temperature=0.0).strip().upper()
    return verdict.startswith("YES")


def rewrite_query(original_query: str, attempt: int) -> str:
    """Rewrites the query to be more likely to match relevant passages."""
    prompt = f"""The following search query returned mostly irrelevant results
from a financial filings database. Rewrite it to be more likely to match
relevant passages (e.g. use more specific financial/business terminology).
Return ONLY the rewritten query, nothing else.

Original query: {original_query}"""
    return complete(prompt, temperature=0.3).strip()


def retrieve_context_corrective(query: str, top_k: int = 4) -> dict:
    """
    Corrective RAG entry point. Retrieves, grades each chunk individually,
    and keeps any that are relevant — regardless of how many others in
    the same batch aren't. Top-k retrieval always returns k chunks
    whether or not they're good, so requiring a majority to be relevant
    would discard genuinely useful individual chunks (this was a bug we
    found and fixed). Only rewrites + retries when NOTHING relevant is
    found at all.
    """
    current_query = query

    for attempt in range(MAX_RETRIES + 1):
        result = retrieve_context(current_query, top_k=top_k)

        if not result["chunks"]:
            current_query = rewrite_query(query, attempt)
            continue

        graded = [grade_chunk_relevance(query, chunk) for chunk in result["chunks"]]
        relevant_chunks = [c for c, keep in zip(result["chunks"], graded) if keep]

        if relevant_chunks:
            return {
                "chunks": relevant_chunks,
                "metadatas": [m for m, keep in zip(result["metadatas"], graded) if keep],
                "distances": [d for d, keep in zip(result["distances"], graded) if keep],
                "retries_used": attempt,
            }

        if attempt < MAX_RETRIES:
            current_query = rewrite_query(query, attempt)

    return {"chunks": [], "metadatas": [], "distances": [], "retries_used": MAX_RETRIES}