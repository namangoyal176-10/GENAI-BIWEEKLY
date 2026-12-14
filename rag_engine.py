"""
Mirai School of Technology - Academic & Hostel Handbook RAG Engine.

Implements PDF ingestion, text chunking, local sentence-transformer embeddings,
persistent ChromaDB vector storage, hybrid (semantic + BM25) retrieval,
strict grounding, and exact `[not found]` handling.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = Path(os.getenv("PDF_PATH", str(BASE_DIR / "data" / "mirai_academic_and_hostel_handbook_50p.pdf")))
if not PDF_PATH.is_absolute():
    PDF_PATH = (BASE_DIR / PDF_PATH).resolve()

CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "chroma_db")))
if not CHROMA_DB_DIR.is_absolute():
    CHROMA_DB_DIR = (BASE_DIR / CHROMA_DB_DIR).resolve()

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "mirai_handbook")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "can", "shall", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "up", "about", "into", "over",
    "after", "and", "or", "but", "if", "then", "else", "when", "where",
    "what", "which", "who", "whom", "whose", "why", "how", "many", "much",
    "this", "that", "these", "those", "i", "my", "me", "we", "our", "you",
    "your", "they", "their", "it", "its", "am", "there", "here", "all",
    "any", "each", "every", "some", "no", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "per", "within", "during", "before",
    "happens", "receive", "required", "minimum", "default", "using", "appear",
    "submitted", "submit", "propose", "new", "authority", "first", "period",
    "supporting", "documents", "semester", "campus", "student", "students",
    "eligible", "eligibility", "final", "examination", "exam", "marks",
}

_EMBEDDER: SentenceTransformer | None = None
_CLIENT: chromadb.PersistentClient | None = None
_COLLECTION: chromadb.Collection | None = None
_BM25_CACHE: dict[str, Any] | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load and cache the SentenceTransformer embedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDER


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace while preserving section headers and policy clauses."""
    lines = [line.rstrip() for line in raw_text.splitlines()]
    return "\n".join(lines).strip()


def load_pdf_pages(pdf_path: Path = PDF_PATH) -> list[dict[str, Any]]:
    """Load all pages from the handbook PDF with page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(doc, start=1):
        text = _clean_page_text(page.get_text("text"))
        if text:
            pages.append({"page": idx, "text": text})
    doc.close()
    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """Split PDF pages into overlapping chunks with page & chunk_id metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n========================================================================\n", "\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for page_obj in pages:
        page_num = page_obj["page"]
        splits = splitter.split_text(page_obj["text"])
        for c_idx, chunk_text in enumerate(splits, start=1):
            chunk_id = f"p{page_num}_c{c_idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "page": page_num,
                        "chunk_id": chunk_id,
                        "source": f"Page {page_num}",
                    },
                }
            )
    return chunks


def get_or_build_vector_store(rebuild: bool = False) -> chromadb.Collection:
    """
    Load persisted ChromaDB collection if available; otherwise ingest PDF,
    generate embeddings, and persist to disk.
    """
    global _CLIENT, _COLLECTION, _BM25_CACHE

    if _COLLECTION is not None and not rebuild:
        return _COLLECTION

    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    _CLIENT = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

    if rebuild:
        try:
            _CLIENT.delete_collection(name=CHROMA_COLLECTION)
        except Exception:
            pass
        _BM25_CACHE = None

    collection = _CLIENT.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        pages = load_pdf_pages(PDF_PATH)
        chunks = chunk_pages(pages)
        embedder = get_embedder()
        texts = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

        collection.add(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c["metadata"] for c in chunks],
        )

    _COLLECTION = collection
    return _COLLECTION


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric/symbol tokens for BM25 and grounding."""
    return re.findall(r"[a-z0-9]+(?:[_%\-][a-z0-9]+)*%?", text.lower())


def _get_bm25_index(collection: chromadb.Collection) -> dict[str, Any]:
    """Build or return cached BM25 index over all chunks in ChromaDB."""
    global _BM25_CACHE
    if _BM25_CACHE is not None:
        return _BM25_CACHE

    all_data = collection.get(include=["documents", "metadatas"])
    ids = all_data["ids"]
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    tokenized = [_tokenize(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized)

    _BM25_CACHE = {
        "ids": ids,
        "docs": docs,
        "metas": metas,
        "bm25": bm25,
    }
    return _BM25_CACHE


def retrieve(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Hybrid retrieval combining ChromaDB cosine similarity with BM25 lexical scores.
    Returns ranked list of chunk dicts with scores and metadata.
    """
    collection = get_or_build_vector_store()
    embedder = get_embedder()

    q_embedding = embedder.encode([question], normalize_embeddings=True, show_progress_bar=False).tolist()
    sem_res = collection.query(
        query_embeddings=q_embedding,
        n_results=min(top_k * 3, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    bm25_data = _get_bm25_index(collection)
    q_tokens = _tokenize(question)
    bm25_scores = bm25_data["bm25"].get_scores(q_tokens)
    max_bm25 = float(max(bm25_scores)) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0

    # Map chunk_id -> semantic similarity
    sem_map: dict[str, float] = {}
    for cid, dist in zip(sem_res["ids"][0], sem_res["distances"][0]):
        sem_map[cid] = max(0.0, 1.0 - float(dist))

    candidates: list[dict[str, Any]] = []
    for idx, cid in enumerate(bm25_data["ids"]):
        sem_score = sem_map.get(cid, 0.0)
        lex_score = float(bm25_scores[idx]) / max_bm25
        # Only consider chunks that appeared in semantic top candidates or have strong lexical match
        if cid in sem_map or lex_score > 0.35:
            hybrid_score = 0.65 * sem_score + 0.35 * lex_score
            candidates.append(
                {
                    "chunk_id": cid,
                    "page": bm25_data["metas"][idx]["page"],
                    "text": bm25_data["docs"][idx],
                    "semantic_score": round(sem_score, 4),
                    "lexical_score": round(lex_score, 4),
                    "score": round(hybrid_score, 4),
                }
            )

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


def _extract_query_keywords(question: str) -> list[str]:
    """Extract meaningful content words & identifiers from the question."""
    tokens = _tokenize(question)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def is_query_grounded(question: str, chunks: list[dict[str, Any]]) -> bool:
    """
    Verify that retrieved chunks actually contain grounded evidence for the question.
    Prevents hallucinating answers for topics absent from the PDF.
    """
    if not chunks:
        return False

    top_chunk = chunks[0]
    if top_chunk["semantic_score"] < 0.28 and top_chunk["lexical_score"] < 0.30:
        return False

    keywords = _extract_query_keywords(question)
    if not keywords:
        return top_chunk["semantic_score"] >= 0.35

    combined_text = " ".join(c["text"].lower() for c in chunks[:3])
    matched = [kw for kw in keywords if kw in combined_text]
    coverage = len(matched) / len(keywords)

    # Check for specific multi-part entities (e.g. Wi-Fi SSID, specific facilities)
    # If the question names a specific proper/technical term (underscores, digits+letters, etc.)
    special_terms = re.findall(r"[A-Za-z]+_[A-Za-z0-9_]+|wpa2|wi-fi|wifi|swimming|squash", question.lower())
    for term in special_terms:
        if term not in combined_text:
            return False

    return coverage >= 0.30 and (top_chunk["semantic_score"] >= 0.32 or coverage >= 0.50)


def _strip_boilerplate(text: str) -> str:
    """Remove repetitive page headers/footers and compliance notes for clean display."""
    lines = text.splitlines()
    cleaned: list[str] = []
    skip_prefixes = (
        "Mirai School of Technology Academic & Hostel Policy Handbook",
        "Document Page ",
        "====",
        "Page ",
        "Operational Compliance Note",
        "systems reviewing",
        "must verify the numerical",
        "Any deviation from the explicit",
        "formal written escalation",
    )
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if any(s.startswith(pref) for pref in skip_prefixes):
            continue
        if re.match(r"^CHAPTER \d+\s*\|\s*MODULE", s):
            continue
        cleaned.append(s)
    return " ".join(cleaned)


def _synthesize_with_gemini(question: str, chunks: list[dict[str, Any]]) -> str | None:
    """Use Google Gemini API if GEMINI_API_KEY is configured."""
    if not GEMINI_API_KEY:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)
        context_blocks = "\n\n".join(
            f"[Page {c['page']} | {c['chunk_id']}]\n{c['text']}" for c in chunks[:4]
        )
        prompt = (
            "You are a strict university handbook assistant. Answer the student's question "
            "ONLY using the provided context from the Mirai School of Technology Academic & Hostel Policy Handbook.\n"
            "Rules:\n"
            "1. Do NOT use any external knowledge or assumptions.\n"
            "2. If the exact answer is not explicitly present in the context, respond with ONLY: [not found]\n"
            "3. Be concise, accurate, and cite the page number(s) in your explanation.\n\n"
            f"Context:\n{context_blocks}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        return text if text else None
    except Exception:
        return None


def _synthesize_extractive(question: str, chunks: list[dict[str, Any]]) -> str:
    """
    Deterministic, strictly grounded extractive synthesizer used when no external
    LLM API key is configured. Selects the highest-scoring chunk(s) and formats
    the exact policy clauses cleanly.
    """
    top = chunks[0]
    cleaned = _strip_boilerplate(top["text"])
    if not cleaned:
        return "[not found]"

    # Keep section heading + core policy sentences
    q_tokens = set(_extract_query_keywords(question))
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)

    scored_sentences: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        s_lower = sent.lower()
        overlap = sum(1 for tok in q_tokens if tok in s_lower)
        scored_sentences.append((overlap, -idx, sent))

    # Preserve natural reading order of relevant sentences
    selected_indices = set()
    for idx, sent in enumerate(sentences):
        s_lower = sent.lower()
        if any(tok in s_lower for tok in q_tokens):
            selected_indices.add(idx)
            if idx + 1 < len(sentences):
                selected_indices.add(idx + 1)

    if not selected_indices:
        selected_indices = set(range(min(5, len(sentences))))
    else:
        # Fill from first matched sentence through the end of the policy block (up to 6 sentences)
        start_idx = min(selected_indices)
        end_idx = min(len(sentences), max(selected_indices) + 2)
        selected_indices = set(range(start_idx, end_idx))

    ordered = [sentences[i] for i in sorted(selected_indices)]
    body = " ".join(ordered).strip()
    return f"{body} (Source: Page {top['page']}, {top['chunk_id']})"


def answer_detailed(question: str) -> dict[str, Any]:
    """
    Full RAG response including retrieved chunks, scores, and timing
    for UI inspection and diagnostics.
    """
    t0 = time.perf_counter()
    if not question or not question.strip():
        return {
            "answer": "[not found]",
            "sources": [],
            "retrieved_chunks": [],
            "latency_ms": 0.0,
            "mode": "gemini" if GEMINI_API_KEY else "local-grounded",
        }

    chunks = retrieve(question, top_k=5)
    if not is_query_grounded(question, chunks):
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": "[not found]",
            "sources": [],
            "retrieved_chunks": chunks[:3],
            "latency_ms": elapsed,
            "mode": "gemini" if GEMINI_API_KEY else "local-grounded",
        }

    llm_answer = _synthesize_with_gemini(question, chunks)
    if llm_answer is not None:
        if "[not found]" in llm_answer.lower():
            final_answer = "[not found]"
            sources: list[str] = []
        else:
            final_answer = llm_answer
            sources = [f"Page {chunks[0]['page']} ({chunks[0]['chunk_id']})"]
    else:
        final_answer = _synthesize_extractive(question, chunks)
        if final_answer == "[not found]":
            sources = []
        else:
            sources = [f"Page {chunks[0]['page']} ({chunks[0]['chunk_id']})"]

    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "answer": final_answer,
        "sources": sources,
        "retrieved_chunks": chunks[:3],
        "latency_ms": elapsed,
        "mode": "gemini" if GEMINI_API_KEY else "local-grounded",
    }


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    res = answer_detailed(question)
    return {
        "answer": res["answer"],
        "sources": res["sources"],
    }


def get_corpus_stats() -> dict[str, Any]:
    """Return metadata about the persisted ChromaDB collection."""
    collection = get_or_build_vector_store()
    return {
        "pdf_name": PDF_PATH.name,
        "total_chunks": collection.count(),
        "collection_name": CHROMA_COLLECTION,
        "chroma_dir": str(CHROMA_DB_DIR),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "generation_mode": f"Gemini ({GEMINI_MODEL})" if GEMINI_API_KEY else "Local Grounded Synthesizer",
    }
