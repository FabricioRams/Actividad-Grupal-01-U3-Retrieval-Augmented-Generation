"""Core Retrieval-Augmented Generation (RAG) engine."""

from __future__ import annotations

import io
import math
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from pypdf import PdfReader

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u00C0-\u024F]{2,}")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "has", "have", "been", "this", "that",
        "with", "from", "they", "will", "would", "there", "their", "what", "about",
        "which", "when", "make", "like", "time", "just", "know", "take", "into",
        "your", "some", "could", "them", "than", "then", "now", "only", "also",
        "how", "its", "who", "did", "get", "may", "los", "las", "una", "uno",
        "para", "con", "por", "que", "del", "como", "mas", "pero", "sus", "sin",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, filtering stopwords."""
    return [
        t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS
    ]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks aligned to whitespace boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            boundary = cleaned.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract plain text from .txt, .md, or .pdf file bytes."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return data.decode("utf-8", errors="replace").strip()


@dataclass
class DocumentRecord:
    """Metadata for an ingested document."""

    doc_id: str
    title: str
    chunk_count: int
    char_count: int


@dataclass
class ChunkRecord:
    """A single indexed text chunk belonging to a document."""

    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    tokens: Counter[str] = field(default_factory=Counter)


@dataclass
class RetrievedChunk:
    """A chunk returned from similarity search with its relevance score."""

    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    score: float


class TfidfVectorStore:
    """Lightweight in-memory TF-IDF vector index using NumPy cosine similarity."""

    def __init__(self) -> None:
        self._chunks: list[ChunkRecord] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._matrix: np.ndarray | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_chunks(self, records: list[ChunkRecord]) -> None:
        """Add chunk records and rebuild the TF-IDF matrix."""
        for rec in records:
            rec.tokens = Counter(tokenize(rec.text))
        self._chunks.extend(records)
        self._rebuild_index()

    def remove_document(self, doc_id: str) -> bool:
        """Remove all chunks associated with doc_id and rebuild the index."""
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        if len(self._chunks) == before:
            return False
        self._rebuild_index()
        return True

    def _rebuild_index(self) -> None:
        if not self._chunks:
            self._vocab = {}
            self._idf = None
            self._matrix = None
            return

        df: Counter[str] = Counter()
        for chunk in self._chunks:
            df.update(chunk.tokens.keys())

        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(self._chunks)
        n_terms = len(self._vocab)

        idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        matrix = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, chunk in enumerate(self._chunks):
            total = sum(chunk.tokens.values())
            if total == 0:
                continue
            for term, count in chunk.tokens.items():
                col_idx = self._vocab[term]
                matrix[row_idx, col_idx] = (count / total) * idf[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._idf = idf
        self._matrix = matrix / norms

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks for a query string."""
        if not self._chunks or self._matrix is None or self._idf is None:
            return []

        q_tokens = Counter(tokenize(query))
        if not q_tokens:
            return []

        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        total = sum(q_tokens.values())
        for term, count in q_tokens.items():
            idx = self._vocab.get(term)
            if idx is not None:
                q_vec[idx] = (count / total) * self._idf[idx]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec /= q_norm

        scores = self._matrix @ q_vec
        k = min(max(top_k, 1), len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self._chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        return results


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline."""

    def __init__(self, chunk_size: int = 500, overlap: int = 100) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.store = TfidfVectorStore()
        self.documents: dict[str, DocumentRecord] = {}

    @property
    def llm_mode(self) -> str:
        """Report which generation backend is currently configured."""
        if os.getenv("OPENAI_API_KEY"):
            return "openai-compatible"
        if os.getenv("HF_TOKEN"):
            return "huggingface-inference"
        return "extractive-local"

    def ingest_text(self, title: str, text: str) -> DocumentRecord:
        """Chunk and index a plain-text document."""
        clean_title = title.strip() or "Untitled Document"
        chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)
        if not chunks:
            raise ValueError("Document contains no indexable text.")

        doc_id = uuid.uuid4().hex[:12]
        records = [
            ChunkRecord(
                chunk_id=f"{doc_id}-{i}",
                doc_id=doc_id,
                doc_title=clean_title,
                text=chunk,
            )
            for i, chunk in enumerate(chunks)
        ]
        self.store.add_chunks(records)
        doc_record = DocumentRecord(
            doc_id=doc_id,
            title=clean_title,
            chunk_count=len(records),
            char_count=len(text),
        )
        self.documents[doc_id] = doc_record
        return doc_record

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its indexed chunks."""
        if doc_id not in self.documents:
            return False
        self.store.remove_document(doc_id)
        del self.documents[doc_id]
        return True

    def query(self, question: str, top_k: int = 3) -> dict[str, Any]:
        """Retrieve relevant context and generate a grounded answer."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        sources = self.store.search(clean_q, top_k=top_k)
        if not sources:
            return {
                "question": clean_q,
                "answer": (
                    "No matching context was found in the knowledge base. "
                    "Please ingest relevant documents or rephrase your question."
                ),
                "sources": [],
                "mode": self.llm_mode,
            }

        context_block = "\n\n".join(
            f"[{i + 1}] ({src.doc_title}, score={src.score}): {src.text}"
            for i, src in enumerate(sources)
        )

        answer = self._generate_answer(clean_q, context_block, sources)
        return {
            "question": clean_q,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": s.chunk_id,
                    "doc_id": s.doc_id,
                    "doc_title": s.doc_title,
                    "text": s.text,
                    "score": s.score,
                }
                for s in sources
            ],
            "mode": self.llm_mode,
        }

    def _generate_answer(
        self,
        question: str,
        context_block: str,
        sources: list[RetrievedChunk],
    ) -> str:
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            return self._call_openai_compatible(openai_key, question, context_block)

        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            return self._call_hf_inference(hf_token, question, context_block)

        return self._extractive_fallback(question, sources)

    def _call_openai_compatible(
        self, api_key: str, question: str, context_block: str
    ) -> str:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        prompt = (
            "Answer the user question using ONLY the provided context. "
            "Cite sources like [1], [2]. If the context is insufficient, say so.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}"
        )
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            return f"[LLM fallback due to API error: {exc}]\n\n" + context_block

    def _call_hf_inference(
        self, hf_token: str, question: str, context_block: str
    ) -> str:
        model = os.getenv("HF_LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")
        prompt = (
            "Answer the question concisely based only on the context below. "
            "Cite source numbers like [1].\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
        )
        try:
            resp = httpx.post(
                f"https://api-inference.huggingface.co/models/{model}",
                headers={"Authorization": f"Bearer {hf_token}"},
                json={"inputs": prompt, "parameters": {"max_new_tokens": 256}},
                timeout=25.0,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data and "generated_text" in data[0]:
                generated = data[0]["generated_text"]
                return generated.split("Answer:")[-1].strip()
            return str(data)
        except Exception as exc:
            return f"[HF fallback due to API error: {exc}]\n\n" + context_block

    @staticmethod
    def _extractive_fallback(question: str, sources: list[RetrievedChunk]) -> str:
        """Synthesize a grounded answer from top-ranked sentences when no LLM key is set."""
        q_terms = set(tokenize(question))
        ranked_sentences: list[tuple[float, int, str]] = []

        for idx, src in enumerate(sources, start=1):
            sentences = re.split(r"(?<=[.!?])\s+", src.text.strip())
            for sent in sentences:
                s_terms = set(tokenize(sent))
                if not s_terms:
                    continue
                overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
                combined_score = (0.6 * src.score) + (0.4 * overlap)
                ranked_sentences.append((combined_score, idx, sent.strip()))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = ranked_sentences[:3]
        if not selected:
            return f"Based on [1] ({sources[0].doc_title}): {sources[0].text}"

        bullets = [f"{sent} [{idx}]" for _, idx, sent in selected]
        return " ".join(bullets)
