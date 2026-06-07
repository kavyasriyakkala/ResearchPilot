"""
RAG Engine — Core pipeline for Research Paper Q&A System
Handles: PDF ingestion, chunking, embedding, FAISS indexing, retrieval
"""

import re
import math
import hashlib
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from io import BytesIO
import pypdf

# Data structures

@dataclass
class TextChunk:
    text: str
    doc_name: str
    page: int
    chunk_index: int
    char_start: int
    char_end: int
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            raw = f"{self.doc_name}_{self.page}_{self.chunk_index}_{self.char_start}"
            self.chunk_id = hashlib.md5(raw.encode()).hexdigest()[:12]


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float           


@dataclass
class DocumentMetadata:
    name: str
    num_pages: int
    num_chunks: int
    char_count: int
    preview: str         

# PDF Extraction
def extract_text_from_pdf(pdf_bytes: bytes, doc_name: str) -> list[tuple[int, str]]:
    """
    Returns list of (page_number, page_text) tuples (1-indexed).
    Cleans ligatures, excessive whitespace, hyphenation.
    """
    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        # Clean common PDF artifacts
        text = text.replace("\x00", "")
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)     
        text = re.sub(r"\n{3,}", "\n\n", text)             
        text = re.sub(r"[ \t]{2,}", " ", text)             
        text = text.strip()

        if text:
            pages.append((i, text))

    return pages

# Text Chunking
def chunk_text(
    page_texts: list[tuple[int, str]],
    doc_name: str,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
) -> list[TextChunk]:
    """
    Sentence-aware sliding window chunking.
    Splits on sentence boundaries when possible.
    """
    # Sentence tokeniser (no external lib needed)
    _SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def split_sentences(text: str) -> list[str]:
        parts = _SENTENCE_END.split(text)
        return [p.strip() for p in parts if p.strip()]

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for page_num, page_text in page_texts:
        sentences = split_sentences(page_text)
        if not sentences:
            continue

        current_tokens: list[str] = []
        current_chars = 0
        char_start = 0

        def flush(token_list: list[str], c_start: int) -> TextChunk:
            nonlocal chunk_idx
            body = " ".join(token_list).strip()
            c_end = c_start + len(body)
            chunk = TextChunk(
                text=body,
                doc_name=doc_name,
                page=page_num,
                chunk_index=chunk_idx,
                char_start=c_start,
                char_end=c_end,
            )
            chunk_idx += 1
            return chunk

        word_buffer: list[str] = []

        for sent in sentences:
            words = sent.split()
            for word in words:
                word_buffer.append(word)
                current_chars += len(word) + 1

                if len(word_buffer) >= chunk_size:
                    chunks.append(flush(word_buffer[:chunk_size], char_start))
                    # overlap: keep last `chunk_overlap` words
                    word_buffer = word_buffer[chunk_size - chunk_overlap:]
                    char_start = current_chars  

        # flush remainder
        if word_buffer:
            chunks.append(flush(word_buffer, char_start))

    return chunks


# Embeddings (sentence-transformers, free/local)

_EMBEDDING_MODEL = None

def get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        from sentence_transformers import SentenceTransformer
        # all-MiniLM-L6-v2: 384-dim, fast, excellent for scientific text
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """
    Returns L2-normalised embeddings shape (N, 384).
    Cosine similarity = dot product on normalised vecs.
    """
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,   
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")

# FAISS Vector Store
class FAISSVectorStore:
    """
    In-memory FAISS index (IndexFlatIP = inner product on normalised vecs = cosine).
    Supports multi-document storage and per-doc filtering.
    """

    def __init__(self, dim: int = 384):
        import faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)   
        self.chunks: list[TextChunk] = []
        self.embeddings: list[np.ndarray] = []
        self._doc_names: set[str] = set()

    # Public API

    def add_document(
        self,
        chunks: list[TextChunk],
        embeddings: np.ndarray,
    ) -> None:
        if len(chunks) == 0:
            return
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.embeddings.extend(list(embeddings))
        for c in chunks:
            self._doc_names.add(c.doc_name)

    def remove_document(self, doc_name: str) -> bool:
        """Rebuild index without the given document."""
        import faiss
        remaining_chunks = [c for c in self.chunks if c.doc_name != doc_name]
        remaining_embs = [e for c, e in zip(self.chunks, self.embeddings) if c.doc_name != doc_name]

        if len(remaining_chunks) == len(self.chunks):
            return False  

        self.chunks = remaining_chunks
        self.embeddings = remaining_embs
        self._doc_names.discard(doc_name)

        self.index = faiss.IndexFlatIP(self.dim)
        if remaining_embs:
            mat = np.stack(remaining_embs, axis=0).astype("float32")
            self.index.add(mat)
        return True

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 6,
        filter_docs: Optional[list[str]] = None,
        min_score: float = 0.20,
    ) -> list[RetrievedChunk]:
        """
        Cosine-similarity search. Optionally restrict to specific documents.
        Returns top_k chunks with score >= min_score.
        """
        if self.index.ntotal == 0:
            return []

        qvec = query_embedding.reshape(1, -1).astype("float32")
        search_k = min(self.index.ntotal, max(top_k * 4, 20))
        scores, indices = self.index.search(qvec, search_k)

        results: list[RetrievedChunk] = []
        seen_ids: set[str] = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if chunk.chunk_id in seen_ids:
                continue
            if filter_docs and chunk.doc_name not in filter_docs:
                continue
            if float(score) < min_score:
                continue
            seen_ids.add(chunk.chunk_id)
            results.append(RetrievedChunk(chunk=chunk, score=float(score)))
            if len(results) >= top_k:
                break

        # Sort by descending score
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    @property
    def document_names(self) -> list[str]:
        return sorted(self._doc_names)

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

# High-level Ingestion Helper
def ingest_pdf(
    pdf_bytes: bytes,
    doc_name: str,
    vector_store: FAISSVectorStore,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
    progress_callback=None,
) -> DocumentMetadata:
    """
    Full ingestion pipeline for one PDF:
    extract → chunk → embed → index
    Returns DocumentMetadata.
    """
    # Extract
    if progress_callback:
        progress_callback(0.1, " Extracting text from PDF…")
    pages = extract_text_from_pdf(pdf_bytes, doc_name)

    if not pages:
        raise ValueError(f"No extractable text found in '{doc_name}'. "
                         "The PDF may be image-only (scanned). "
                         "Please use a text-based PDF.")

    full_text = " ".join(t for _, t in pages)
    preview = full_text[:300].strip()

    # Chunk
    if progress_callback:
        progress_callback(0.35, " Chunking text into semantic windows…")
    chunks = chunk_text(pages, doc_name, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not chunks:
        raise ValueError(f"Could not create any chunks from '{doc_name}'.")

    # Embed
    if progress_callback:
        progress_callback(0.55, f" Generating embeddings for {len(chunks)} chunks…")
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    # Index
    if progress_callback:
        progress_callback(0.85, " Building FAISS vector index…")
    vector_store.add_document(chunks, embeddings)

    if progress_callback:
        progress_callback(1.0, " Ingestion complete!")

    return DocumentMetadata(
        name=doc_name,
        num_pages=len(pages),
        num_chunks=len(chunks),
        char_count=len(full_text),
        preview=preview,
    )
