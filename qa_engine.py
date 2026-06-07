"""
QA Module — Grounded Q&A using retrieved context + Claude API
Handles: prompt construction, answer generation, structured summarization,
         conversation memory, source citation
"""

import re
from dataclasses import dataclass, field
from typing import Optional
import anthropic

from rag_engine import FAISSVectorStore, RetrievedChunk, embed_texts


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class Citation:
    doc_name: str
    page: int
    snippet: str          # first 120 chars of the chunk
    score: float


@dataclass
class QAResponse:
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    is_grounded: bool      # True if context was found and used
    query: str


@dataclass
class ConversationTurn:
    role: str              # "user" | "assistant"
    content: str


# ─────────────────────────────────────────────
# Prompt Templates
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise, rigorous scientific research assistant specializing in academic literature analysis.

Your job: answer questions about research papers using ONLY the provided context passages.

RULES:
1. Base your answer strictly on the context passages below. Do NOT use outside knowledge.
2. If the context doesn't contain enough information, say clearly: "The provided papers do not contain sufficient information to answer this question."
3. Always cite your sources by referencing the document name and page number in your answer.
4. Be precise, concise, and use scientific language appropriate for a researcher audience.
5. When quoting directly from a paper, use quotation marks.
6. Structure longer answers with clear sections if needed.
7. Never fabricate information, statistics, or citations.
"""

SUMMARIZE_SYSTEM = """You are an expert scientific summarizer. 
Produce structured, dense summaries of research papers from extracted text passages.
Use academic language. Be precise. Include key contributions, methods, results, and limitations.
"""


def _build_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block."""
    blocks = []
    for i, r in enumerate(retrieved, 1):
        blocks.append(
            f"[PASSAGE {i}] Source: {r.chunk.doc_name} | Page {r.chunk.page} | "
            f"Relevance: {r.score:.2f}\n{r.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_history_block(history: list[ConversationTurn], max_turns: int = 6) -> list[dict]:
    """Convert conversation history to Anthropic messages format (last N turns)."""
    recent = history[-(max_turns * 2):]  # user+assistant pairs
    messages = []
    for turn in recent:
        messages.append({"role": turn.role, "content": turn.content})
    return messages


# ─────────────────────────────────────────────
# Core QA Function
# ─────────────────────────────────────────────

def answer_question(
    query: str,
    vector_store: FAISSVectorStore,
    api_key: str,
    conversation_history: list[ConversationTurn],
    filter_docs: Optional[list[str]] = None,
    top_k: int = 6,
    model: str = "claude-opus-4-5",
) -> QAResponse:
    """
    Full RAG pipeline:
    1. Embed query
    2. FAISS cosine-similarity retrieval
    3. Build grounded prompt
    4. Call Claude API with conversation memory
    5. Return answer + citations
    """
    # ── Step 1: Embed query ──────────────────
    query_emb = embed_texts([query])[0]

    # ── Step 2: Retrieve ─────────────────────
    retrieved = vector_store.search(
        query_emb,
        top_k=top_k,
        filter_docs=filter_docs,
        min_score=0.20,
    )

    is_grounded = len(retrieved) > 0

    # ── Step 3: Build prompt ─────────────────
    if is_grounded:
        context_block = _build_context_block(retrieved)
        user_message = (
            f"CONTEXT PASSAGES FROM RESEARCH PAPERS:\n\n"
            f"{context_block}\n\n"
            f"─────────────────────────────────────────\n\n"
            f"QUESTION: {query}\n\n"
            f"Please answer using ONLY the context passages above. "
            f"Cite sources by document name and page number."
        )
    else:
        user_message = (
            f"QUESTION: {query}\n\n"
            f"Note: No relevant passages were found in the indexed documents. "
            f"Please inform the user that the documents don't seem to contain "
            f"information relevant to this question, and suggest they rephrase "
            f"or check which documents are loaded."
        )

    # ── Step 4: Build message history ────────
    messages = _build_history_block(conversation_history)
    messages.append({"role": "user", "content": user_message})

    # ── Step 5: Call Claude ──────────────────
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    answer = response.content[0].text.strip()

    # ── Step 6: Build citations ───────────────
    citations = [
        Citation(
            doc_name=r.chunk.doc_name,
            page=r.chunk.page,
            snippet=r.chunk.text[:150].replace("\n", " ").strip() + "…",
            score=r.score,
        )
        for r in retrieved
    ]

    return QAResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=retrieved,
        is_grounded=is_grounded,
        query=query,
    )


# ─────────────────────────────────────────────
# Structured Summarization
# ─────────────────────────────────────────────

def summarize_document(
    doc_name: str,
    vector_store: FAISSVectorStore,
    api_key: str,
    model: str = "claude-opus-4-5",
) -> str:
    """
    Generate a structured research-paper summary using the first N chunks.
    Uses a deterministic sample: intro, middle, end chunks for coverage.
    """
    # Pull all chunks for this document
    all_chunks = [c for c in vector_store.chunks if c.doc_name == doc_name]
    if not all_chunks:
        return "No chunks found for this document."

    # Strategic sampling: beginning (methods/intro), middle (results), end (conclusions)
    n = len(all_chunks)
    indices = set()
    # First 8 chunks (intro/abstract/methods)
    indices.update(range(min(8, n)))
    # Middle 4 chunks
    mid = n // 2
    indices.update(range(max(0, mid - 2), min(n, mid + 2)))
    # Last 6 chunks (conclusion/future work)
    indices.update(range(max(0, n - 6), n))

    sampled = [all_chunks[i] for i in sorted(indices)]
    context = "\n\n---\n\n".join(
        f"[Page {c.page}]\n{c.text}" for c in sampled
    )

    prompt = f"""Please provide a comprehensive, structured summary of this research paper.

PAPER: {doc_name}

EXTRACTED PASSAGES:
{context}

Provide a structured summary with these sections:
## 📌 Overview
(1-2 sentence TL;DR)

## 🎯 Research Problem & Motivation
## 🔬 Methodology & Approach
## 📊 Key Results & Findings
## 💡 Main Contributions
## ⚠️ Limitations & Future Work

Be specific, use numbers/metrics where present in the text, and use precise scientific language."""

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1500,
        system=SUMMARIZE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


# ─────────────────────────────────────────────
# Multi-doc Compare
# ─────────────────────────────────────────────

def compare_documents(
    doc_names: list[str],
    aspect: str,
    vector_store: FAISSVectorStore,
    api_key: str,
    model: str = "claude-opus-4-5",
) -> str:
    """
    Compare multiple papers on a given aspect using retrieved passages.
    """
    query_emb = embed_texts([aspect])[0]
    all_retrieved = []
    for doc in doc_names:
        results = vector_store.search(query_emb, top_k=3, filter_docs=[doc])
        all_retrieved.extend(results)

    if not all_retrieved:
        return "No relevant passages found for comparison."

    context = _build_context_block(all_retrieved)
    prompt = (
        f"Compare these research papers on the following aspect: **{aspect}**\n\n"
        f"PASSAGES:\n{context}\n\n"
        f"Provide a structured comparison table or prose comparison. "
        f"Highlight agreements, differences, and unique contributions of each paper."
    )

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()
