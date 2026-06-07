# ResearchPilot
A production-grade RAG system that turns research papers into a queryable knowledge base - upload PDFs, ask questions, get cited answers grounded in actual paper content. No hallucination. No guessing.

## Stack
| Layer | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | PyPDF |
| Embeddings | `all-MiniLM-L6-v2` (free, local) |
| Vector search | FAISS (cosine similarity) |
| LLM | Claude API |

---

## Quickstart
```bash
# Install dependencies
pip install -r requirements.txt

# Run
streamlit run app.py
```

Then paste your [Anthropic API key](https://console.anthropic.com) in the sidebar.

---

## How it works

1. PDFs are extracted and chunked (512 words, 128 overlap)
2. Chunks are embedded and indexed in FAISS
3. At query time, top-k relevant chunks are retrieved and sent to Claude
4. Claude answers using **only** the retrieved passages — no hallucination

---

## Files

```
├── app.py          # Streamlit UI
├── rag_engine.py   # PDF parsing, chunking, embeddings, FAISS
├── qa_engine.py    # Claude API calls, Q&A, summarization
└── requirements.txt
```

---

## Tips

- Use text-based PDFs (not scanned/image)
- Specific questions work better than broad ones
- Filter by document to focus search on one paper
- Increase `top_k` for questions spanning multiple sections

---

**Cost**: Embeddings are free and local. Only Claude API calls cost money (~fractions of a cent per query).
