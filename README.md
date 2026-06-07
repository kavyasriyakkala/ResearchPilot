# 🔬 Research Paper Q&A System (RAG-Based)

A production-grade, end-to-end **Retrieval-Augmented Generation (RAG)** pipeline for scientific literature. Upload research papers, ask questions, and get grounded, cited answers powered by semantic search and Claude AI.

---

## ✨ Features

| Feature | Description |
|---|---|
| **PDF Ingestion** | Upload multiple research paper PDFs |
| **Semantic Chunking** | Sentence-aware sliding window with overlap |
| **Local Embeddings** | `all-MiniLM-L6-v2` (384-dim, free, runs locally) |
| **FAISS Vector Search** | Cosine similarity retrieval, per-doc filtering |
| **Grounded Q&A** | Answers cite exact document + page numbers |
| **Conversation Memory** | Multi-turn dialogue with context retention |
| **Structured Summaries** | Auto-generate paper summaries with key sections |
| **Paper Comparison** | Compare multiple papers on any aspect |
| **Beautiful UI** | Dark academic Streamlit interface |

---

## 🚀 Quickstart

### 1. Clone / Download the project

```bash
# Put all files in a folder:
# app.py, rag_engine.py, qa_engine.py, requirements.txt, setup.sh
```

### 2. One-time setup

```bash
chmod +x setup.sh
./setup.sh
```

Or manually:

```bash
pip install -r requirements.txt
```

### 3. Launch the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

### 4. Get your free API key

1. Go to [console.anthropic.com](https://console.anthropic.com)
2. Sign up (free tier available)
3. Create an API key
4. Paste it in the app sidebar

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
Text Extraction (PyPDF)
    │  Clean artifacts, fix hyphenation
    ▼
Text Chunking (sliding window, sentence-aware)
    │  chunk_size=512 words, overlap=128 words
    ▼
Embedding Generation (sentence-transformers)
    │  all-MiniLM-L6-v2, 384-dim, L2-normalized
    ▼
FAISS Index (IndexFlatIP = cosine similarity)
    │  In-memory, multi-document
    ▼
Query Time:
    User Question
         │
         ▼
    Embed Question (same model)
         │
         ▼
    FAISS Search (top-k cosine retrieval)
         │
         ▼
    Build Grounded Prompt (context + history)
         │
         ▼
    Claude API (grounded generation)
         │
         ▼
    Answer + Citations (doc name + page + score)
```

---

## 📁 Project Structure

```
rag_research_qa/
├── app.py              # Streamlit UI — main entry point
├── rag_engine.py       # PDF extraction, chunking, embeddings, FAISS
├── qa_engine.py        # Q&A, summarization, comparison via Claude API
├── requirements.txt    # All dependencies
├── setup.sh            # One-click setup script
└── README.md           # This file
```

---

## 💡 Tips

- **Use text-based PDFs** — scanned/image PDFs have no extractable text
- **Specific questions work best** — "What learning rate was used?" > "How was it trained?"
- **Adjust chunk size** — smaller chunks = more precise retrieval; larger = more context per passage
- **Increase top-k** for broad questions needing context from multiple sections
- **Document filtering** — limit search to specific papers for focused Q&A

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| UI | Streamlit |
| PDF parsing | PyPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS (`faiss-cpu`) |
| LLM | Anthropic Claude (`claude-opus-4-5`) |
| Numerics | NumPy |

**Cost**: Embeddings are 100% free and local. Only Claude API calls cost money (fractions of a cent per question).

---

## 🔒 Privacy

- PDFs are processed locally — never sent to any server except for the Q&A generation step
- Only the retrieved text passages (not full PDFs) are sent to Claude API
- API key is stored only in session memory

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| "No extractable text" | PDF is likely scanned. Use OCR tools first (Adobe, OCRmyPDF) |
| Slow ingestion | Normal for large papers. ~15–60s per paper. |
| Irrelevant answers | Lower `min_score` threshold or increase `top_k` |
| API errors | Check API key and ensure you have credits |
| Out of memory | Reduce chunk size or number of papers |
