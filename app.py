"""
Research Paper Q&A System — Streamlit Application
RAG pipeline: PDF ingestion → chunking → embeddings → FAISS → Claude Q&A
"""

import os
import time
import streamlit as st
from io import BytesIO

# Page config (MUST be first Streamlit call)
st.set_page_config(
    page_title="Research Q&A — RAG System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — refined dark academic aesthetic
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:wght@300;400;600&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Source Serif 4', Georgia, serif;
}

.main { background: #0e1117; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #12161f !important;
    border-right: 1px solid #1e2535;
}

/* ── Title ── */
.rag-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.1rem;
    font-weight: 700;
    color: #e8d5b0;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin-bottom: 4px;
}
.rag-subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #5a7a8a;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 20px;
}

/* ── Chat bubbles ── */
.chat-user {
    background: #1a2235;
    border-left: 3px solid #4a9eff;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.97rem;
    color: #c8d8e8;
    font-family: 'Source Serif 4', serif;
}
.chat-assistant {
    background: #141c2e;
    border-left: 3px solid #d4af70;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.97rem;
    color: #e0ddd5;
    line-height: 1.7;
    font-family: 'Source Serif 4', serif;
}
.chat-label-user {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: #4a9eff;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
}
.chat-label-assistant {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: #d4af70;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
}

/* ── Citation cards ── */
.citation-card {
    background: #0c1520;
    border: 1px solid #1e3050;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 5px 0;
    font-size: 0.82rem;
    font-family: 'IBM Plex Mono', monospace;
}
.citation-score {
    display: inline-block;
    background: #1a3a5c;
    color: #4a9eff;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 0.72rem;
    margin-left: 8px;
}
.citation-snippet {
    color: #7a9ab0;
    font-size: 0.78rem;
    margin-top: 5px;
    font-style: italic;
    font-family: 'Source Serif 4', serif;
}

/* ── Doc badge ── */
.doc-badge {
    display: inline-block;
    background: #1a2535;
    border: 1px solid #2a3f5f;
    color: #8ab0d0;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    margin: 3px 2px;
    font-family: 'IBM Plex Mono', monospace;
}

/* ── Metric cards ── */
.metric-grid {
    display: flex;
    gap: 12px;
    margin: 12px 0;
}
.metric-card {
    flex: 1;
    background: #12182a;
    border: 1px solid #1e2d45;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
}
.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    color: #d4af70;
    font-weight: 700;
}
.metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    color: #5a7a8a;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

/* ── Section header ── */
.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: #e8d5b0;
    border-bottom: 1px solid #2a3f5f;
    padding-bottom: 6px;
    margin: 18px 0 12px 0;
}

/* ── Buttons ── */
.stButton button {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.05em !important;
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #d4af70, #4a9eff) !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
    color: #5a7a8a !important;
}

/* ── Info/warning boxes ── */
.stAlert {
    border-radius: 6px !important;
    font-family: 'Source Serif 4', serif !important;
}

/* ── Summary block ── */
.summary-block {
    background: #0c1a2a;
    border: 1px solid #1e3555;
    border-radius: 8px;
    padding: 20px 24px;
    color: #d0dde8;
    font-size: 0.94rem;
    line-height: 1.75;
    white-space: pre-wrap;
    font-family: 'Source Serif 4', serif;
}
</style>
""", unsafe_allow_html=True)

# Session state initialisation
def init_state():
    if "vector_store" not in st.session_state:
        from rag_engine import FAISSVectorStore
        st.session_state.vector_store = FAISSVectorStore()

    if "doc_metadata" not in st.session_state:
        st.session_state.doc_metadata = {}   # doc_name → DocumentMetadata

    if "conversation" not in st.session_state:
        st.session_state.conversation = []   # list[ConversationTurn]

    if "chat_display" not in st.session_state:
        st.session_state.chat_display = []   # list[dict] for UI

    if "api_key" not in st.session_state:
        st.session_state.api_key = ""

    if "model_ready" not in st.session_state:
        st.session_state.model_ready = False


init_state()

# Sidebar
with st.sidebar:
    st.markdown('<div class="rag-title">🔬 Research<br>Q&A System</div>', unsafe_allow_html=True)
    st.markdown('<div class="rag-subtitle">RAG · FAISS · Claude · Semantic Search</div>', unsafe_allow_html=True)

    st.markdown("---")

    # API Key
    st.markdown("### 🔑 Anthropic API Key")
    api_key_input = st.text_input(
        "API Key",
        type="password",
        value=st.session_state.api_key,
        placeholder="sk-ant-...",
        label_visibility="collapsed",
        help="Get your free key at console.anthropic.com",
    )
    if api_key_input:
        st.session_state.api_key = api_key_input
        st.success("✓ API key set", icon="🔒")

    st.markdown("---")

    # PDF Upload
    st.markdown("### 📄 Upload Research Papers")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more research paper PDFs",
    )

    # Settings
    with st.expander("⚙️ Ingestion Settings", expanded=False):
        chunk_size = st.slider("Chunk size (words)", 256, 1024, 512, 64,
                               help="Larger chunks = more context per passage")
        chunk_overlap = st.slider("Chunk overlap (words)", 32, 256, 128, 32,
                                  help="Overlap prevents cutting ideas mid-sentence")
        top_k = st.slider("Passages to retrieve", 3, 12, 6,
                          help="More passages = richer context, slower response")

    if uploaded_files:
        for uf in uploaded_files:
            doc_name = uf.name.replace(".pdf", "")
            if doc_name not in st.session_state.doc_metadata:
                with st.spinner(f"Ingesting **{doc_name}**…"):
                    try:
                        from rag_engine import ingest_pdf, FAISSVectorStore

                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        def progress_cb(frac, msg, _pb=progress_bar, _st=status_text):
                            _pb.progress(frac)
                            _st.markdown(
                                f'<span style="font-family:IBM Plex Mono,monospace;'
                                f'font-size:0.75rem;color:#5a9a8a">{msg}</span>',
                                unsafe_allow_html=True
                            )

                        pdf_bytes = uf.read()
                        meta = ingest_pdf(
                            pdf_bytes=pdf_bytes,
                            doc_name=doc_name,
                            vector_store=st.session_state.vector_store,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            progress_callback=progress_cb,
                        )
                        st.session_state.doc_metadata[doc_name] = meta
                        progress_bar.empty()
                        status_text.empty()
                        st.success(f"✅ {doc_name}: {meta.num_chunks} chunks indexed")
                    except Exception as e:
                        st.error(f"❌ Failed to ingest **{doc_name}**: {e}")

    st.markdown("---")

    # Indexed Documents
    st.markdown("### Indexed Documents")
    docs = st.session_state.vector_store.document_names

    if not docs:
        st.info("No documents indexed yet. Upload PDFs above.")
    else:
        for doc in docs:
            meta = st.session_state.doc_metadata.get(doc)
            col1, col2 = st.columns([4, 1])
            with col1:
                label = f"📄 {doc[:28]}…" if len(doc) > 28 else f"📄 {doc}"
                st.markdown(f'<div class="doc-badge">{label}</div>', unsafe_allow_html=True)
                if meta:
                    st.caption(f"{meta.num_pages}p · {meta.num_chunks} chunks")
            with col2:
                if st.button("🗑️", key=f"del_{doc}", help=f"Remove {doc}"):
                    st.session_state.vector_store.remove_document(doc)
                    st.session_state.doc_metadata.pop(doc, None)
                    st.rerun()

    st.markdown("---")
    if st.button("🧹 Clear Conversation", use_container_width=True):
        st.session_state.conversation = []
        st.session_state.chat_display = []
        st.rerun()

    # Stats
    vs = st.session_state.vector_store
    if vs.total_chunks > 0:
        st.markdown("---")
        st.markdown("### Index Stats")
        st.markdown(f"""
<div class="metric-grid">
  <div class="metric-card">
    <div class="metric-value">{len(docs)}</div>
    <div class="metric-label">Papers</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">{vs.total_chunks}</div>
    <div class="metric-label">Chunks</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Main content
tab_qa, tab_summary, tab_compare, tab_about = st.tabs([
    " Q&A Chat",
    " Summarize Paper",
    " Compare Papers",
    " About / Help",
])

# TAB 1: Q&A CHAT
with tab_qa:
    st.markdown('<div class="section-header">Grounded Question Answering</div>', unsafe_allow_html=True)

    docs = st.session_state.vector_store.document_names

    # Document filter
    if docs:
        filter_mode = st.radio(
            "Scope",
            ["All documents", "Specific documents"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if filter_mode == "Specific documents":
            selected_docs = st.multiselect(
                "Select documents to query",
                docs,
                default=docs,
                label_visibility="collapsed",
            )
            if not selected_docs:
                st.warning("Please select at least one document.")
                selected_docs = docs
        else:
            selected_docs = docs
    else:
        selected_docs = []

    # Chat history display
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_display:
            st.markdown("""
<div style="text-align:center;padding:60px 20px;color:#2a3f5f;">
    <div style="font-size:3rem">🔬</div>
    <div style="font-family:'Playfair Display',serif;font-size:1.2rem;color:#4a6a8a;margin-top:12px;">
        Ask anything about your research papers
    </div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#2a4a6a;margin-top:8px;letter-spacing:0.1em;">
        UPLOAD PDFs → INDEX → QUERY
    </div>
</div>
""", unsafe_allow_html=True)
        else:
            for msg in st.session_state.chat_display:
                if msg["role"] == "user":
                    st.markdown(f"""
<div class="chat-user">
  <div class="chat-label-user">You</div>
  {msg['content']}
</div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
<div class="chat-assistant">
  <div class="chat-label-assistant">Research Assistant</div>
  {msg['content'].replace(chr(10), '<br>')}
</div>""", unsafe_allow_html=True)

                    # Citations
                    if msg.get("citations"):
                        with st.expander(f"📎 {len(msg['citations'])} source passage(s) retrieved", expanded=False):
                            for i, cit in enumerate(msg["citations"], 1):
                                score_pct = int(cit["score"] * 100)
                                bar_width = int(cit["score"] * 100)
                                st.markdown(f"""
<div class="citation-card">
  <strong style="color:#8ab0d0;font-family:'IBM Plex Mono',monospace">
    [{i}] {cit['doc_name']}
  </strong>
  · Page {cit['page']}
  <span class="citation-score">{score_pct}% match</span>
  <div style="background:#1a3a5c;height:3px;border-radius:2px;margin:8px 0;">
    <div style="background:linear-gradient(90deg,#4a9eff,#d4af70);height:100%;width:{bar_width}%;border-radius:2px;"></div>
  </div>
  <div class="citation-snippet">{cit['snippet']}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Query input
    if not docs:
        st.info("📄 Upload research papers in the sidebar to begin.")
    elif not st.session_state.api_key:
        st.warning("🔑 Enter your Anthropic API key in the sidebar to enable Q&A.")
    else:
        # Suggested questions
        if not st.session_state.chat_display:
            st.markdown("**💡 Suggested questions:**")
            suggestions = [
                "What is the main research contribution of this paper?",
                "What datasets were used for evaluation?",
                "What are the key limitations of this approach?",
                "How does this method compare to prior work?",
                "What future directions do the authors suggest?",
            ]
            cols = st.columns(3)
            for i, sug in enumerate(suggestions[:6]):
                with cols[i % 3]:
                    if st.button(sug, key=f"sug_{i}", use_container_width=True):
                        st.session_state["prefilled_query"] = sug
                        st.rerun()

        query = st.chat_input("Ask a question about your research papers…")

        # Handle prefilled
        if "prefilled_query" in st.session_state:
            query = st.session_state.pop("prefilled_query")

        if query:
            from qa_engine import answer_question, ConversationTurn

            # Add user msg to display
            st.session_state.chat_display.append({"role": "user", "content": query})

            with st.spinner("🔍 Searching through papers…"):
                try:
                    result = answer_question(
                        query=query,
                        vector_store=st.session_state.vector_store,
                        api_key=st.session_state.api_key,
                        conversation_history=st.session_state.conversation,
                        filter_docs=selected_docs if selected_docs != docs else None,
                        top_k=top_k,
                    )

                    # Store in conversation memory
                    st.session_state.conversation.append(
                        ConversationTurn(role="user", content=query)
                    )
                    st.session_state.conversation.append(
                        ConversationTurn(role="assistant", content=result.answer)
                    )

                    # Display result
                    cit_dicts = [
                        {
                            "doc_name": c.doc_name,
                            "page": c.page,
                            "snippet": c.snippet,
                            "score": c.score,
                        }
                        for c in result.citations
                    ]
                    st.session_state.chat_display.append({
                        "role": "assistant",
                        "content": result.answer,
                        "citations": cit_dicts,
                    })

                except Exception as e:
                    st.session_state.chat_display.append({
                        "role": "assistant",
                        "content": f"⚠️ Error: {e}",
                        "citations": [],
                    })

            st.rerun()

# TAB 2: SUMMARIZE
with tab_summary:
    st.markdown('<div class="section-header">Structured Paper Summarization</div>', unsafe_allow_html=True)

    docs = st.session_state.vector_store.document_names

    if not docs:
        st.info(" Upload research papers in the sidebar first.")
    elif not st.session_state.api_key:
        st.warning(" Enter your Anthropic API key in the sidebar.")
    else:
        doc_to_summarize = st.selectbox("Select paper to summarize", docs, label_visibility="visible")

        if st.button(" Generate Structured Summary", type="primary", use_container_width=True):
            from qa_engine import summarize_document

            with st.spinner(" Reading and summarizing paper…"):
                try:
                    summary = summarize_document(
                        doc_name=doc_to_summarize,
                        vector_store=st.session_state.vector_store,
                        api_key=st.session_state.api_key,
                    )
                    st.markdown(f'<div class="summary-block">{summary}</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f" Summarization failed: {e}")

# TAB 3: COMPARE PAPERS
with tab_compare:
    st.markdown('<div class="section-header">Multi-Paper Comparison</div>', unsafe_allow_html=True)

    docs = st.session_state.vector_store.document_names

    if len(docs) < 2:
        st.info(" Upload at least 2 research papers to use the comparison feature.")
    elif not st.session_state.api_key:
        st.warning("🔑 Enter your Anthropic API key in the sidebar.")
    else:
        compare_docs = st.multiselect("Papers to compare", docs, default=docs[:2])
        compare_aspect = st.text_input(
            "Comparison aspect",
            value="methodology and experimental approach",
            placeholder="e.g. 'model architecture', 'training data', 'evaluation metrics'",
        )

        if st.button(" Compare Papers", type="primary", use_container_width=True):
            if len(compare_docs) < 2:
                st.warning("Select at least 2 papers to compare.")
            else:
                from qa_engine import compare_documents

                with st.spinner(" Retrieving relevant passages and comparing…"):
                    try:
                        comparison = compare_documents(
                            doc_names=compare_docs,
                            aspect=compare_aspect,
                            vector_store=st.session_state.vector_store,
                            api_key=st.session_state.api_key,
                        )
                        st.markdown(f'<div class="summary-block">{comparison}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f" Comparison failed: {e}")


# TAB 4: ABOUT
with tab_about:
    st.markdown('<div class="section-header">About This System</div>', unsafe_allow_html=True)

    st.markdown("""
<div class="summary-block">
<strong style="font-family:'Playfair Display',serif;font-size:1.1rem;color:#e8d5b0">
 Generative AI Research Paper Q&A System
</strong>
<br><br>
A full end-to-end Retrieval-Augmented Generation (RAG) pipeline for scientific literature.

<br><br>
<strong style="color:#d4af70">🏗️ Architecture</strong>
<br>
1. <strong>PDF Ingestion</strong> — Text extracted from PDFs using PyPDF, with artifact cleaning and hyphenation repair
2. <strong>Text Chunking</strong> — Sentence-aware sliding window with configurable size & overlap to preserve semantic units
3. <strong>Semantic Embeddings</strong> — all-MiniLM-L6-v2 (384-dim) via sentence-transformers; L2-normalized for cosine similarity
4. <strong>FAISS Vector Index</strong> — IndexFlatIP (inner product on normalized vectors = cosine similarity); per-document filtering
5. <strong>Grounded Q&A</strong> — Retrieved passages injected as context into Claude; hallucination reduced by grounding
6. <strong>Conversation Memory</strong> — Last 6 turns maintained for coherent multi-turn dialogue
7. <strong>Source Citations</strong> — Every answer linked to specific document + page + similarity score

<br><br>
<strong style="color:#d4af70">🚀 How to Use</strong>
<br>
1. Enter your Anthropic API key (free tier available at console.anthropic.com)
2. Upload one or more research paper PDFs in the sidebar
3. Wait for ingestion (chunking + embedding — takes ~15–60s per paper)
4. Ask questions in the Q&A Chat tab
5. Use Summarize to get a structured overview of any paper
6. Use Compare to contrast methodologies across papers

<br><br>
<strong style="color:#d4af70"> Tips for Best Results</strong>
<br>
• Use text-based PDFs (not scanned images — those have no extractable text)
• Ask specific questions: "What optimizer and learning rate was used?" beats "How was it trained?"
• Use document filtering to focus on specific papers
• Increase "Passages to retrieve" for complex questions needing broad context
• The system cites page numbers — cross-reference with the original paper to verify

<br><br>
<strong style="color:#d4af70"> Tech Stack</strong>
<br>
Python · Streamlit · sentence-transformers · FAISS (faiss-cpu) · PyPDF · Anthropic Claude API
<br><br>
All embeddings are computed locally (free, no API cost). Only Q&A generation uses the Claude API.
</div>
""", unsafe_allow_html=True)
