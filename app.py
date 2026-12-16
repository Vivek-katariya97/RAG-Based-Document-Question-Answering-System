"""Streamlit chat UI: upload documents, build a FAISS index, ask questions."""

import streamlit as st

from rag_qa.config import Settings
from rag_qa.ingest import load_bytes, split_documents
from rag_qa.llm import get_llm
from rag_qa.pipeline import RAGPipeline
from rag_qa.vectorstore import build_faiss_index, get_embeddings

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")
defaults = Settings()


@st.cache_resource(show_spinner="Loading embedding model...")
def cached_embeddings(model_name: str):
    return get_embeddings(model_name)


def init_state():
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("index_info", None)


init_state()

with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 1500, defaults.chunk_size, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 300, defaults.chunk_overlap, 25)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, defaults.top_k)
    min_relevance = st.slider(
        "Minimum relevance", 0.0, 1.0, defaults.min_relevance, 0.05,
        help="Chunks below this cosine similarity are ignored. If none remain, the bot refuses.",
    )

    st.divider()
    files = st.file_uploader(
        "Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    build = st.button("Build index", type="primary", disabled=not files)

    if st.session_state.index_info:
        info = st.session_state.index_info
        st.metric("Documents", info["files"])
        st.metric("Chunks indexed", info["chunks"])

    if st.button("Clear chat"):
        st.session_state.messages = []

if build:
    try:
        with st.spinner("Reading and indexing documents..."):
            docs = []
            for f in files:
                docs.extend(load_bytes(f.name, f.getvalue()))
            chunks = split_documents(docs, chunk_size, chunk_overlap)
            store = build_faiss_index(chunks, cached_embeddings(defaults.embedding_model))
            st.session_state.pipeline = RAGPipeline(
                store, get_llm(defaults.llm_model), top_k=top_k, min_relevance=min_relevance
            )
            st.session_state.index_info = {"files": len(files), "chunks": len(chunks)}
            st.session_state.messages = []
        st.rerun()
    except Exception as e:  # show any setup problem in the UI instead of a stack trace
        st.error(str(e))

st.title("📄 RAG Document Q&A")
st.caption("Answers come only from your documents, with citations. If they don't contain the answer, it says so.")

pipeline: RAGPipeline | None = st.session_state.pipeline
if pipeline:
    # Let the sidebar tune retrieval without rebuilding the index.
    pipeline.top_k, pipeline.min_relevance = top_k, min_relevance

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input(
    "Ask a question about your documents" if pipeline else "Upload documents and build the index first",
    disabled=pipeline is None,
)

if question and pipeline:
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = pipeline.ask(question, history)
        st.markdown(result.answer)
        if result.standalone_question != question:
            st.caption(f"Searched for: *{result.standalone_question}*")
        if result.sources:
            with st.expander(f"Sources ({len(result.sources)})"):
                for i, s in enumerate(result.sources, start=1):
                    page = f", page {s.page}" if s.page else ""
                    st.markdown(f"**[{i}] {s.source}{page}** · relevance {s.score:.2f}")
                    st.text(s.text[:500] + ("..." if len(s.text) > 500 else ""))

    st.session_state.messages.append({"role": "assistant", "content": result.answer})
