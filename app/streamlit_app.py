"""Streamlit UI for the AI Customer Support Knowledge Assistant (RAG demo)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.generation.citations import format_citations
from src.generation.llm_client import get_llm
from src.generation.rag_pipeline import answer_question
from src.ingestion.loader import load_knowledge_base
from src.retrieval.vector_store import load_or_build_index
from src.utils.config import Config, RAW_DATA_DIR

PRODUCTION_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)

st.set_page_config(page_title="Knowledge Assistant", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner=False)
def _load_store(embedding_model: str, index_dir: str):
    section_docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(section_docs, PRODUCTION_CHUNK_CONFIG)
    return load_or_build_index(chunks, embedding_model, Path(index_dir))


@st.cache_resource(show_spinner=False)
def _load_llm(_config: Config):
    return get_llm(_config)


def main() -> None:
    config = Config.load()

    st.title("💬 AI Customer Support Knowledge Assistant")
    st.caption(
        "Answers are grounded in policy, product, FAQ, troubleshooting, and "
        "procedure documentation — not general knowledge."
    )

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Number of retrieved documents (Top-K)", min_value=1, max_value=10, value=config.retrieval_top_k)
        score_threshold = st.slider(
            "Minimum relevance score", min_value=0.0, max_value=1.0, value=config.retrieval_score_threshold, step=0.05,
            help="Below this score, the assistant reports insufficient information instead of guessing.",
        )
        show_context = st.checkbox("Show retrieved context (debug)", value=False)
        st.divider()
        st.caption(f"LLM: `{config.llm_provider}/{config.llm_model}`")
        st.caption(f"Embedding model: `{config.embedding_model}`")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        store = _load_store(config.embedding_model, str(config.faiss_index_dir))
    except Exception as exc:  # index/embedding load failure is a real startup error
        st.error(f"Failed to load the knowledge base index: {exc}")
        st.stop()

    llm = None
    llm_error = None
    try:
        llm = _load_llm(config)
    except ValueError as exc:
        llm_error = str(exc)

    if llm_error:
        st.warning(
            f"LLM is not configured ({llm_error}). Set the appropriate API key in `.env` to "
            "enable answering."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.markdown(f"**Sources:**\n\n{message['sources']}")
            if message.get("context") and show_context:
                with st.expander("Retrieved context (debug)"):
                    st.text(message["context"])

    question = st.chat_input("Ask a question about your account, plan, or policies...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if llm is None:
                answer_text = "The assistant's LLM is not configured. Please set an API key in `.env`."
                sources_text = ""
                context_text = ""
                st.markdown(answer_text)
            else:
                with st.spinner("Searching the knowledge base..."):
                    try:
                        result = answer_question(
                            question, store, llm, top_k=top_k, score_threshold=score_threshold
                        )
                        answer_text = result.answer
                        sources_text = format_citations(result.citations).replace("\n", "\n\n")
                        context_text = "\n\n---\n\n".join(
                            f"[score={c.score:.3f}, {'cited' if any(c is u for u in result.used_chunks) else 'not cited'}] {c.document.metadata.get('source')} "
                            f"> {c.document.metadata.get('section')}\n{c.document.page_content}"
                            for c in result.retrieved_chunks
                        )
                    except Exception as exc:
                        answer_text = f"Something went wrong while answering: {exc}"
                        sources_text = ""
                        context_text = ""

                st.markdown(answer_text)
                if sources_text:
                    st.markdown(f"**Sources:**\n\n{sources_text}")
                if context_text and show_context:
                    with st.expander("Retrieved context (debug)"):
                        st.text(context_text)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer_text, "sources": sources_text, "context": context_text}
        )


if __name__ == "__main__":
    main()
