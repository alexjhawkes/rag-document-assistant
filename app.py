"""Streamlit chat demo for the RAG document assistant agent."""
import os
import sys
from pathlib import Path

import streamlit as st

# On Streamlit Cloud the key comes from the app's Secrets; locally from .env.
try:
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass  # no secrets file locally: the key is read from .env instead

from dotenv import load_dotenv
load_dotenv()

sys.path.append(str(Path(__file__).parent / "src"))
import agent  # noqa: E402

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄")
st.title("📄 RAG Document Assistant")
st.caption("Ask about the loaded guide to retrieval-augmented generation. "
           "The agent decides when to search the document, and says so when the answer isn't there.")


@st.cache_resource(show_spinner="Building the search index (first run only)...")
def ensure_index():
    if not Path("data/faiss_index").exists():
        import embed_store
        embed_store.main()
    return True


ensure_index()

with st.sidebar:
    st.subheader("Try asking")
    for q in ["What problems does RAG solve?",
              "Why do chunks overlap?",
              "How can you evaluate a RAG system?",
              "Who won the 2022 World Cup?"]:
        st.markdown(f"- {q}")
    st.markdown("[Source code on GitHub](https://github.com/alexjhawkes/rag-document-assistant)")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        for step in turn.get("trace", []):
            st.caption(f"🔎 searched: “{step['args'].get('query', '')}”")

if question := st.chat_input("Ask a question about the document"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.answer(question)
        st.markdown(result["answer"])
        for step in result["trace"]:
            st.caption(f"🔎 searched: “{step['args'].get('query', '')}”")
    st.session_state.history.append({"role": "assistant", "content": result["answer"], "trace": result["trace"]})
