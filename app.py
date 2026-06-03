"""
Milestone 3 – Streamlit interface
Multi-turn RAG chatbot with retrieval details and session logs.
Run: streamlit run app.py  (from the ms3/ directory)
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from rag_core import (
    load_artifacts, retrieve, call_llm,
    RAGChatbot, PROMPTS, STRATEGIES,
    OOD_THRESHOLD, OOD_REJECTION,
)

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="الدحيح — RAG Chatbot",
    layout="wide",
    page_icon="📺",
)

# ─── Load index (cached — runs once) ──────────────────────────────────────────
@st.cache_resource(show_spinner="Loading index and embedding model …")
def load_rag():
    return load_artifacts()

try:
    index, chunks = load_rag()
except FileNotFoundError:
    st.error(
        "Index not found. Run **MS3.ipynb** first (Steps 1–5) to build "
        "`index_vectors.npy` and `chunks_metadata.json`."
    )
    st.stop()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")

llm_name   = st.sidebar.selectbox("LLM",               ["qwen", "groq"],         index=0)
prompt_key = st.sidebar.selectbox("Prompt",             list(PROMPTS.keys()),     index=0)
strategy   = st.sidebar.selectbox("Context strategy",   list(STRATEGIES.keys()),  index=1)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**OOD threshold:** `{OOD_THRESHOLD}`")
st.sidebar.markdown(f"**Chunk size:** 300 words / 50 overlap")

if st.sidebar.button("Reset conversation"):
    st.session_state.bot      = RAGChatbot(index, chunks, prompt_key, strategy, llm_name)
    st.session_state.messages = []
    st.rerun()

# ─── Session state init ───────────────────────────────────────────────────────
if "bot" not in st.session_state:
    st.session_state.bot      = RAGChatbot(index, chunks, prompt_key, strategy, llm_name)
    st.session_state.messages = []

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("📺 الدحيح — RAG Chatbot")
st.caption(
    "Answers grounded in retrieved context from:  "
    "**الأخطبوط** · **جون كينيدي** · **روسيا** · **مصير الأرض** · **Citizen Kane**"
)

# ─── Conversation history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "log" in msg and msg["role"] == "assistant":
            log = msg["log"]
            with st.expander("Retrieval details", expanded=False):
                col1, col2 = st.columns(2)
                col1.metric("Max score", f"{log['score']:.3f}")
                col2.metric("OOD", str(log["ood"]))
                if log.get("retrieved"):
                    st.markdown("**Retrieved chunks:**")
                    for r in log["retrieved"]:
                        st.write(f"- `[{r['episode']}]`  score = {r['score']:.3f}")

# ─── Chat input ───────────────────────────────────────────────────────────────
query = st.chat_input("اسأل عن أي حلقة من الدحيح …  /  Ask about any episode …")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating …"):
            log = st.session_state.bot.chat(query)

        st.write(log["answer"])

        with st.expander("Retrieval details", expanded=False):
            col1, col2 = st.columns(2)
            col1.metric("Max score", f"{log['score']:.3f}")
            col2.metric("OOD", str(log["ood"]))
            if log.get("retrieved"):
                st.markdown("**Retrieved chunks:**")
                for r in log["retrieved"]:
                    st.write(f"- `[{r['episode']}]`  score = {r['score']:.3f}")

    st.session_state.messages.append({
        "role":    "assistant",
        "content": log["answer"],
        "log":     log,
    })

# ─── Session logs tab ─────────────────────────────────────────────────────────
if st.session_state.bot.logs:
    with st.expander("📋 Session logs (JSON)", expanded=False):
        st.json(st.session_state.bot.logs)
