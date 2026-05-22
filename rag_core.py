"""
rag_core.py  —  Milestone 3: RAG System Core
=============================================
All logic used by MS3.ipynb and app.py lives here.

Exports
-------
Functions : chunk_text, embed_passages, embed_query, build_index,
            save_artifacts, load_artifacts, retrieve, call_llm, get_embed_model
Constants : PROMPTS, STRATEGIES, OOD_THRESHOLD, OOD_REJECTION
Classes   : RAGChatbot, FlatIndex
Re-exports: SystemMessage, HumanMessage, AIMessage  (from langchain_core)
"""

from __future__ import annotations

import json
import os
import time
import numpy as np
from pathlib import Path
from typing import Optional

# ── LangChain message types (re-exported so notebook can import them here) ────
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ── sentence-transformers (local embedding, no API cost) ──────────────────────
from sentence_transformers import SentenceTransformer

# ── LangChain LLM clients ─────────────────────────────────────────────────────
from langchain_groq import ChatGroq

# ── Artifact paths ────────────────────────────────────────────────────────────
_VECTORS_PATH  = Path("index_vectors.npy")
_CHUNKS_PATH   = Path("chunks_metadata.json")

# ─────────────────────────────────────────────────────────────────────────────
# §2.7  OOD threshold & rejection message
# ─────────────────────────────────────────────────────────────────────────────
OOD_THRESHOLD = 0.30          # cosine similarity below this → out-of-domain
OOD_REJECTION = (
    "عذراً، هذا السؤال خارج نطاق المحتوى المتاح. "
    "يمكنني فقط الإجابة عن الموضوعات الواردة في حلقات الدحيح المُفهرسة."
)

# ─────────────────────────────────────────────────────────────────────────────
# §2.6  Prompt variants  —  2 languages × 2 detail levels
# ─────────────────────────────────────────────────────────────────────────────
PROMPTS: dict[str, str] = {

    # ── Guided Arabic (production default) ────────────────────────────────────
    # Strict grounding instructions in Arabic; explicit fallback wording;
    # instructs the model to cite the source episode.
    "guided_arabic": (
        "أنت مساعد متخصص في الإجابة على الأسئلة بناءً على محتوى برنامج الدحيح فقط.\n"
        "قواعد صارمة يجب الالتزام بها:\n"
        "١. أجب فقط من المعلومات الواردة في السياق المقدم أدناه.\n"
        "٢. إذا لم تجد الإجابة في السياق، قل بالضبط: "
        "«لا تتوفر هذه المعلومات في المحتوى المتاح».\n"
        "٣. لا تستخدم أي معلومات خارج السياق المقدم.\n"
        "٤. اذكر اسم الحلقة المصدر عند الإجابة.\n"
        "٥. يمكنك الإجابة باللغة التي طُرح بها السؤال (عربي أو إنجليزي)."
    ),

    # ── Guided English ────────────────────────────────────────────────────────
    # Same strict rules, system prompt in English.
    # Tests whether instruction language shifts grounding quality.
    "guided_english": (
        "You are an assistant that answers questions strictly from the provided context "
        "taken from Al-Daheeh episodes.\n"
        "Strict rules:\n"
        "1. Only use information present in the context below.\n"
        "2. If the answer is not in the context, say exactly: "
        "'This information is not available in the provided content'.\n"
        "3. Do not use any outside knowledge.\n"
        "4. Cite the source episode name in your answer.\n"
        "5. You may respond in the language the question was asked in."
    ),

    # ── Minimal Arabic ────────────────────────────────────────────────────────
    # Single-sentence instruction, no guardrails, no fallback wording.
    # Baseline to measure how much the guided prompt actually helps.
    "minimal_arabic": "أجب على السؤال التالي بناءً على السياق المقدم.",

    # ── Minimal English ───────────────────────────────────────────────────────
    # Weakest possible prompt — one sentence, English.
    "minimal_english": "Answer the following question based on the provided context.",
}

# ─────────────────────────────────────────────────────────────────────────────
# §2.6  Context window strategies
# ─────────────────────────────────────────────────────────────────────────────
STRATEGIES: dict[str, str] = {
    "full_history":       "full_history",
    "sliding_window":     "sliding_window",    # default — last 3 turns
    "strict_truncation":  "strict_truncation",
    "summarized_history": "summarized_history",
}

# ─────────────────────────────────────────────────────────────────────────────
# Embedding model  (singleton — loaded once, reused everywhere)
# ─────────────────────────────────────────────────────────────────────────────
_embed_model: Optional[SentenceTransformer] = None


def get_embed_model() -> SentenceTransformer:
    """Return the shared multilingual-e5-base model, loading it on first call."""
    global _embed_model
    if _embed_model is None:
        # §2.3: multilingual-e5-base — purpose-built for retrieval,
        # covers Arabic + English code-switching, runs locally (no API cost).
        _embed_model = SentenceTransformer("intfloat/multilingual-e5-base")
    return _embed_model


# ─────────────────────────────────────────────────────────────────────────────
# §2.4  Chunking
# ─────────────────────────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    episode: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict]:
    """
    Split *text* into overlapping word-based chunks.

    Design rationale
    ----------------
    • 300 words  — captures a complete argumentative unit in conversational Arabic
    • 50-word overlap — bridges context loss at chunk boundaries (≈1-2 sentences)
    • Word-based (not char/token) — language-agnostic; Arabic char density varies
    • Each chunk stores its source episode for §2.4 traceability
    """
    words  = text.split()
    chunks = []
    start  = 0
    idx    = 0

    while start < len(words):
        end        = start + chunk_size
        chunk_words = words[start:end]
        chunk_text_ = " ".join(chunk_words)

        chunks.append({
            "id":      f"{episode}_{idx}",
            "episode": episode,
            "text":    chunk_text_,
        })

        idx   += 1
        start += chunk_size - overlap   # slide forward by (chunk_size - overlap)

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# §2.3  Embedding helpers
# ─────────────────────────────────────────────────────────────────────────────
def embed_passages(texts: list[str]) -> np.ndarray:
    """
    Encode a list of passage strings with the required 'passage:' prefix.

    The e5 model was trained with asymmetric prefixes:
      'query:'   for questions
      'passage:' for documents
    Omitting them degrades retrieval quality because the model's training
    signal distinguished the two embedding spaces.
    """
    model   = get_embed_model()
    prefixed = [f"passage: {t}" for t in texts]
    vecs    = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=True)
    return vecs.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Encode a single query string with the required 'query:' prefix."""
    model = get_embed_model()
    vec   = model.encode([f"query: {query}"], normalize_embeddings=True)
    return vec.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# §2.3  Vector index  —  FlatIndex (numpy inner product = cosine similarity)
# ─────────────────────────────────────────────────────────────────────────────
class FlatIndex:
    """
    Pure-numpy exact nearest-neighbour search.

    Design rationale
    ----------------
    • ~126 chunks → approximate NN (FAISS) gives zero benefit; no DLL dependency
    • Vectors are L2-normalised → inner product == cosine similarity
    • Sub-millisecond search for this corpus size
    • Saved as .npy for instant reload (no re-embedding needed)
    """

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors          # shape: (N, D), float32, L2-normalised
        self.ntotal  = len(vectors)

    def search(self, query_vec: np.ndarray, k: int = 5):
        """
        Return (scores, indices) for the top-k most similar vectors.
        query_vec shape: (1, D) or (D,)
        """
        q = query_vec.flatten()
        scores = self.vectors @ q           # inner product over normalised vecs
        top_k  = np.argsort(scores)[::-1][:k]
        return scores[top_k], top_k


def build_index(embeddings: np.ndarray) -> FlatIndex:
    """Wrap a numpy embedding matrix in a FlatIndex."""
    return FlatIndex(embeddings)


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────
def save_artifacts(index: FlatIndex, chunks: list[dict]) -> None:
    """Save index vectors and chunk metadata to disk."""
    np.save(_VECTORS_PATH, index.vectors)
    _CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_artifacts() -> tuple[FlatIndex, list[dict]]:
    """Load index and chunks saved by save_artifacts. Raises FileNotFoundError if missing."""
    if not _VECTORS_PATH.exists() or not _CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "index_vectors.npy or chunks_metadata.json not found. "
            "Run MS3.ipynb Steps 1-5 first."
        )
    vectors = np.load(_VECTORS_PATH)
    chunks  = json.loads(_CHUNKS_PATH.read_text(encoding="utf-8"))
    return FlatIndex(vectors), chunks


# ─────────────────────────────────────────────────────────────────────────────
# §2.7  Retrieval  +  OOD detection
# ─────────────────────────────────────────────────────────────────────────────
def retrieve(
    query: str,
    index: FlatIndex,
    chunks: list[dict],
    k: int = 5,
) -> tuple[Optional[list[dict]], float]:
    """
    Embed *query*, search the index, apply OOD threshold.

    Returns
    -------
    (results, max_score)
        results   — list of {'chunk': dict, 'score': float}, or None if OOD
        max_score — best cosine similarity score (useful for logging)

    OOD method: cosine threshold (§2.7)
    ─────────────────────────────────────
    Reuses the same vector index — no extra model or API call needed.
    If best-matching chunk scores below OOD_THRESHOLD, the query has no
    meaningful overlap with the indexed corpus → rejected as out-of-domain.
    Threshold is a tunable constant; calibrate against evaluation set.
    """
    q_vec             = embed_query(query)
    scores, indices   = index.search(q_vec, k=k)
    max_score         = float(scores[0]) if len(scores) > 0 else 0.0

    if max_score < OOD_THRESHOLD:
        return None, max_score

    results = [
        {"chunk": chunks[int(i)], "score": float(s)}
        for s, i in zip(scores, indices)
    ]
    return results, max_score


# ─────────────────────────────────────────────────────────────────────────────
# §2.9  LLM clients  —  Qwen3-32B (primary)  +  Groq Llama 3.1 8B (fallback)
# ─────────────────────────────────────────────────────────────────────────────
def _make_qwen_client():
    """
    Qwen3-32B via Groq free tier — primary model.
    High quality, strong Arabic, large context.
    Same provider as the fallback (Groq), different model name.
    """
    return ChatGroq(
        model="qwen/qwen3-32b",
        groq_api_key=os.environ.get("GROQ_API_KEY", ""),
        temperature=0.1,
    )


def _make_groq_client():
    """
    Llama 3.1 8B via Groq — fast, free-tier, Arabic-capable.
    Fallback model: used when primary fails or is rate-limited.
    """
    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.environ.get("GROQ_API_KEY", ""),
        temperature=0.1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# §2.8  call_llm — retry + exponential backoff + fallback model
# ─────────────────────────────────────────────────────────────────────────────
def call_llm(
    messages: list,
    llm_name: str = "qwen",
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> str:
    """
    Call the specified LLM with automatic retry and model fallback.

    Robustness strategy (§2.8)
    --------------------------
    1. Try the requested model up to *max_retries* times.
    2. Between retries: exponential backoff (base_delay * 2^attempt).
       Rationale: hammering a rate-limited API makes it worse; spacing out
       retries gives the service time to recover.
    3. If all retries fail → automatically fall back to the other model.
    4. Never crashes — returns OOD_REJECTION string as last resort.
    """
    order = ["qwen", "groq"] if llm_name == "qwen" else ["groq", "qwen"]

    for model_name in order:
        client = _make_groq_client() if model_name == "groq" else _make_qwen_client()
        if client is None:
            continue

        for attempt in range(max_retries):
            try:
                response = client.invoke(messages)
                return response.content
            except Exception as e:
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    print(f"  [{model_name}] attempt {attempt+1} failed: {e}. "
                          f"Retrying in {delay:.1f}s …")
                    time.sleep(delay)
                else:
                    print(f"  [{model_name}] all {max_retries} attempts failed: {e}. "
                          f"Switching model …")

    # All models exhausted — never crash, return safe fallback
    return OOD_REJECTION


# ─────────────────────────────────────────────────────────────────────────────
# §2.6  Context window strategies — applied inside RAGChatbot
# ─────────────────────────────────────────────────────────────────────────────
_SLIDING_WINDOW_SIZE   = 3      # turns kept in sliding window
_TRUNCATION_CHAR_LIMIT = 3000   # character budget for strict truncation
_SUMMARIZE_THRESHOLD   = 6      # messages before summarization triggers


def _apply_strategy(
    history: list,
    strategy: str,
    llm_name: str,
) -> list:
    """
    Trim or transform *history* according to the chosen context strategy.

    full_history
        All previous turns passed unchanged. Token count grows unboundedly.
        Risk: hits model context limit on long conversations.

    sliding_window  (default — 3 turns)
        Keep only the last N human+assistant turn pairs.
        Bounds token overhead while preserving follow-up question context.
        Sweet spot for conversational QA where the dominant pattern is
        "what about X?" / "and then what?" within a short window.

    strict_truncation
        Keep most-recent turns until cumulative character budget is reached.
        Blunt but predictable; oldest turns are dropped first.

    summarized_history
        Once history exceeds _SUMMARIZE_THRESHOLD messages, call the LLM
        to summarize older turns into a single compact paragraph that
        replaces them. Preserves meaning at lower token cost.
        Trade-off: adds one extra LLM call per summarization trigger.
    """
    if not history:
        return history

    if strategy == "full_history":
        return history

    if strategy == "sliding_window":
        # Keep last (window_size * 2) messages = window_size human+assistant pairs
        keep = _SLIDING_WINDOW_SIZE * 2
        return history[-keep:] if len(history) > keep else history

    if strategy == "strict_truncation":
        kept, total_chars = [], 0
        for msg in reversed(history):
            total_chars += len(msg.content)
            if total_chars > _TRUNCATION_CHAR_LIMIT:
                break
            kept.append(msg)
        return list(reversed(kept))

    if strategy == "summarized_history":
        if len(history) <= _SUMMARIZE_THRESHOLD:
            return history
        # Summarize older turns, keep recent ones intact
        older  = history[:-_SLIDING_WINDOW_SIZE * 2]
        recent = history[-_SLIDING_WINDOW_SIZE * 2:]
        summary_prompt = [
            SystemMessage(content="Summarize the following conversation concisely in 2-3 sentences."),
            HumanMessage(content="\n".join(
                f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                for m in older
            )),
        ]
        try:
            summary_text = call_llm(summary_prompt, llm_name=llm_name)
            summary_msg  = SystemMessage(content=f"[Earlier conversation summary]: {summary_text}")
            return [summary_msg] + recent
        except Exception:
            # If summarization fails, fall back to sliding window
            return recent

    # Unknown strategy — return as-is
    return history


# ─────────────────────────────────────────────────────────────────────────────
# §2.5  RAGChatbot — multi-turn conversational interface
# ─────────────────────────────────────────────────────────────────────────────
class RAGChatbot:
    """
    Multi-turn RAG chatbot using LangChain message objects for memory.

    Memory design (§2.5)
    ---------------------
    History is stored as a list of LangChain HumanMessage / AIMessage objects.
    Before each LLM call, _apply_strategy() trims the history according to
    the chosen context_strategy. This keeps the interface clean while allowing
    all four strategies to be swapped at construction time.

    Parameters
    ----------
    index            : FlatIndex built in Step 5
    chunks           : list of chunk dicts built in Step 3
    prompt_key       : key into PROMPTS dict (default: 'guided_arabic')
    context_strategy : key into STRATEGIES dict (default: 'sliding_window')
    llm_name         : 'qwen' or 'groq'
    """

    def __init__(
        self,
        index: FlatIndex,
        chunks: list[dict],
        prompt_key: str = "guided_arabic",
        context_strategy: str = "sliding_window",
        llm_name: str = "qwen",
    ):
        self.index            = index
        self.chunks           = chunks
        self.prompt_key       = prompt_key
        self.context_strategy = context_strategy
        self.llm_name         = llm_name
        self.history: list    = []      # list of HumanMessage / AIMessage
        self.logs: list[dict] = []      # full log of every turn

    # ── public API ────────────────────────────────────────────────────────────
    def chat(self, query: str) -> dict:
        """
        Process one user turn and return a log dict.

        Log dict keys
        -------------
        answer    : str   — generated answer (or OOD rejection)
        score     : float — best retrieval cosine similarity
        ood       : bool  — True if query was rejected as out-of-domain
        retrieved : list  — [{'episode': str, 'score': float}, …]  or []
        """
        # 1. Retrieve + OOD check
        retrieved, max_score = retrieve(query, self.index, self.chunks)

        if retrieved is None:
            log = {
                "answer":    OOD_REJECTION,
                "score":     max_score,
                "ood":       True,
                "retrieved": [],
            }
            self.logs.append(log)
            return log

        # 2. Build context string from retrieved chunks
        context = "\n\n".join(
            f"[{r['chunk']['episode']}]\n{r['chunk']['text']}"
            for r in retrieved
        )

        # 3. Apply context window strategy to history
        trimmed_history = _apply_strategy(
            self.history, self.context_strategy, self.llm_name
        )

        # 4. Assemble messages: system + history + new user turn
        user_msg = HumanMessage(
            content=f"السياق:\n{context}\n\nالسؤال: {query}"
        )
        messages = (
            [SystemMessage(content=PROMPTS[self.prompt_key])]
            + trimmed_history
            + [user_msg]
        )

        # 5. Call LLM (with retry + fallback inside call_llm)
        answer = call_llm(messages, llm_name=self.llm_name)

        # 6. Update history with raw query and answer (not context-injected)
        self.history.append(HumanMessage(content=query))
        self.history.append(AIMessage(content=answer))

        # 7. Build and store log
        log = {
            "answer":    answer,
            "score":     max_score,
            "ood":       False,
            "retrieved": [
                {"episode": r["chunk"]["episode"], "score": r["score"]}
                for r in retrieved
            ],
        }
        self.logs.append(log)
        return log

    def reset(self) -> None:
        """Clear conversation history and logs."""
        self.history = []
        self.logs    = []
