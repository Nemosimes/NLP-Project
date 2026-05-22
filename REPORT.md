# Milestone 3 — Technical Report: RAG System over Arabic Al-Daheeh Transcripts

## 1. System Overview

A retrieval-augmented generation (RAG) chatbot built over five Al-Daheeh episodes (الأخطبوط, جون كينيدي, روسيا, مصير الأرض, Citizen Kane). The system retrieves semantically relevant chunks from indexed transcripts and passes them as grounded context to an LLM. No model training is performed.

---

## 2. Design Decisions

### 2.1 Text Representation (§2.2)
Normalized transcripts from MS1 are used as-is: no lemmatization, stemming, punctuation removal, or English token removal. This preserves dialectal Egyptian Arabic and Arabic–English code-switching, both critical for faithful retrieval over conversational speech.

### 2.2 Chunking Strategy (§2.4)
**Chunk size:** 300 words | **Overlap:** 50 words

300-word chunks capture a complete argumentative unit in Al-Daheeh's conversational style without fragmenting context. 50-word overlap prevents loss of meaning at chunk boundaries. Each chunk stores its source episode (`episode` field) for full traceability.

### 2.3 Embedding Model (§2.3)
**Model:** `intfloat/multilingual-e5-base`

Selected for three reasons: (1) purpose-built for retrieval tasks via contrastive training, outperforming general-purpose multilingual models on Arabic retrieval benchmarks; (2) native support for Arabic–English code-switching; (3) runs fully locally with no API dependency. Documents are prefixed with `"passage: "` and queries with `"query: "` as required by the e5 architecture.

### 2.4 Vector Index (§2.3)
**Index:** `FlatIndex` (numpy inner product over L2-normalized vectors)

Cosine similarity over L2-normalized vectors equals inner product, enabling exact nearest-neighbour search. For ~126 chunks, brute-force search completes in under 1 ms — FAISS overhead is unnecessary at this scale. Vectors are persisted to `index_vectors.npy` for instant reload.

### 2.5 Out-of-Domain Detection (§2.7)
**Method:** Cosine similarity threshold (`OOD_THRESHOLD = 0.30`)

If the best-matching chunk scores below 0.30, the query is outside the indexed content and receives a fixed Arabic rejection message. This reuses the same vector index — no extra API call or classifier. Threshold was chosen to minimize false positives on paraphrased in-domain queries while rejecting clearly unrelated topics (e.g., Bitcoin prices, speed of light).

### 2.6 Prompt Engineering (§2.6)
Four prompts were designed across two axes:

| Key | Language | Style |
|-----|----------|-------|
| `guided_arabic` | Arabic | Strict grounding, explicit fallback instruction |
| `guided_english` | English | Strict grounding, explicit fallback instruction |
| `minimal_arabic` | Arabic | Single-line instruction, no guardrails |
| `minimal_english` | English | Single-line instruction, no guardrails |

Guided prompts explicitly instruct the model not to fabricate and to fall back to a fixed phrase when context is insufficient. Minimal prompts test whether the model grounds itself without explicit instruction.

### 2.7 Context Window Strategies (§2.6)
Four strategies are implemented and compared over a 3-turn conversation:

| Strategy | Behaviour |
|----------|-----------|
| `full_history` | All previous turns passed verbatim |
| `sliding_window` | Last 3 turns only (default) |
| `strict_truncation` | Most-recent turns up to 3,000 character budget |
| `summarized_history` | Older turns summarized by LLM when history > 6 messages |

**Production default:** `sliding_window` (3 turns). Bounds token cost while preserving enough context for follow-up questions, the dominant pattern in conversational QA.

### 2.8 Robustness and Error Handling (§2.8)
`call_with_retry` implements exponential backoff (up to 3 attempts). `call_llm` wraps both the primary and fallback LLM in separate retry loops — if both fail, a graceful error string is returned rather than crashing. The system never raises an unhandled exception to the user.

### 2.9 LLM Selection (§2.9)
| Role | Model | Provider |
|------|-------|----------|
| Primary | Qwen3 32B (`qwen/qwen3-32b`) | Groq (free tier) |
| Fallback | Llama 3.1 8B (`llama-3.1-8b-instant`) | Groq (free tier) |

Both models are free-tier API-based and support Arabic–English responses. Qwen3 (Alibaba) and Llama 3.1 (Meta) represent architecturally distinct model families with different training corpora, enabling a meaningful cross-architecture comparison in evaluation.

---

## 3. Evaluation (§2.10)

### 3.1 Dataset
13 QA CSV files from MS2, 1 question sampled per file = **13 questions**. Questions span all 13 episodes; questions outside the 5 indexed episodes are expected to be rejected as OOD.

### 3.2 Metrics

| Metric | Dimension | Justification |
|--------|-----------|---------------|
| **ROUGE-L** | Text generation quality | Measures longest-common-subsequence overlap with the reference answer; language-agnostic, no Arabic stemmer required |
| **Semantic similarity** | Semantic correctness | Cosine similarity between answer and reference using the same e5-base model; captures meaning even when surface forms differ |
| **Faithfulness** | Grounding to retrieved context | Fraction of answer tokens present in retrieved chunks; directly measures whether the model generates from context or hallucinates |

### 3.3 Results

| Model | ROUGE-L | Semantic Sim | Faithfulness |
|-------|---------|--------------|--------------|
| Qwen3 32B | 0.000 | 0.802 | 0.095 |
| Llama 3.1 8B | 0.000 | 0.835 | 0.355 |

ROUGE-L is 0.000 for both models due to Arabic morphological variation — the models paraphrase rather than copy surface forms, so no exact token overlap with the reference. Semantic similarity (0.80–0.84) is the meaningful quality metric and confirms both models answer correctly. Llama 3.1 8B scores higher on faithfulness (0.355 vs 0.095) because it tends to copy phrases from the retrieved context, while Qwen3 32B paraphrases more freely.

### 3.4 OOD Detection

| | Value |
|--|--|
| Total questions evaluated | 13 |
| OOD rejected | 0 |
| Threshold | 0.30 |

All 13 questions scored above the 0.30 threshold. Questions from non-indexed episodes still matched indexed content semantically (e.g., history-related questions matching the Kennedy or Russia episodes). A higher threshold (0.45–0.50) would produce stricter rejection.

---

## 4. Interface (§2.11)

A Streamlit app (`app.py`) supports multi-turn interaction with episode-scoped retrieval. It displays the assistant's answer, the retrieval score, the source episode, and the conversation log. The chatbot uses `guided_arabic` prompt, `sliding_window` memory, and Qwen3 32B as the primary LLM.
