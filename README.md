# Local RAG + DeepEval + LangSmith + Multi-Turn Chatbot (STM & LTM)

A fully local, production-style Retrieval-Augmented Generation (RAG) course teaching assistant built with **Ollama (`qwen2.5:7b`)**, **Hugging Face (`BAAI/bge-small-en-v1.5`)**, **ChromaDB**, **Cross-Encoder Reranking**, **DeepEval (offline + online)**, **LangSmith**, and **Streamlit** with **Short-Term Memory (STM)** and **PII-safe Long-Term Memory (LTM)**.

---

## Architecture

```text
User Query (+ optional STM history & LTM profile)
   │
   ▼
[STM Query Rewriter] (src/memory.py, only when history exists)
   │  Rewrites follow-ups ("How does it differ?") -> standalone query
   ▼
[Retriever + Reranker] (src/retriever.py -> src/reranker.py)
   │  ChromaDB (BAAI/bge-small-en-v1.5, fetch_k=10)
   │  -> CrossEncoder (ms-marco-MiniLM-L-6-v2, top_k=5)
   ▼
[Faithfulness-First Generator] (src/generator.py)
   │  qwen2.5:7b via ChatOllama (temperature=0, num_ctx=4096)
   │  Untrusted XML blocks: <LONG_TERM_MEMORY>, <CHAT_HISTORY>,
   │                        <COURSE_CONTEXT>, <STUDENT_QUESTION>
   ▼
[Streamlit UI] (src/app.py) + [LangSmith Tracing & Online Evals]
```

### Key Features
- **Zero External LLM API Keys Required:** Runs 100% locally on consumer hardware (tested on 6 GB VRAM RTX 4050 with `qwen2.5:7b` 4-bit quantized, `num_ctx=4096`, and sequential DeepEval execution).
- **Two-Stage Retrieval:** Dense vector over-fetching (`fetch_k=10`) with `BAAI/bge-small-en-v1.5` followed by cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `top_k=5`).
- **Short-Term Memory (STM):** Bounded conversation history (`<CHAT_HISTORY>`) + standalone follow-up query rewriting (`@traceable` `RewriteQuery`) before retrieval.
- **PII-Safe Long-Term Memory (LTM):** Per-profile JSON persistence under `memory_store/` storing learning preferences, explored topics, weak areas, and session summaries, protected by both LLM privacy rules and regex PII/credential scrubbing (`scrub_pii`).
- **LangSmith Observability + Online Evals:** Full trace spans (`RagPipeline`, `RerankingRetriever`, `RewriteQuery`, `ChatOllama`) plus `evals/eval_online.py` scoring `faithfulness`, `answer_relevancy`, `contextual_relevancy`, and `toxicity`.
- **21-Metric Offline DeepEval Regression Suite:** Retriever (`ContextualRecall`, `ContextualPrecision`), isolated Generator, Pipeline RAG Triad, G-Eval Application (`Correctness`, `Completeness`, `Style`), Safety Gates (`Scope`, `Protected Leakage`, `PII Leakage`, `Toxicity`), and Operational SLOs (`Latency`, `Cost/Tokens`, `Reliability`) with `baselines/baseline.json` comparison via `evals.compare`.

---

## Quickstart

### 1. Prerequisites
- Python `3.12+`
- [Ollama](https://ollama.com/) installed and running with `qwen2.5:7b` pulled:
  ```powershell
  ollama pull qwen2.5:7b
  ```

### 2. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```

### 3. Build the Vector Store
```powershell
.\.venv\Scripts\python.exe -m src.retriever
```

### 4. Configure Environment (Optional for LangSmith)
Copy `.env.example` to `.env` and fill in your LangSmith API key if you want tracing and online evaluations.

### 5. Run the Multi-Turn Chatbot UI
```powershell
.\.venv\Scripts\streamlit.exe run src/app.py
```

---

## Evaluation & Regression Commands

```powershell
# Single-turn pipeline smoke test
.\.venv\Scripts\python.exe -m src.rag_pipeline

# Online evaluation on recent LangSmith traces (faithfulness, answer_relevancy, contextual_relevancy, toxicity)
.\.venv\Scripts\python.exe -m evals.eval_online --once --sample-rate 1.0

# Full offline DeepEval + Ops suite (writes baselines/candidate.json)
.\.venv\Scripts\python.exe -m evals.run_suite --label "my-change"

# Regression comparison against baseline
.\.venv\Scripts\python.exe -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json
```

---

## Project Structure

- `src/config.py` — Central Ollama, Hugging Face embedding, and sequential DeepEval configuration.
- `src/retriever.py` — ChromaDB vector store builder and loader (`data/*.vtt` -> `chroma_store/`).
- `src/reranker.py` — Two-stage `RerankingRetriever` (`fetch_k=10` -> `top_k=5`).
- `src/memory.py` — STM history formatting, query rewriting, and PII-safe `LongTermMemoryStore`.
- `src/generator.py` — Faithfulness-first + safety-hardened single-turn and conversational prompts & streaming.
- `src/rag_pipeline.py` — `RagPipeline` orchestrating retrieval, memory, and generation (`invoke` & `stream`).
- `src/app.py` — Streamlit multi-turn chat UI with STM/LTM toggles, profile controls, and streaming.
- `evals/` — Offline DeepEval modules, `eval_ops.py`, `eval_online.py`, `run_suite.py`, `compare.py`, and `metric_registry.py`.
- `docs/langsmith_dashboard.md` — LangSmith custom model pricing and dashboard setup guide.
