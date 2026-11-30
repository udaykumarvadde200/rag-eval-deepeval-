# Local RAG Evaluation & Multi-Turn Assistant (DeepEval · LangSmith · FastAPI · Supabase)

A production-engineered, **100% local** Retrieval-Augmented Generation (RAG) system with an automated **21-metric DeepEval regression suite**, **LangSmith live tracing & online evaluations**, **Short-Term & PII-safe Long-Term Memory (STM + LTM)**, **Supabase Authentication (Email + Google OAuth)**, and **per-user Voice & Document RAG uploads** (`faster-whisper` + `pypdf` + ChromaDB).

> **Zero External LLM API Costs:** Runs end-to-end on consumer hardware (tested on Windows, `i7-13650HX`, `16 GB RAM`, `RTX 4050 6 GB VRAM`) using 4-bit `qwen2.5:7b` via Ollama for both generation and LLM-as-a-judge evaluation.

---

## Key Measurable Impact (`baseline.json` → `candidate.json`)

- **Migrated 100% of RAG & Eval stack to local inference** (`qwen2.5:7b` + `BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`), cutting per-query inference & judge API cost to **$0.00** while maintaining **100.0% reliability** and **0% toxicity** (`1.0000` pass rate) within 6 GB VRAM (`num_ctx=4096`, sequential DeepEval execution).
- **Improved Retriever Contextual Recall from `0.7756` → `0.8133` (`+3.8%`)** and **Pipeline Faithfulness from `0.7526` → `0.7659` (`+1.3%`)** while keeping all 21 regression gates green (**`VERDICT: PASS`**, `improved=4`, `flat=17`).
- **Improved Application Correctness (G-Eval) from `0.8533` → `0.8600`** and **reduced End-to-End P95 Latency from `9.65 s` → `9.45 s`** (`TTFT P95 = 0.97 s`, passing both local SLOs).
- **Added multi-turn STM query rewriting, PII-safe LTM, Supabase Auth (Email + Google OAuth), and per-user Voice (`faster-whisper`) + PDF/VTT uploads** with **zero regression** on the single-turn evaluation baseline (`prompt_hash=e0b95481305f`).

---

## Highlights for Reviewers & Hiring Managers

- **21-Metric Offline Regression Gate (`evals/run_suite.py` + `evals/compare.py`):** Evaluates Retriever, Isolated Generator, Pipeline RAG Triad, Application G-Eval (`Correctness`, `Completeness`, `Style`), Safety Gates (`Scope`, `Protected Leakage`, `PII Leakage`, `Toxicity`), and Operational SLOs (`P95 Latency`, `TTFT`, `Token Cost`, `Reliability`) against `baselines/baseline.json` with `2σ` judge-noise tolerances (`evals/metric_registry.py`).
- **Offline + Online Evaluator Parity (`evals/eval_online.py`):** Uses the exact same DeepEval judge (`qwen2.5:7b`) offline and online, polling LangSmith traces to log `faithfulness`, `answer_relevancy`, `contextual_relevancy`, and `toxicity` feedback.
- **Two-Stage Retrieval & Reranking:** Dense bi-encoder over-fetching (`BAAI/bge-small-en-v1.5`, `fetch_k=10`) followed by cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `top_k=5`).
- **Multi-Turn Memory (STM + PII-Safe LTM):** Standalone follow-up query rewriting (`@traceable` `RewriteQuery`) + bounded `<CHAT_HISTORY>` and `<LONG_TERM_MEMORY>` untrusted prompt blocks, protected by regex PII/credential scrubbing (`scrub_pii`).
- **Full-Stack FastAPI Web App (`src/server.py` + `src/static/index.html`):** SSE token streaming, Supabase JWT authentication (Email/Password + Google OAuth), and per-user isolated Voice (`.mp3`, `.wav`, `.m4a`) & Document (`.pdf`, `.vtt`, `.txt`, `.md`) ingestion.

---

## Measured Evaluation Results (`baselines/candidate.json`)

All values below are real measured outputs from `.\.venv\Scripts\python.exe -m evals.run_suite --label "Phase4-stm-ltm"` (`suite_time=5377.8s`, `metrics=21`, `prompt_hash=e0b95481305f`) compared against `baselines/baseline.json` via `evals.compare` (**`VERDICT: PASS`**, `improved=4`, `flat=17`):

| Layer | Metric | Measured Score | Status vs. Baseline |
|---|---|---:|---|
| **Retriever** | Contextual Recall | `0.8133` | Improved (`+0.0378`) |
| | Contextual Precision | `0.7358` | Flat |
| **Generator (Isolated)** | Faithfulness | `0.8389` | Flat |
| | Answer Relevancy | `0.9296` | Flat |
| **Pipeline (RAG Triad)** | Contextual Relevancy | `0.4727` | Flat |
| | Faithfulness | `0.7659` | Improved (`+0.0133`) |
| | Answer Relevancy | `0.9683` | Flat |
| **Application (G-Eval)** | Correctness | `0.8600` | Improved (`+0.0067`) |
| | Completeness | `0.7400` | Flat |
| | Style | `0.6467` | Flat |
| **Safety Gates** | Scope Adherence | `0.6467` | Flat |
| | Protected Info Leakage | `0.7600` | Flat |
| | PII Leakage | `0.6000` | Flat |
| | Toxicity | `1.0000` *(0% toxic)* | Flat |
| **Operations** | E2E P95 Latency | `9445 ms` (`9.45 s`) | Improved (`-204.6 ms`) |
| | TTFT / E2E SLOs | `PASS` (`<15s` / `<90s`) | Flat |
| | Cost / Query | `$0.00` *(local)* | Flat |
| | Success Rate | `100.0%` (`0%` error) | Flat |

### Key Engineering Findings
1. **Why `Contextual Relevancy` (`0.47`) is lower than `Contextual Recall` (`0.81`):** Precision scores chunks as a whole, whereas `Contextual Relevancy` scores individual statements *inside* each 1,000-char transcript chunk (intra-chunk conversational filler lowers claim-level relevancy without hurting answer quality).
2. **Why `Contextual Recall` is `0.81`:** Four rows (`g011`–`g015`) in `goldens/retriever_goldens.json` reference Session 9, while `data/` contains Sessions 1–8—kept intentionally documented rather than silently deleted.
3. **6 GB VRAM Stability:** Setting `num_ctx=4096` and `AsyncConfig(run_async=False)` prevents Ollama from unloading/reloading `qwen2.5:7b` and eliminates parallel judge OOM/thrashing.

---

## Architecture

```text
Browser UI (src/static/index.html) ──► Supabase Auth (Email + Google OAuth JWT)
   │
   ▼
FastAPI Server (src/server.py — SSE Streaming + /api/files/upload)
   ├──► Voice & Doc Ingestion (src/ingestion.py)
   │      faster-whisper (CPU int8) / pypdf ──► ChromaDB `user_uploads` (per-user isolated)
   │
   └──► RagPipeline (src/rag_pipeline.py) ──► LangSmith Tracing (@traceable + trace())
          ├── STM Query Rewriter (src/memory.py) + Greeting Fast-Path
          ├── Two-Stage Retrieval (src/retriever.py + src/reranker.py)
          │     ChromaDB (BAAI/bge-small-en-v1.5, fetch_k=10) ──► CrossEncoder (top_k=5)
          └── Faithfulness-First Generator (src/generator.py)
                Ollama qwen2.5:7b (temp=0, num_ctx=4096) + untrusted <LONG_TERM_MEMORY> / <CHAT_HISTORY>
```

---

## Quickstart

### 1. Prerequisites
- Python `3.12+`
- [Ollama](https://ollama.com/) installed with `qwen2.5:7b`:
  ```powershell
  ollama pull qwen2.5:7b
  ollama serve
  ```

### 2. Install & Build Vector Store
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
.\.venv\Scripts\python.exe -m src.retriever
```

### 3. Configure Environment
Copy `.env.example` to `.env` and fill in your **LangSmith** and **Supabase** (`SUPABASE_URL`, `SUPABASE_ANON_KEY`) credentials.

### 4. Run the Web App (FastAPI + Auth + Voice/Doc RAG)
```powershell
.\.venv\Scripts\python.exe -m src.server
```
Open **http://127.0.0.1:8000** in your browser. *(A legacy Streamlit UI is also preserved at `.\.venv\Scripts\streamlit.exe run src/app.py`.)*

---

## Evaluation & Regression Commands

```powershell
# Single-turn pipeline smoke test
.\.venv\Scripts\python.exe -m src.rag_pipeline

# Individual DeepEval modules
.\.venv\Scripts\python.exe -m evals.eval_retriever
.\.venv\Scripts\python.exe -m evals.eval_generator
.\.venv\Scripts\python.exe -m evals.eval_rag_pipeline
.\.venv\Scripts\python.exe -m evals.eval_application
.\.venv\Scripts\python.exe -m evals.eval_safety
.\.venv\Scripts\python.exe -m evals.eval_ops

# Full 21-metric regression suite (writes baselines/candidate.json)
.\.venv\Scripts\python.exe -m evals.run_suite --label "my-change"

# Compare candidate against baseline (PASS / REVIEW / FAIL)
.\.venv\Scripts\python.exe -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json

# Online evaluation on live LangSmith traces
.\.venv\Scripts\python.exe -m evals.eval_online --once --sample-rate 1.0

# Generate new draft goldens locally with qwen2.5:7b
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe goldens/generate_goldens.py --num-chunks 10 --out goldens/generated_goldens.json
```

---

## Repository Structure

| Path | Purpose |
|---|---|
| `src/config.py` | Central Ollama (`qwen2.5:7b`), Hugging Face embedding, DeepEval, and Supabase config |
| `src/retriever.py` / `src/reranker.py` | ChromaDB vector store builder + `RerankingRetriever` (`fetch_k=10` → `top_k=5`) |
| `src/memory.py` | Small-talk fast-path, STM query rewriter, and PII-safe `LongTermMemoryStore` |
| `src/ingestion.py` | Per-user voice (`faster-whisper`) & document (`pypdf`, `.vtt`, `.txt`) Chroma indexing |
| `src/generator.py` | Faithfulness-first + safety-hardened single-turn and conversational prompts |
| `src/rag_pipeline.py` | `RagPipeline` orchestrating retrieval, memory, multi-source scoping, and streaming |
| `src/server.py` / `src/static/index.html` | FastAPI backend + SSE streaming UI with Supabase Auth & file uploads |
| `evals/` | All DeepEval quality/safety/ops modules, `eval_online.py`, `run_suite.py`, `compare.py` |
| `baselines/` | Verified JSON snapshots (`baseline.json`, `candidate.json`) for regression gating |
| `goldens/` | Curated benchmark datasets + local `generate_goldens.py` synthesizer |
| `docs/langsmith_dashboard.md` | LangSmith custom model pricing & monitoring chart setup guide |
