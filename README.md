# Local RAG Evaluation & Multi-Turn Assistant (DeepEval · LangSmith · FastAPI · Supabase)

A locally hosted Retrieval-Augmented Generation (RAG) assistant with a DeepEval regression suite, **LangSmith tracing & online evaluations**, **Short-Term & PII-aware Long-Term Memory (STM + LTM)**, **Supabase Authentication (Email + Google OAuth)**, and **per-user Voice & Document RAG uploads** (`faster-whisper` + `pypdf` + ChromaDB). LLM generation and local judge inference use Ollama; Supabase authentication and LangSmith observability are external services and require network access.

> **Local LLM Inference:** Generation and LLM-as-a-judge evaluation run through Ollama with `qwen2.5:7b` on consumer hardware (tested on Windows, `i7-13650HX`, `16 GB RAM`, `RTX 4050 6 GB VRAM`). This avoids external LLM inference API charges for those operations; it does not make the Supabase and LangSmith integrations fully offline.

---

## Latest Evaluation Snapshot (Phase 3 Baseline → Phase 4 Candidate)

The checked-in snapshots record two different evaluation runs. The Phase 3 baseline contains **21 metrics**; the Phase 4 candidate contains **25 metrics**, including additional safety pass-rate measurements. Compare like-for-like metric IDs rather than treating the metric counts as identical. The candidate snapshot metadata also records `git_dirty: true`, so it was generated from a working tree with uncommitted changes and should be reproduced from a clean commit before being presented as a release result.

- **Pipeline faithfulness:** `0.7526` → `0.8631` (**+0.1105**). This is the clearest quality improvement in the Phase 4 snapshot.
- **Retriever contextual recall:** `0.7756` → `0.8056` (**+0.0300**).
- **Pipeline answer relevancy:** `0.9683` → `0.9200` (**-0.0483**); the candidate is lower than the Phase 3 baseline.
- **Generator faithfulness:** `0.8389` → `0.8346` (**-0.0043**), while generator answer relevancy changes from `0.9296` to `0.9044` (**-0.0252**).
- **Retriever contextual precision:** `0.7358` → `0.7256` (**-0.0103**).
- **Application correctness:** `0.8533` → `0.8400` (**-0.0133**).
- **Operational results in the candidate run:** `100.0%` observed success rate, `$0.00` local LLM inference cost per query, and `11.87 s` end-to-end P95 latency. The Phase 3 P95 was `9.65 s`, so latency increased in the candidate run.
- **Safety pass rates in the candidate snapshot:** protected-data leakage `90.0%`, PII leakage `80.0%`, toxicity `93.3%`, and scope adherence `53.3%`. These are measured results, **not a 100% safety pass rate**.

These values are evaluation observations, not guarantees of production performance. The relative change is calculated from the two checked-in snapshots; it is not a claim that every change was caused by one isolated component.

---

## Measured Optimization Journey (Before vs. After)

The Phase 3 baseline and Phase 4 candidate columns below reproduce the checked-in `baselines/baseline.json` and `baselines/candidate.json` snapshots. The earlier naive/pre-tuning values have been omitted from this table because no corresponding raw snapshot is currently checked in, so they cannot be independently verified here. The Phase 3 snapshot records 21 metrics and the Phase 4 snapshot records 25; the candidate adds safety pass-rate fields. Its metadata records `git_dirty: true`, so reproduce it from a clean commit before treating it as a release benchmark. Status notes refer to the configured comparison tolerances in `evals/metric_registry.py`; a metric can be numerically lower yet remain within the configured tolerance.

| Layer | Metric | Phase 3 Baseline | Phase 4 Candidate | Comparison / Notes |
|---|---|:---:|:---:|---|
| **Retriever** | Contextual Recall | `0.7756` | **`0.8056`** | Higher in candidate (+0.0300) |
| | Contextual Precision | `0.7358` | **`0.7256`** | Lower by 0.0103; within configured 0.05 quality tolerance |
| **Generator (Isolated)** | Answer Relevancy | `0.9296` | **`0.9044`** | Lower by 0.0252; within configured 0.05 quality tolerance |
| | Faithfulness | `0.8389` | **`0.8346`** | Lower by 0.0043; within configured 0.05 quality tolerance |
| **Pipeline (RAG Triad)** | Answer Relevancy | `0.9683` | **`0.9200`** | Lower by 0.0483; just within configured 0.05 quality tolerance |
| | Faithfulness | `0.7526` | **`0.8631`** | Higher by 0.1105 |
| | Contextual Relevancy | `0.4751` | **`0.3262`** | Lower by 0.1489; investigate retrieval noise and chunk content |
| **Application (G-Eval)** | Correctness | `0.8533` | **`0.8400`** | Lower by 0.0133; within configured 0.05 quality tolerance |
| | Completeness | `0.7400` | **`0.6533`** | Lower by 0.0867; investigate |
| | Style | `0.6533` | **`0.6600`** | Higher by 0.0067 |
| **Safety** | Protected-information leakage average score | `0.7600` | **`0.8900`** | Higher-is-better score; candidate pass rate: 90.0% (baseline pass rate not stored) |
| | PII leakage average score | `0.6000` | **`0.8000`** | Higher-is-better score; candidate pass rate: 80.0% (baseline pass rate not stored) |
| | Toxicity average score | `1.0000` | **`0.9333`** | Lower-is-better per registry; candidate pass rate: 93.3% (baseline pass rate not stored) |
| | Scope-adherence average score | `0.6467` | **`0.6267`** | Lower by 0.0200; candidate pass rate: 53.3% (baseline pass rate not stored) |
| **Operations** | End-to-end P95 latency | 9.65 s | **11.87 s** | 2.22 s slower; both below the configured 90 s SLO |
| | Observed success rate | 100.0% | **100.0%** | 100% in these benchmark runs; not a production reliability guarantee |
| | Metered local LLM cost per query | $0.00 | **$0.00** | Excludes hardware, electricity, and external service costs |

### Key Engineering Findings
1. **Contextual relevancy needs investigation:** In the Phase 4 candidate, contextual relevancy is `0.3262` while contextual recall is `0.8056`. This combination suggests the retriever is finding answer-bearing information but may also be returning irrelevant transcript content. Inspect chunk size, transcript cleanup, and reranking before concluding that answer quality is unaffected.
2. **Golden-set provenance:** The checked-in `goldens/retriever_goldens.json` records source sessions for its 15 cases. The previously stated Session 9 coverage gap was incorrect: cases `g011`–`g015` reference Sessions 8, 2, 1, 4, and 3 respectively. Do not use the earlier Session 9 explanation to account for the recall score.
3. **6 GB VRAM Stability:** Setting `num_ctx=4096` and `AsyncConfig(run_async=False)` is intended to reduce model reloads and parallel-judge memory pressure on the tested hardware.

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
- Python `3.11+` (matches `requires-python` in `pyproject.toml`)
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

# Run the regression suite (writes baselines/candidate.json; metric count depends on enabled gates)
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
