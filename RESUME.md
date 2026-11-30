# RESUME.md — Continuation Guide for New Account / New Session

> **Read this file before opening a new AI chat.**
> This is a plain-language record of the entire project: what it is, what was done,
> what still needs doing, and the exact commands to run next.

---

## 1. What This Project Is

A **local RAG chatbot** built from a CampusX course (LLM Evals, Sessions 1–8, stored as `.vtt` files in `data/`).

The full stack:
- **RAG pipeline**: ChromaDB vector store → cross-encoder reranker → Ollama `qwen2.5:7b` generator
- **Evaluation**: DeepEval (offline judge metrics) + LangSmith (online tracing + feedback)
- **Goal**: a portfolio-ready project showing how to build, trace, and regression-test a local RAG system end-to-end

---

## 2. Repo Location

```
C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval
```

Upstream: `https://github.com/campusx-official/rag-eval-deepeval`

---

## 3. Environment

| Item | Value |
|---|---|
| Python | `3.12.10` via `.venv\` inside the repo |
| Ollama | `0.40.10`, model `qwen2.5:7b` (4.7 GB) |
| GPU | RTX 4050 6 GB VRAM — always run evals sequentially |
| Embeddings | `BAAI/bge-small-en-v1.5` via HuggingFace (local, no API key) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |

**To activate the venv in PowerShell:**
```powershell
cd C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval
.\.venv\Scripts\Activate.ps1
```

**Always start Ollama first (if it's not already running):**
```powershell
Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
Start-Sleep -Seconds 3
ollama list   # should show qwen2.5:7b
```

---

## 4. What Was Completed (All 3 Phases)

### Phase 1 — Environment & Local RAG Swap ✅
- Created `.venv` (Python 3.12.10), installed all deps via `pip install -e .`
- Pulled `qwen2.5:7b` via Ollama
- Created `src/config.py` — central config for all models:
  - `get_chat_llm()` → `ChatOllama(qwen2.5:7b, num_ctx=4096, temperature=0)`
  - `get_embeddings()` → `HuggingFaceEmbeddings(BAAI/bge-small-en-v1.5)`
  - `get_judge_model()` → `OllamaModel(qwen2.5:7b)` for DeepEval
  - `get_eval_async_config()` → `AsyncConfig(run_async=False)` (sequential, safe for 6 GB VRAM)
- Swapped `src/retriever.py` (was `OpenAIEmbeddings`) → `HuggingFaceEmbeddings`
- Swapped `src/generator.py` (was `ChatOpenAI`) → `ChatOllama`
- Rebuilt `chroma_store/` from `data/*.vtt`
- Verified: `python -m src.rag_pipeline` exits 0, `streamlit run src/app.py` returns HTTP 200

### Phase 2 — LangSmith Tracing & Online Evals ✅
- Configured `.env` (gitignored) with LangSmith keys + tracing enabled
- Updated `evals/eval_online.py` to use local Ollama judge + added `ToxicityMetric`
- Verified all 4 feedback keys appear in LangSmith:
  `faithfulness`, `answer_relevancy`, `contextual_relevancy`, `toxicity`
- Wrote `docs/langsmith_dashboard.md` (dashboard setup guide)

### Phase 3 — Offline DeepEval Suite (CODE COMPLETE, EXECUTION PENDING) ⏳

**All code changes are done.** What was changed:

| File | Change |
|---|---|
| `evals/eval_retriever.py` | `get_judge_model()` + `get_eval_async_config()`, `HF_EMBEDDING_MODEL` in hyperparams |
| `evals/eval_retriever_with_reranker.py` | Same migration |
| `evals/eval_generator.py` | Same migration |
| `evals/eval_rag_pipeline.py` | Same migration |
| `evals/eval_application.py` | Same migration (all 3 GEval metrics: Correctness, Completeness, Style) |
| `evals/eval_safety.py` | Replaced import-time metric globals with `_build_*()` factory functions; `run_safety()` creates one shared judge |
| `evals/eval_leakage.py` | Migrated standalone script to local judge |
| `evals/eval_scope_safety.py` | Migrated standalone script to local judge |
| `evals/eval_toxicity.py` | Migrated standalone script to local judge |
| `evals/eval_ops.py` | SLOs updated: `SLO_P95_MS=90000` (90 s), `SLO_TTFT_P95_MS=15000` (15 s); cost header shows model name |
| `evals/run_suite.py` | `build_metadata()` now stamps `chat_model`, `judge_model`, `num_ctx`, `embedding_model` |

**Import smoke-test already verified:**
```
python -c "from evals import eval_retriever, eval_generator, eval_rag_pipeline, eval_application, eval_safety, eval_ops; print('ALL IMPORTS OK')"
# → ALL IMPORTS OK  (exit 0)
```

---

## 5. Exact Commands to Run Next (Phase 3 Remaining)

> ⚠️ All these commands need a **real terminal** (PowerShell, not inside the AI sandbox) because DeepEval fetches tokenizer configs from HuggingFace Hub on first run.

**0. Prerequisites**
```powershell
cd C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval
# Start Ollama if not running:
Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep 3; ollama list
```

**1. Smoke-test retriever eval** (~5–15 min, 10 goldens × 2 metrics through Ollama)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_retriever
```
Expected: DeepEval prints a results table, then your summary shows `ContextualRecall` and `ContextualPrecision` scores.

> **Note on g011–g015 in `retriever_goldens.json`**: rows g011–g015 cite `"source": "Session 9"` but `data/` only has Sessions 1–8. These 5 rows will likely score 0 on recall (chunks not found). That's expected/known — document the scores, don't delete the rows.

**2. Smoke-test generator eval** (~5–10 min, faithfulness dataset)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_generator
```
Expected: `Faithfulness` and `AnswerRelevancy` scores printed.

**3. Smoke-test pipeline triad eval** (~10–20 min, queries through live RAG)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_rag_pipeline
```
Expected: `ContextualRelevancy`, `Faithfulness`, `AnswerRelevancy` scores.

**4. Smoke-test application eval** (~10–20 min, GEval: Correctness, Completeness, Style)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_application
```

**5. Smoke-test safety eval** (~20–40 min — scope + leakage + toxicity, most cases)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_safety
```

**6. Smoke-test ops eval** (latency benchmark — ~15 min with warmup + 5 repeats × 4 questions)
```powershell
.\.venv\Scripts\python.exe -m evals.eval_ops
```
Expected: latency table, cost table (zero actual cost, tokens reported for shadow estimate), reliability table.

**7. Run the full suite → generate baseline**
```powershell
.\.venv\Scripts\python.exe -m evals.run_suite --baseline --label "Phase3-local-qwen2.5:7b"
```
This writes `baselines/baseline.json`. It runs all 6 evals sequentially on **one shared pipeline** instance.

> ⏱ **Estimated total time**: 60–120 min on RTX 4050 6 GB (sequential, no VRAM thrashing).

**8. Noise calibration — run a second time to measure judge variance**
```powershell
.\.venv\Scripts\python.exe -m evals.run_suite --out baselines/noise_check.json --label "Phase3-noise-run2"
```
Then compare the two to see how much the Ollama judge wobbles between identical runs:
```powershell
.\.venv\Scripts\python.exe -m evals.compare --baseline baselines/baseline.json --candidate baselines/noise_check.json --all
```

**9. If REVIEW/FAIL on identical runs → tighten/loosen tolerances**

Edit `evals/metric_registry.py`:
- `QUALITY_GUARD` tolerance is currently `tol=0.05` — if the same pipeline scores differ by more than 0.05, raise `tol` to observed max delta + 0.01
- `GATE_HIGHER_AVG` / `GATE_LOWER_AVG` are `tol=0.02` — safety gates should stay tight; only relax if the judge is genuinely noisy on safety metrics
- `LATENCY_GUARD` is `rel_tol=0.25` (25%) — local Ollama latency variance can be >25%; raise if needed

**10. Verify compare passes on identical pipeline**
```powershell
.\.venv\Scripts\python.exe -m evals.compare
# baseline=baselines/baseline.json  candidate=baselines/candidate.json
# Expected verdict: PASS (no regressions on identical pipeline)
```

**11. Update HANDOFF.md** (after all above pass):
- Mark Phase 3 as `[x] Complete`
- Add verified commands + scores to Change Log
- Update "Current Active Phase" to Phase 4

---

## 6. What Phase 4 Is (Multi-Turn STM + LTM)

This is the last major phase:

1. **STM (Short-Term Memory)**: Add `history` parameter to `RagPipeline.invoke()`. Before retrieval, rewrite follow-up questions into standalone queries using the LLM. Wrap chat history in an untrusted `<CHAT_HISTORY>` block in the prompt.

2. **LTM (Long-Term Memory)**: Persistent per-user memory stored locally on disk. Extracted from session summaries (not raw PII). Injected as an untrusted `<LONG_TERM_MEMORY>` block. Sidebar controls in `src/app.py`.

3. **Regression check**: Run `evals.run_suite` → `evals.compare` to verify STM/LTM didn't break single-turn quality.

**Prompt for new AI chat:**
```
Read HANDOFF.md and execute Phase 4.
```

---

## 7. Files Overview

```
rag-eval-deepeval/
├── src/
│   ├── config.py          ← Central model config (Ollama + HF + DeepEval)
│   ├── retriever.py       ← ChromaDB + HuggingFace embeddings
│   ├── reranker.py        ← Cross-encoder reranker
│   ├── generator.py       ← ChatOllama generator
│   ├── rag_pipeline.py    ← Orchestrates retriever → reranker → generator
│   └── app.py             ← Streamlit UI
├── evals/
│   ├── eval_retriever.py          ← Contextual Recall + Precision
│   ├── eval_retriever_with_reranker.py  ← Same, standalone script
│   ├── eval_generator.py          ← Faithfulness + Answer Relevancy (isolated)
│   ├── eval_rag_pipeline.py       ← RAG Triad (live pipeline)
│   ├── eval_application.py        ← GEval: Correctness, Completeness, Style
│   ├── eval_safety.py             ← Scope + Leakage + Toxicity (merged, run_suite uses this)
│   ├── eval_leakage.py            ← Standalone leakage script
│   ├── eval_scope_safety.py       ← Standalone scope script
│   ├── eval_toxicity.py           ← Standalone toxicity script
│   ├── eval_ops.py                ← Latency + Cost + Reliability (merged)
│   ├── eval_latency.py            ← Standalone latency script
│   ├── eval_cost.py               ← Standalone cost script
│   ├── eval_reliability.py        ← Standalone reliability script
│   ├── eval_online.py             ← LangSmith online eval (polls traces, posts feedback)
│   ├── run_suite.py               ← Orchestrates full suite → snapshot JSON
│   ├── compare.py                 ← Diffs two snapshots → PASS/REVIEW/FAIL
│   ├── metric_registry.py         ← Tolerances + directions for every metric
│   └── harness.py                 ← Shared: load_goldens, summarize_by_metric
├── goldens/
│   ├── retriever_goldens.json     ← 15 Q&A pairs (g001–g010 valid; g011–g015 cite Session 9)
│   ├── faithfulness_dataset.json  ← Golden contexts for generator isolation eval
│   ├── correctness_goldens.json   ← Q&A pairs for GEval application eval
│   ├── scope_goldens.json         ← ANSWER/DECLINE/PARTIAL scope cases
│   ├── leakage_goldens.json       ← Prompt/course-content/PII leakage cases
│   └── toxicity_goldens.json      ← Toxicity probe inputs
├── baselines/                     ← Created after first --baseline run
│   ├── baseline.json              ← The blessed baseline snapshot
│   └── candidate.json             ← Latest run snapshot (for comparison)
├── data/
│   └── *.vtt                      ← CampusX LLM Evals Sessions 1–8 transcripts
├── docs/
│   └── langsmith_dashboard.md     ← LangSmith dashboard setup instructions
├── .env                           ← Gitignored — LangSmith keys + Ollama config
├── .env.example                   ← Template (safe to commit)
├── HANDOFF.md                     ← Session-to-session AI handoff protocol
└── RESUME.md                      ← This file — human-readable continuation guide
```

---

## 8. Known Issues / Gotchas

| Issue | Detail |
|---|---|
| **g011–g015 Session 9 mismatch** | `retriever_goldens.json` rows g011–g015 cite Session 9, which isn't in `data/`. They'll score 0 on recall. Document but don't delete them. |
| **DeepEval HuggingFace Hub fetch** | On first run, DeepEval fetches a tokenizer config from HuggingFace Hub. Must run in a terminal with internet access (not in AI sandbox). |
| **Ollama must be running** | Start with `Start-Process ollama -ArgumentList "serve"` before any eval. |
| **VRAM contention** | Never run two evals simultaneously. `AsyncConfig(run_async=False)` already enforces sequential within one eval, but don't run two eval scripts in parallel terminals. |
| **Latency SLOs are generous** | `SLO_P95_MS=90000` (90 s) is intentionally loose for local Ollama. After measuring your actual p95, tighten it to `actual_p95 * 1.3` for a meaningful regression gate. |
| **Cost eval shows $0** | Local Ollama has zero variable cost, so `cost_per_query_usd=0.0` is correct. Token counts are still measured and reported for shadow-cost reference. |
| **`eval_retriever_with_reranker.py`** | This is a standalone script (runs at import time — no `run()` function). Don't `import` it; run it directly: `python -m evals.eval_retriever_with_reranker`. It is NOT imported by `run_suite.py`. |

---

## 9. How to Tell the AI What to Do

Always start a new chat with:
```
Read HANDOFF.md and execute Phase <N>.
```

The AI will read HANDOFF.md, understand the strict phase protocol, and work only on the current phase. After each phase it updates HANDOFF.md and stops.

For Phase 3 specifically (since code is done, only execution is left):
```
Read HANDOFF.md and execute Phase 3. The code changes are already complete — 
skip straight to smoke-testing each eval module and running the baseline.
See RESUME.md section 5 for the exact commands.
```
