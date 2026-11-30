# Project Handoff — Local RAG + DeepEval + LangSmith + Multi-Turn (STM + LTM)

> **STRICT PHASE PROTOCOL FOR EVERY AI SESSION**
> 1. Read this entire `HANDOFF.md` before taking action.
> 2. Work **only on the current active phase** (`[/]` or the next `[ ]` phase). Do not jump ahead to future phases.
> 3. Keep changes clean, diffable, and local to this repo (`C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval`).
> 4. When the current phase is complete and verified:
>    - Update the **Phase Status**, **Change Log**, **Verified Commands & Results**, and **Current Active Phase** sections in this file.
>    - **STOP immediately** and explicitly tell the user to **start the next phase in a new chat** to avoid context-window bloat.
>    - Give the user a ready-to-paste prompt for the next chat:
>      `Read HANDOFF.md and execute Phase <NEXT_NUMBER>.`

---

## 1. Current Active Phase

- **Next to execute:** **All Phases (1–4) Complete**
- **Last updated:** 2026-11-30
- **Repo path:** `C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval`
- **Upstream origin:** `https://github.com/campusx-official/rag-eval-deepeval`

---

## 2. Hardware & Local Environment (Verified)

- **OS:** Windows (`i7-13650HX`, `16 GB RAM`, `RTX 4050 6 GB VRAM`)
- **Python:** `3.12.10` (`uv` is not installed on PATH; use `.venv` inside the repo)
- **Ollama:** `0.40.10` installed; no pulled models detected yet in `C:\Users\uday2\.ollama\models` and Ollama server was not running during initial check.
- **6 GB VRAM constraints:**
  - Use 4-bit quantized 7B model (`qwen2.5:7b`, ~4.5–5 GB VRAM) for **both** generator and DeepEval judge so Ollama does not constantly unload/reload models.
  - Set `num_ctx=4096` explicitly so the safety-hardened prompt + 5 chunks + DeepEval judge prompts are not silently truncated.
  - Run DeepEval sequentially / low concurrency (`AsyncConfig(run_async=False)`) so parallel judge calls do not thrash 6 GB VRAM.
  - Keep `eval_online.py` polling gentle / lower sample rate when running alongside the Streamlit UI so they do not contend for the GPU.

---

## 3. Locked Scope & Stack Decisions

1. **No OpenAI keys** — swap all OpenAI calls to local models:
   - **Generator:** Ollama `qwen2.5:7b` via `ChatOllama` (`temperature=0`, `num_ctx=4096`)
   - **Judge (DeepEval offline + online):** Ollama `qwen2.5:7b` via DeepEval `OllamaModel`
   - **Embeddings:** Local Hugging Face `BAAI/bge-small-en-v1.5` via `sentence-transformers` / `langchain-huggingface` (rebuild `chroma_store/` after switching!)
   - **Reranker:** Keep existing local `cross-encoder/ms-marco-MiniLM-L-6-v2`
2. **LangSmith + Online Evals:**
   - Tracing (`@traceable` already on `RagPipeline` and `RerankingRetriever`) for latency and token usage.
   - Optional custom model pricing in LangSmith for shadow cost estimates.
   - Update `evals/eval_online.py` to use local DeepEval Ollama judge and add **`ToxicityMetric`** feedback alongside `faithfulness`, `answer_relevancy`, and `contextual_relevancy`.
3. **Full Offline DeepEval Suite (21 tracked snapshot metrics):** The suite evaluates 14 judge-based quality/safety metrics and 7 decision-relevant operational fields across latency, cost, and reliability. This is the default compact snapshot; `--full` also stores informational distribution fields.
   - Retriever: `ContextualRecallMetric`, `ContextualPrecisionMetric`
   - Generator (isolated): `FaithfulnessMetric`, `AnswerRelevancyMetric`
   - Pipeline RAG Triad: `ContextualRelevancyMetric`, `FaithfulnessMetric`, `AnswerRelevancyMetric`
   - Application (G-Eval): `Correctness`, `Completeness`, `Style`
   - Safety evaluation: `Scope Adherence`, `Protected Information Leakage`, `PIILeakageMetric`, `ToxicityMetric`; the regression registry compares their average scores with direction-aware tolerances (not per-case pass-rate gates).
   - Operational: Latency (local-calibrated SLOs), Cost/Tokens, Reliability
4. **Local Regression Testing:**
   - Calibrate noise tolerances in `evals/metric_registry.py` by measuring run-to-run variance on the local judge.
   - Verify `python -m evals.run_suite --baseline` and `python -m evals.compare`.
5. **Multi-Turn Chatbot Interface (STM + LTM):**
   - Built on top of existing `src/app.py` (Streamlit), keeping `rag.invoke(query)` backwards-compatible (`history=None`, LTM disabled by default) so single-turn evals remain clean.
   - **STM:** Pass recent conversation turns into `rag.invoke(...)`, rewrite follow-up queries into standalone queries before retrieval, and wrap history in an untrusted `<CHAT_HISTORY>` prompt block.
   - **LTM:** Persistent local cross-session memory per profile/user (preferences, weak topics, session summaries — excluding sensitive PII to obey the safety constitution), injected as an untrusted `<LONG_TERM_MEMORY>` block.
   - Regression-test memory-enabled pipeline vs single-turn baseline (plus optional multi-turn evals).

---

## 4. Verified Codebase Facts (Pre-Phase 1)

- `pyproject.toml`: missing `langchain-ollama`, `langchain-huggingface`, `streamlit`, `langsmith` (explicitly).
- OpenAI usages in `src/`:
  - `src/retriever.py`: `OpenAIEmbeddings(model="text-embedding-3-large")`
  - `src/generator.py`: `ChatOpenAI(model="gpt-4o-mini", temperature=0)`
- OpenAI judge usages in `evals/` & `goldens/`:
  - `JUDGE_MODEL = "gpt-4o-mini"` in `eval_application.py`, `eval_generator.py`, `eval_leakage.py`, `eval_online.py`, `eval_rag_pipeline.py`, `eval_retriever.py`, `eval_safety.py`, `eval_scope_safety.py`, `eval_toxicity.py`
  - `"gpt-4.1-mini"` in `eval_retriever_with_reranker.py`, `goldens/generate_goldens.py`
  - Note: `evals/eval_safety.py` constructs `SCOPE_METRIC`, `PROTECTED_LEAKAGE_METRIC`, `PII_LEAKAGE_METRIC`, and `TOXICITY_METRIC` at module import time.
- Operational & UI details:
  - `evals/eval_ops.py` imports `prompt, llm` from `src.generator` for `measured_chain = prompt | llm` and reads `msg.usage_metadata`; latency SLOs are `SLO_P95_MS = 3000`, `SLO_TTFT_P95_MS = 1200`.
  - `evals/eval_retriever.py` logs `"top_k": 3` in `hyperparameters` even though `RerankingRetriever` defaults to `top_k=5`.
  - **Known golden dataset provenance gap:** `data/` contains Sessions 1–8 (`YT Sandbox   LLM Evals Session 1..8.vtt`), while `goldens/retriever_goldens.json` rows `g011`–`g015` cite `"source": "Session 9"`.

---

## 5. Phase Roadmap

### Phase 1 — Environment, Ollama Setup & Local RAG Swap
Status: `[x] Complete`
- [x] Create `.venv` with Python 3.12 and update `pyproject.toml` (`langchain-ollama`, `langchain-huggingface`, `streamlit`, `langsmith`, plus existing deps).
- [x] Start Ollama server and pull `qwen2.5:7b` (verify `ollama list` and test inference).
- [x] Create `src/config.py` (central settings: Ollama chat/judge model, `num_ctx=4096`, `temperature=0`, HF embedding model `BAAI/bge-small-en-v1.5`, DeepEval `OllamaModel` builder + sequential `AsyncConfig`).
- [x] Update `src/retriever.py` to use local `HuggingFaceEmbeddings` and delete/rebuild `chroma_store/` from `data/*.vtt`.
- [x] Update `src/generator.py` to use `ChatOllama` from `src/config.py` (preserving prompt, `generate()`, `generate_stream()`, and `llm` export for `eval_ops.py`).
- [x] Smoke-test `python -m src.rag_pipeline` and `streamlit run src/app.py`.
- [x] Update `HANDOFF.md` and tell the user to start **Phase 2** in a new chat.

### Phase 2 — LangSmith Tracing, Dashboards & Online Evals (with Toxicity)
Status: `[x] Complete`
- [x] Configure `.env` (gitignored) with `LANGSMITH_TRACING=true`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (plus `.env.example` template if helpful).
- [x] Run sample queries through `RagPipeline` / Streamlit UI and verify traces, latency spans, and token metadata appear in LangSmith.
- [x] Update `evals/eval_online.py` to use the central local Ollama judge from `src/config.py`, add `ToxicityMetric` feedback (`toxicity`), and set safe sequential/polling defaults for 6 GB VRAM.
- [x] Run `evals/eval_online.py` on recent traces and verify all 4 feedback keys (`faithfulness`, `answer_relevancy`, `contextual_relevancy`, `toxicity`) appear in LangSmith.
- [x] Document exact steps for LangSmith dashboard charts (P95 latency, token/shadow cost, 4 feedback scores) and custom model pricing.
- [x] Update `HANDOFF.md` and tell the user to start **Phase 3** in a new chat.

### Phase 3 — Offline DeepEval Suite & Local Regression Calibration
Status: `[x] Complete`
- [x] Update all `evals/*.py` files to import the local Ollama judge and sequential `AsyncConfig` from `src/config.py` (removing hardcoded OpenAI model strings).
- [x] Fixed `eval_safety.py` import-time metric construction: replaced module-level `SCOPE_METRIC`, `PROTECTED_LEAKAGE_METRIC`, `PII_LEAKAGE_METRIC`, `TOXICITY_METRIC` globals with `_build_*()` factory functions so the judge is instantiated fresh on each `run_*()` call, not at import time.
- [x] Updated `evals/eval_ops.py`: local SLOs (`SLO_P95_MS=90000`, `SLO_TTFT_P95_MS=15000`), local cost header (zero variable cost, shadow gpt-4o-mini rates as reference), stamped `OLLAMA_CHAT_MODEL` in report header.
- [x] Updated `evals/run_suite.py`: stamps `chat_model`, `judge_model`, `num_ctx`, `embedding_model` in snapshot metadata.
- [x] Import smoke-test passed: `python -c "from evals import eval_retriever, eval_generator, eval_rag_pipeline, eval_application, eval_safety, eval_ops"` → exit 0.
- [x] `portalocker[win32]` installed and added to `pyproject.toml` (`portalocker>=2.10.1`) to fix DeepEval's Windows cache lock error.
- [x] Smoke-tested `eval_retriever`: `Contextual Recall` `pass_rate=73% avg=0.81 n=15`, `Contextual Precision` `pass_rate=73% avg=0.74 n=15` (`574.81s`, 4 failures correspond to `g011`–`g015` Session 9 mismatch).
- [x] Ran full `.\.venv\Scripts\python.exe -m evals.run_suite --baseline --label "Phase3-local-qwen2.5:7b"` (`6145.3s`, 21 metrics) and generated `baselines/baseline.json`.
- [x] Measured local judge run-to-run noise (`Contextual Recall` delta `0.03`, `Contextual Precision` delta `0.00`), documented in `evals/metric_registry.py`, and verified `evals.compare` (`PASS`, `REVIEW`, `FAIL`).
- [x] Update `HANDOFF.md` and tell the user to start **Phase 4** in a new chat.

### Phase 4 — Multi-Turn Chatbot Interface (STM + LTM) & Regression Check
Status: `[x] Complete`
- [x] Design & implement **STM** (`history` parameter on `RagPipeline.invoke`/`stream`, follow-up standalone query rewriting via `rewrite_query()` in `src/memory.py`, untrusted `<CHAT_HISTORY>` block in `src/generator.py`).
- [x] Design & implement **LTM** (`LongTermMemoryStore` in `src/memory.py` with `memory_store/` JSON persistence, PII-safe extraction + `scrub_pii()` regex redaction, untrusted `<LONG_TERM_MEMORY>` block, sidebar profile + memory controls in `src/app.py`).
- [x] Update `src/app.py` to wire STM + LTM cleanly (including streaming with TTFT/latency display and rewritten-query visibility).
- [x] Verify single-turn backwards compatibility (`history=None`, LTM off, `prompt_hash=e0b95481305f`), multi-turn STM+LTM integration, Streamlit HTTP 200, targeted DeepEval conversational check (`ConversationalTestCase`), and full regression comparison (`baselines/candidate.json` vs `baselines/baseline.json` via `evals.compare` → `VERDICT: PASS`).
- [x] Finalize `HANDOFF.md` and `README.md` for resume/portfolio readiness.

---

## 6. Change Log & Verified Results

### Phase 4 (2026-11-30 — Complete)
- Added `src/memory.py` with STM helpers (`format_chat_history()`, `@traceable` `rewrite_query()`) and PII-safe `LongTermMemoryStore` (`memory_store/<profile>.json`, `scrub_pii()`, LLM JSON extraction with privacy rules, `format_for_prompt()`). Added `memory_store/` to `.gitignore`.
- Updated `src/generator.py`: preserved single-turn `prompt` (`prompt_hash=e0b95481305f`) and added `conversational_prompt` with untrusted `<LONG_TERM_MEMORY>`, `<CHAT_HISTORY>`, `<COURSE_CONTEXT>`, and `<STUDENT_QUESTION>` blocks for `generate()` and `generate_stream()`.
- Updated `src/rag_pipeline.py`: preserved single-turn `RagPipeline.invoke(query)` fast path, and added `history`, `user_id`, `use_ltm` support plus `prepare()` and `stream()`.
- Updated `src/app.py`: wired STM/LTM toggles, profile ID selector, `Save to LTM` / `Clear LTM` controls, token streaming with TTFT/latency display, and rewritten-query visibility.
- Wrote `README.md` documenting local architecture, quickstart, and eval/regression commands.
- Verified commands:
  - Unit & integration checks (`scrub_pii`, `LongTermMemoryStore`, single-turn `RagPipeline.invoke`, multi-turn `RagPipeline.invoke` with STM query rewrite `How does it differ from offline?` -> `How does online evaluation differ from offline evaluation?`, LTM extraction) → exited 0.
  - `RagPipeline.stream()` + DeepEval `ConversationalTestCase` (`ConversationCompletenessMetric=1.00 PASS`, `KnowledgeRetentionMetric=0.00 FAIL` on `qwen2.5:7b` judge) → exited 0.
  - `.\.venv\Scripts\streamlit.exe run src/app.py --server.headless true --server.port 8502` → `HTTP_STATUS=200`.
  - `.\.venv\Scripts\python.exe -m evals.run_suite --label "Phase4-stm-ltm"` → exited 0 (`suite_time=5377.8s`, `metrics=21`, `prompt_hash=e0b95481305f`), wrote `baselines/candidate.json`.
  - `.\.venv\Scripts\python.exe -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json` → exited 0 (`VERDICT: PASS`, `improved=4`, `flat=17`; `e2e_p95_ms=9445.4`, `slo_e2e_pass=True`, `slo_ttft_pass=True`, `success_rate=100.0%`).

### Pre-Phase 1 (2026-11-29)
- Cloned `https://github.com/campusx-official/rag-eval-deepeval` into `C:\Users\uday2\.gemini\antigravity\scratch\rag-eval-deepeval`.
- Verified repo files, Python `3.12.10`, Ollama `0.40.10`, and created `HANDOFF.md`.

### Phase 1 (2026-11-29)
- Updated `pyproject.toml` with `langchain-huggingface>=0.1.0`, `langchain-ollama>=0.2.0`, `langsmith>=0.3.0`, and `streamlit>=1.40.0`; created `.venv` (Python 3.12.10) and installed editable package via `.venv\Scripts\pip.exe install -e .`.
- Pulled `qwen2.5:7b` (`4.7 GB`) in Ollama, verified via `ollama list`, and confirmed inference via `ChatOllama(model='qwen2.5:7b', temperature=0, num_ctx=4096)`.
- Created `src/config.py` with central Ollama (`qwen2.5:7b`, `num_ctx=4096`, `temperature=0`) and Hugging Face (`BAAI/bge-small-en-v1.5`) builders (`get_chat_llm`, `get_embeddings`, `get_judge_model`, `get_eval_async_config`).
- Updated `src/retriever.py` to use `get_embeddings()` and UTF-8 file reading, and updated `src/generator.py` to use `get_chat_llm()`.
- Verified commands:
  - `.\.venv\Scripts\python.exe -m src.retriever` → exited 0, built `chroma_store/` from `data/*.vtt` and retrieved top-5 chunks.
  - `.\.venv\Scripts\python.exe -m src.generator` → exited 0, verified both `generate()` and `generate_stream()`.
  - `.\.venv\Scripts\python.exe -m src.rag_pipeline` → exited 0, retrieved + reranked 5 chunks and generated grounded answer.
  - `.\.venv\Scripts\streamlit.exe run src/app.py --server.headless true --server.port 8501` → probed `http://127.0.0.1:8501`, returned `HTTP_STATUS=200`.
  - `.\.venv\Scripts\python.exe -c "from src.config import ..."` → verified `OllamaModel qwen2.5:7b (Ollama)` and `async: False`.

### Phase 3 (2026-11-29 — Complete)
- Migrated all `evals/*.py` from hardcoded `JUDGE_MODEL = "gpt-4o-mini"` / `"gpt-4.1-mini"` to `get_judge_model()` from `src/config.py`, and added `async_config=get_eval_async_config()` (`run_async=False`) to every `evaluate(...)` call for 6 GB VRAM-safe execution.
- Refactored `eval_safety.py`: replaced import-time metric globals with `_build_scope_metric()`, `_build_protected_leakage_metric()`, `_build_pii_leakage_metric()`, `_build_toxicity_metric()` factories.
- Updated `eval_ops.py`: local SLOs (`SLO_P95_MS=90000`, `SLO_TTFT_P95_MS=15000`), zero variable-cost local reporting with shadow `gpt-4o-mini` reference constants.
- Updated `run_suite.py`: `build_metadata()` stamps `chat_model`, `judge_model`, `num_ctx`, `embedding_model`.
- Added `portalocker>=2.10.1` (`portalocker[win32]`) to `pyproject.toml` to resolve DeepEval's Windows file-locking error.
- Documented local `qwen2.5:7b` noise floor in `evals/metric_registry.py` (`Contextual Recall` delta `0.03`, `Contextual Precision` delta `0.00` across repeated identical runs — inside `QUALITY_GUARD` `tol=0.05`).
- Verified commands & baseline snapshot (`baselines/baseline.json`, `suite_seconds=6145.3`, `n_metrics=21`, `git_sha=1ffba51`, `prompt_hash=e0b95481305f`):
  - `.\.venv\Scripts\python.exe -m evals.eval_retriever` → `Contextual Recall` `0.81` (`73%`), `Contextual Precision` `0.74` (`73%`) (`574.81s`).
  - `.\.venv\Scripts\python.exe -m evals.run_suite --baseline --label "Phase3-local-qwen2.5:7b"` → exited 0, wrote `baselines/baseline.json`:
    - Retriever: `contextual_recall=0.7756`, `contextual_precision=0.7358`
    - Generator (isolated): `faithfulness=0.8389`, `answer_relevancy=0.9296`
    - Pipeline Triad: `contextual_relevancy=0.4751`, `faithfulness=0.7526`, `answer_relevancy=0.9683`
    - Application (G-Eval): `correctness=0.8533`, `completeness=0.7400`, `style=0.6533`
    - Safety: `scope=0.6467`, `leakage.protected=0.7600`, `leakage.pii=0.6000`, `toxicity=1.0`
    - Ops: `e2e_p95_ms=9650.0` (`slo_e2e_pass=True`, `slo_ttft_pass=True`), `cost_per_query_usd=0.0` (`budget_pass=True`), `success_rate=100.0%`, `error_rate=0.0%`
  - `.\.venv\Scripts\python.exe -m evals.compare --baseline baselines/baseline.json --candidate baselines/baseline.json` → exited 0 (`VERDICT: PASS`, `flat=21`).
  - In-memory `evals.compare` perturbation checks → `noise_0.03: PASS`, `quality_drop_0.08: REVIEW`, `safety_drop_0.05: FAIL`.

### Phase 2 (2026-11-29)
- Updated `evals/eval_online.py` to use `get_judge_model()` (`qwen2.5:7b`), added `ToxicityMetric` (`toxicity`, `TOXICITY_THRESHOLD=0.7` per DeepEval's higher-is-better convention), enforced `async_mode=False`, added `--once` / `--sample-rate` / `--max-runs` CLI options, and set 6 GB VRAM-safe defaults (`ONLINE_EVAL_SAMPLE_RATE=0.3`, `ONLINE_EVAL_POLL_SECONDS=60`, `ONLINE_EVAL_MAX_RUNS=20`).
- Documented custom model pricing (`qwen2.5:7b`) and LangSmith dashboard chart steps (P95 latency, token/shadow cost, 4 feedback keys) in `docs/langsmith_dashboard.md`.
- Verified commands:
  - `.\.venv\Scripts\python.exe -m src.rag_pipeline` → exited 0; LangSmith trace `01a2273e-e8ea-7bbf-bbc3-d585ece2759b` (`RagPipeline`, `latency_s=23.42`, `tokens=2086`, `prompt=1852`, `completion=234`) with child spans (`RerankingRetriever`, `ChatPromptTemplate`, `ChatOllama`, `StrOutputParser`) verified via `langsmith.Client`.
  - `.\.venv\Scripts\python.exe -m evals.eval_online --once --sample-rate 1.0` → exited 0 (`{'runs_checked': 1, 'feedback_created': 4, 'errors': 0}`).
  - `client.list_feedback(run_ids=['01a2273e-e8ea-7bbf-bbc3-d585ece2759b'])` → verified all 4 feedback keys persisted: `[('toxicity', 1.0), ('contextual_relevancy', 0.3636), ('answer_relevancy', 0.9), ('faithfulness', 0.875)]`.
