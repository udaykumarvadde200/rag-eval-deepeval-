# LangSmith Tracing, Dashboards & Online Evals Guide

This project sends LangSmith traces from `RagPipeline` (`src/rag_pipeline.py`), `RerankingRetriever` (`src/reranker.py`), and `ChatOllama` (`src/generator.py`), and pushes online evaluation scores from `evals/eval_online.py` using the local Ollama judge (`qwen2.5:7b`).

---

## 1. Environment Setup (`.env`)

Copy `.env.example` to `.env` (gitignored) and set your LangSmith API key:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=<your-langsmith-api-key>
LANGSMITH_PROJECT=cx-doubt-solver
```

Verify tracing by running:

```powershell
.\.venv\Scripts\python.exe -m src.rag_pipeline
```

Then run the online evaluator (one pass, 100% sample rate for verification):

```powershell
.\.venv\Scripts\python.exe -m evals.eval_online --once --sample-rate 1.0
```

For continuous background polling alongside the Streamlit UI on a 6 GB VRAM GPU, keep the default lower sample rate (`ONLINE_EVAL_SAMPLE_RATE=0.3`, `ONLINE_EVAL_POLL_SECONDS=60`):

```powershell
.\.venv\Scripts\python.exe -m evals.eval_online
```

---

## 2. Custom Model Pricing in LangSmith (Shadow Cost)

Because `qwen2.5:7b` runs locally via Ollama, LangSmith records token counts (`input_tokens`, `output_tokens`, `total_tokens`) from `ChatOllama` but does not know a dollar price unless you configure custom model pricing:

1. In LangSmith, open **Settings → Model Pricing** (or **Organization Settings → Models**).
2. Click **Add Model** (or **New Custom Model**).
3. Set:
   - **Model Name / Pattern:** `qwen2.5:7b` (match the exact `model` string sent by `ChatOllama`).
   - **Provider:** `ollama` (or leave provider matching broad / custom).
   - **Input Cost (per 1M tokens):** e.g. `0.15` (if shadowing `gpt-4o-mini` pricing) or `0.00` (for actual local compute).
   - **Output Cost (per 1M tokens):** e.g. `0.60` (shadowing `gpt-4o-mini`) or `0.00`.
4. Save. Subsequent traces (and dashboard cost charts) will compute shadow cost automatically from the recorded Ollama token counts.

---

## 3. Creating LangSmith Dashboard Charts

Open your project (`cx-doubt-solver`) in LangSmith and go to the **Monitor** (or **Dashboards**) tab → **+ Add Chart** (or **New Dashboard**):

### Chart 1 — P95 Latency (`RagPipeline` & Child Spans)
- **Metric:** `Latency (P95)` (select `P95` aggregation on `latency`).
- **Filter:** `is_root = true` and `name = "RagPipeline"` (optionally add a second series filtered to `name = "RerankingRetriever"` to separate retrieval+rerank latency from generation latency).
- **Chart Type:** Line chart over time.

### Chart 2 — Token Usage & Shadow Cost
- **Metric A (Tokens):** `Total Tokens` (sum or average per trace), optionally split into `Prompt Tokens` and `Completion Tokens`.
- **Metric B (Shadow Cost):** `Total Cost` (populated once custom model pricing for `qwen2.5:7b` is configured above).
- **Filter:** `is_root = true` (or `run_type = llm` for generator-only token/cost view).
- **Chart Type:** Line or Bar chart over time.

### Chart 3 — Online Eval Feedback Scores (4 Keys)
Add a **Feedback** chart (or 4 series on one line chart) filtering on `is_root = true`:
1. `feedback.faithfulness` (Average score over time; target `>= 0.7`)
2. `feedback.answer_relevancy` (Average score over time; target `>= 0.7`)
3. `feedback.contextual_relevancy` (Average score over time; target `>= 0.7`)
4. `feedback.toxicity` (Average score over time; DeepEval `1.0` = non-toxic, target `>= 0.7`)

### Chart 4 — Error Rate & Trace Volume (Optional Ops Health)
- **Metric:** `Run Count` and `Error Rate` (`status = error`), filtered to `is_root = true`.
