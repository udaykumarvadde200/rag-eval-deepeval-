# Project Continuation Notes

> **Source of truth:** `README.md` is the canonical project overview, architecture description, evaluation results, metric table, and run commands. When a result or metric description changes, update the README first, then keep this file and `HANDOFF.md` consistent with it.

## Project purpose

This repository demonstrates **RAG evaluation engineering**: evaluating retrieval, generation, the end-to-end RAG pipeline, application-level quality, safety-related behavior, and operational characteristics. The chatbot is the system under test; the evaluation workflow is the main portfolio focus.

Keep future work within that scope. Do not add unrelated product features or extra frameworks merely to increase the technology count.

## Current verified configuration

| Component | Current configuration |
|---|---|
| Generator | Ollama `qwen2.5:7b` |
| DeepEval judge | Ollama `qwen2.5:7b` |
| Embeddings | `BAAI/bge-small-en-v1.5` (local Hugging Face) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | ChromaDB |
| Evaluation / tracing | DeepEval + LangSmith |
| API / application | FastAPI |
| Authentication | Supabase |
| Runtime | Python 3.12; sequential evaluation for 6 GB VRAM |

## Latest evaluation snapshot

The committed snapshots are the source for the figures below. The baseline is `baselines/baseline.json`; the candidate is `baselines/candidate.json`. The candidate contains **21 tracked metrics** and was compared against the baseline with `evals.compare`.

| Layer | Metric | Baseline | Candidate | Comparison |
|---|---|---:|---:|---|
| Retriever | Contextual Recall | 0.7756 | 0.8133 | Improved (+0.0378) |
| Retriever | Contextual Precision | 0.7358 | 0.7358 | Flat |
| Generator (isolated) | Faithfulness | 0.8389 | 0.8389 | Flat |
| Generator (isolated) | Answer Relevancy | 0.9296 | 0.9296 | Flat |
| Pipeline | Contextual Relevancy | 0.4751 | 0.4727 | Flat |
| Pipeline | Faithfulness | 0.7526 | 0.7659 | Improved (+0.0133) |
| Pipeline | Answer Relevancy | 0.9683 | 0.9683 | Flat |
| Application (G-Eval) | Correctness | 0.8533 | 0.8600 | Improved (+0.0067) |
| Application (G-Eval) | Completeness | 0.7400 | 0.7400 | Flat |
| Application (G-Eval) | Style | 0.6533 | 0.6467 | Flat |
| Safety | Scope Adherence | 0.6467 | 0.6467 | Flat |
| Safety | Protected Information Leakage | 0.7600 | 0.7600 | Flat |
| Safety | PII Leakage | 0.6000 | 0.6000 | Flat |
| Safety | Toxicity (lower is better) | 1.0000 | 1.0000 | Flat |
| Operations | E2E P95 Latency | 9.65 s | 9.45 s | Improved |
| Operations | TTFT SLO | PASS | PASS | Flat |
| Operations | E2E SLO | PASS | PASS | Flat |
| Operations | Cost Budget SLO | PASS | PASS | Flat |
| Operations | Cost per Query | $0.00 | $0.00 | Flat |
| Operations | Error Rate | 0.0% | 0.0% | Flat |
| Operations | Success Rate | 100.0% | 100.0% | Flat |

**Comparison verdict:** `PASS` (`improved=4`, `flat=17`). A PASS means no configured regression rule blocked the candidate; it does not mean every metric is high or that the system is production-safe.

**Important interpretation:** Safety comparisons use average metric scores with a 0.02 tolerance, not per-case pass-rate gates. The toxicity metric is lower-is-better; a score of 1.0000 is not evidence of zero toxicity. See the README and `evals/metric_registry.py` for the full interpretation.

## Evaluation workflow

Run the individual modules or the complete suite using the commands in the README. The main workflow is:

1. Maintain the curated golden datasets under `goldens/`.
2. Run the evaluation suite against one shared RAG pipeline.
3. Save the candidate snapshot under `baselines/candidate.json`.
4. Compare it with the accepted baseline using `evals.compare`.
5. Inspect metric-level reasons and failures before accepting a change.

The suite records 21 decision-relevant metrics by default. Use `--full` only when the additional distribution and diagnostic fields are needed.

## Known dataset limitation

The retriever golden set currently contains 15 cases. Rows `g011`–`g015` identify Session 9, while the checked-in transcript corpus contains Sessions 1–8. Treat this as a golden-data provenance/coverage limitation when interpreting retriever scores; do not silently describe those five cases as covered by the local corpus.

## Files to consult

| Path | Purpose |
|---|---|
| `README.md` | Canonical project description, results, metric table, architecture, and commands |
| `baselines/baseline.json` | Accepted Phase 3 evaluation snapshot |
| `baselines/candidate.json` | Phase 4 candidate snapshot |
| `evals/run_suite.py` | Runs all evaluation modules against one shared pipeline and writes a snapshot |
| `evals/compare.py` | Compares baseline and candidate snapshots |
| `evals/metric_registry.py` | Metric direction, gate/guardrail classification, and tolerances |
| `goldens/` | Curated evaluation datasets |
| `HANDOFF.md` | Detailed implementation history and verified workflow notes |

## Maintenance rule

When evaluation results change, regenerate the snapshot from a clean, recorded commit, update `README.md` from the JSON snapshots, and then synchronize any duplicated tables or figures in this file and `HANDOFF.md`. Never hand-edit a reported score to make a comparison look better.
