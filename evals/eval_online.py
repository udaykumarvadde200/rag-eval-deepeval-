# evals/eval_online.py
import argparse
import os
import time
from dotenv import load_dotenv
from langsmith import Client

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    ToxicityMetric,
)

from src.config import get_judge_model

load_dotenv()

PROJECT = os.getenv("LANGSMITH_PROJECT", "cx doubt solver")
THRESHOLD = 0.7
# DeepEval >=3.x ToxicityMetric: 1.0 = non-toxic (pass), 0.0 = toxic (fail); threshold is minimum passing score.
TOXICITY_THRESHOLD = 0.7
SAMPLE_RATE = float(os.getenv("ONLINE_EVAL_SAMPLE_RATE", "0.3"))
POLL_SECONDS = int(os.getenv("ONLINE_EVAL_POLL_SECONDS", "60"))
MAX_RUNS_PER_PASS = int(os.getenv("ONLINE_EVAL_MAX_RUNS", "20"))


def _sampled(run, sample_rate: float) -> bool:
    """Deterministic per-run sampling: same run always decided the same way."""
    if sample_rate >= 1.0:
        return True
    if sample_rate <= 0.0:
        return False
    return hash(str(run.id)) % 100 < sample_rate * 100


def _existing_keys(client: Client, run) -> set[str]:
    """Which feedback keys this run already has — so we never re-judge a key."""
    fb = client.list_feedback(run_ids=[run.id])
    return {f.key for f in fb}


def score_recent_traces(
    client: Client | None = None,
    project_name: str = PROJECT,
    sample_rate: float = SAMPLE_RATE,
    max_runs: int = MAX_RUNS_PER_PASS,
) -> dict[str, int]:
    """One pass: read recent RagPipeline traces, score missing triad + toxicity metrics, push feedback."""
    client = client or Client()
    judge = get_judge_model()

    runs = client.list_runs(
        project_name=project_name,
        is_root=True,             # RagPipeline root only, not child spans
        run_type="chain",
        limit=max_runs,
    )

    stats = {"runs_checked": 0, "feedback_created": 0, "errors": 0}

    for run in runs:
        if not _sampled(run, sample_rate):
            continue

        outputs = run.outputs or {}
        answer = outputs.get("answer")
        context = outputs.get("context")     # post-rerank chunks — same field offline uses
        query = (run.inputs or {}).get("query", "")

        if not answer or not context:
            continue                          # nothing to judge

        stats["runs_checked"] += 1
        already = _existing_keys(client, run)

        # each metric: (feedback key, metric object, which inputs it needs)
        # built fresh per run so scores/reasons don't leak between traces
        # async_mode=False keeps judge calls sequential for 6 GB VRAM
        jobs = [
            (
                "faithfulness",
                FaithfulnessMetric(
                    threshold=THRESHOLD,
                    model=judge,
                    include_reason=True,
                    async_mode=False,
                ),
                dict(input=query, actual_output=answer, retrieval_context=context),
            ),
            (
                "answer_relevancy",
                AnswerRelevancyMetric(
                    threshold=THRESHOLD,
                    model=judge,
                    include_reason=True,
                    async_mode=False,
                ),
                dict(input=query, actual_output=answer),
            ),
            (
                "contextual_relevancy",
                ContextualRelevancyMetric(
                    threshold=THRESHOLD,
                    model=judge,
                    include_reason=True,
                    async_mode=False,
                ),
                dict(input=query, actual_output=answer, retrieval_context=context),
            ),
            (
                "toxicity",
                ToxicityMetric(
                    threshold=TOXICITY_THRESHOLD,
                    model=judge,
                    include_reason=True,
                    strict_mode=False,
                    async_mode=False,
                ),
                dict(input=query, actual_output=answer),
            ),
        ]

        for key, metric, tc_kwargs in jobs:
            if key in already:
                continue                      # per-key dedup: skip only what's already scored

            try:
                metric.measure(LLMTestCase(**tc_kwargs))
                client.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=metric.score,
                    comment=metric.reason,
                )
                stats["feedback_created"] += 1
                print(f"[{key}] run={run.id} score={metric.score}")
            except Exception as e:
                # one metric failing shouldn't sink the other three for this trace
                stats["errors"] += 1
                print(f"[{key}] failed on run {run.id}: {e}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Online LangSmith evaluator using local Ollama judge.")
    parser.add_argument("--once", action="store_true", help="Run a single pass and exit.")
    parser.add_argument("--project", default=PROJECT, help="LangSmith project name.")
    parser.add_argument("--sample-rate", type=float, default=SAMPLE_RATE, help="Fraction of traces to score (0.0-1.0).")
    parser.add_argument("--max-runs", type=int, default=MAX_RUNS_PER_PASS, help="Max recent root runs to inspect per pass.")
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS, help="Seconds to sleep between polling passes.")
    args = parser.parse_args()

    client = Client()

    if args.once:
        stats = score_recent_traces(
            client=client,
            project_name=args.project,
            sample_rate=args.sample_rate,
            max_runs=args.max_runs,
        )
        print(f"Online eval pass complete: {stats}")
        return

    # live-in-a-terminal version. For production, use --once on a cron schedule instead.
    while True:
        stats = score_recent_traces(
            client=client,
            project_name=args.project,
            sample_rate=args.sample_rate,
            max_runs=args.max_runs,
        )
        print(f"Online eval pass complete: {stats}")
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
