import json

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

from src.config import (
    HF_EMBEDDING_MODEL,
    OLLAMA_JUDGE_MODEL,
    get_eval_async_config,
    get_judge_model,
)
from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7


# 1. LOAD the golden set --- the fixed, human-authored truth
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE RETRIEVER on each question to fill retrieval_context,
#    then build one test case per golden.
retriever = RerankingRetriever()

test_cases = []

for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieval_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )


# 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
judge = get_judge_model()
metrics = [
    ContextualRecallMetric(threshold=THRESHOLD, model=judge, include_reason=True),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=judge, include_reason=True),
]


# 4. EVALUATE --- every metric on every case, sequential for 6 GB VRAM
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=get_eval_async_config(),
    hyperparameters={
        "retriever": "reranker",
        "embedding_model": HF_EMBEDDING_MODEL,
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": getattr(retriever, "top_k", 5),
        "judge_model": OLLAMA_JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    },
)