from sentence_transformers import CrossEncoder
from src.config import RERANKER_MODEL
from src.retriever import load_store
from langsmith import traceable

CROSS_ENCODER = RERANKER_MODEL


class RerankingRetriever:
    def __init__(self, fetch_k=10, top_k=5, model_name=None):
        self.store = load_store()
        self.reranker = CrossEncoder(model_name or CROSS_ENCODER)
        self.fetch_k = fetch_k   # how many the bi-encoder brings back (over-retrieve)
        self.top_k = top_k       # how many survive after reranking

    @traceable(run_type="retriever", name="RerankingRetriever")
    def invoke(self, query):
        # 1. OVER-RETRIEVE: fast bi-encoder, deliberately more than we need
        candidates = self.store.similarity_search(query, k=self.fetch_k)

        # 2. RERANK: score each (query, chunk) pair TOGETHER with the cross-encoder
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        # 3. SORT by score, keep the best top_k
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]