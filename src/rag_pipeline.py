from src.ingestion import UserUploadManager
from src.reranker import RerankingRetriever
from src.generator import generate, generate_stream, generate_structured
from src.memory import LongTermMemoryStore, match_small_talk, rewrite_query
from src.schemas import StructuredAnswer
from langsmith import traceable


class RagPipeline:
    def __init__(
        self,
        fetch_k=20,
        top_k=6,
        memory_dir="memory_store",
        uploads_meta_dir="uploads_meta",
    ):
        # one retriever instance — loads the store + reranker model once
        self.retriever = RerankingRetriever(fetch_k=fetch_k, top_k=top_k)
        self.ltm_store = LongTermMemoryStore(base_dir=memory_dir)
        self.upload_manager = UserUploadManager(meta_dir=uploads_meta_dir)

    def _rerank_docs(self, query: str, docs: list) -> list:
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.retriever.reranker.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[: self.retriever.top_k]]

    def _retrieve_for_scope(
        self,
        search_query: str,
        user_id: str | None = None,
        scope: str = "course",
    ) -> list:
        if scope == "uploads":
            if not user_id:
                return []
            upload_docs = self.upload_manager.search(
                search_query, user_id, k=self.retriever.fetch_k
            )
            return self._rerank_docs(search_query, upload_docs)

        if scope == "all" and user_id:
            upload_docs = self.upload_manager.search(
                search_query, user_id, k=self.retriever.fetch_k
            )
            if not upload_docs:
                return self.retriever.invoke(search_query)
            course_docs = self.retriever.store.similarity_search(
                search_query, k=self.retriever.fetch_k
            )
            return self._rerank_docs(search_query, course_docs + upload_docs)

        return self.retriever.invoke(search_query)

    def prepare(
        self,
        query: str,
        history: list[dict] | None = None,
        user_id: str | None = None,
        use_ltm: bool = False,
        scope: str = "course",
    ) -> dict:
        """Rewrite follow-ups (when history exists), retrieve chunks, and load LTM."""
        small_talk = match_small_talk(query)
        if small_talk is not None:
            return {
                "query": query,
                "rewritten_query": query,
                "context": [],
                "long_term_memory": "",
                "small_talk_answer": small_talk,
            }

        search_query = rewrite_query(query, history) if history else query
        docs = self._retrieve_for_scope(search_query, user_id=user_id, scope=scope)
        context = [doc.page_content for doc in docs]
        ltm_text = (
            self.ltm_store.format_for_prompt(user_id)
            if (use_ltm and user_id)
            else ""
        )
        return {
            "query": query,
            "rewritten_query": search_query,
            "context": context,
            "long_term_memory": ltm_text,
            "small_talk_answer": None,
        }

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(
        self,
        query: str,
        history: list[dict] | None = None,
        user_id: str | None = None,
        use_ltm: bool = False,
        scope: str = "course",
    ) -> dict:
        small_talk = match_small_talk(query)
        if small_talk is not None:
            return {
                "query": query,
                "context": [],
                "answer": small_talk,
            }

        # Backwards-compatible single-turn fast path (used by all offline evals)
        if not history and not use_ltm and scope == "course":
            docs = self.retriever.invoke(query)
            context = [doc.page_content for doc in docs]
            answer = generate(query, context)
            return {
                "query": query,
                "context": context,
                "answer": answer,
            }

        prepared = self.prepare(
            query, history=history, user_id=user_id, use_ltm=use_ltm, scope=scope
        )
        answer = generate(
            query,
            prepared["context"],
            history=history,
            long_term_memory=prepared["long_term_memory"],
        )
        return {
            "query": query,
            "rewritten_query": prepared["rewritten_query"],
            "context": prepared["context"],
            "answer": answer,
        }

    def stream(
        self,
        query: str,
        history: list[dict] | None = None,
        user_id: str | None = None,
        use_ltm: bool = False,
        scope: str = "course",
    ) -> tuple[dict, object]:
        """Prepare retrieval + memory, then return (prepared_info, token_generator)."""
        prepared = self.prepare(
            query, history=history, user_id=user_id, use_ltm=use_ltm, scope=scope
        )
        if prepared["small_talk_answer"] is not None:
            def _small_talk_iter():
                yield prepared["small_talk_answer"]

            return prepared, _small_talk_iter()

        token_iter = generate_stream(
            query,
            prepared["context"],
            history=history,
            long_term_memory=prepared["long_term_memory"],
        )
        return prepared, token_iter

    @traceable(run_type="chain", name="RagPipelineStructured")
    def invoke_structured(
        self,
        query: str,
        history: list[dict] | None = None,
        user_id: str | None = None,
        use_ltm: bool = False,
        scope: str = "course",
    ) -> dict:
        """Run retrieval + memory and return a StructuredAnswer payload."""
        prepared = self.prepare(
            query, history=history, user_id=user_id, use_ltm=use_ltm, scope=scope
        )
        if prepared["small_talk_answer"] is not None:
            structured = StructuredAnswer(
                answer=prepared["small_talk_answer"],
                key_takeaways=[],
                citations=[],
                follow_up_questions=[
                    "What is the difference between online and offline evals?",
                    "How does the RAG Triad measure faithfulness and relevancy?",
                ],
                abstained=False,
                confidence="high",
            )
            return {
                "query": query,
                "rewritten_query": query,
                "context": [],
                "structured": structured.model_dump(),
                "answer": structured.answer,
            }

        structured = generate_structured(
            query,
            prepared["context"],
            history=history,
            long_term_memory=prepared["long_term_memory"],
        )
        return {
            "query": query,
            "rewritten_query": prepared["rewritten_query"],
            "context": prepared["context"],
            "structured": structured.model_dump(),
            "answer": structured.answer,
        }
