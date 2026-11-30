"""
tests/test_structured_output.py — Unit tests for Pydantic structured outputs
across generator, RagPipeline, LTM extraction, and FastAPI endpoints.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

import src.rag_pipeline as rag_pipeline_mod
import src.server as server
from src.generator import generate_structured
from src.memory import LongTermMemoryStore
from src.schemas import ABSTENTION_TEXT, Citation, LtmExtraction, StructuredAnswer


class _FakeStructuredLLM:
    def __init__(self, payload):
        self.payload = payload
        self.last_prompt = None

    def with_structured_output(self, schema):
        def _invoke(prompt_val):
            self.last_prompt = prompt_val
            return self.payload

        return RunnableLambda(_invoke)


def test_generate_structured_filters_invalid_citations_and_caps_lists():
    fake_result = StructuredAnswer(
        answer="Online eval checks live production traffic without an answer key.",
        key_takeaways=["Runs on live traffic", "Needs no answer key", "T3", "T4", "T5"],
        citations=[
            Citation(source_index=1, quote="live production traffic"),
            Citation(source_index=99, quote="hallucinated index"),
        ],
        follow_up_questions=["Q1", "Q2", "Q3", "Q4"],
        abstained=False,
        confidence="high",
    )
    fake_llm = _FakeStructuredLLM(fake_result)

    out = generate_structured(
        "What is online eval?",
        ["Online eval means evaluating on live production traffic."],
        llm_override=fake_llm,
    )

    assert isinstance(out, StructuredAnswer)
    assert out.abstained is False
    assert out.confidence == "high"
    assert [c.source_index for c in out.citations] == [1]
    assert len(out.key_takeaways) == 4
    assert len(out.follow_up_questions) == 3


def test_generate_structured_normalizes_abstention():
    fake_result = StructuredAnswer(
        answer=ABSTENTION_TEXT,
        key_takeaways=["Should be cleared"],
        citations=[Citation(source_index=1, quote="Should be cleared")],
        follow_up_questions=["Should be cleared"],
        abstained=False,
        confidence="high",
    )
    fake_llm = _FakeStructuredLLM(fake_result)

    out = generate_structured("What is organic chemistry?", ["RAG eval chunk"], llm_override=fake_llm)
    assert out.abstained is True
    assert out.confidence == "low"
    assert out.key_takeaways == []
    assert out.citations == []
    assert out.follow_up_questions == []
    assert out.answer == ABSTENTION_TEXT


def test_ltm_update_uses_structured_output_and_scrubs_pii(tmp_path):
    store = LongTermMemoryStore(base_dir=tmp_path)
    fake_ltm = LtmExtraction(
        preferences=["concise explanations", "email alice@example.com"],
        topics_explored=["faithfulness"],
        weak_areas=["contextual precision"],
        session_summary="Reviewed faithfulness using token sk-1234567890abcdef1234.",
    )
    fake_llm = _FakeStructuredLLM(fake_ltm)

    saved = store.update_from_history(
        "student_1",
        [{"role": "user", "content": "Explain faithfulness"}],
        llm=fake_llm,
    )

    assert "faithfulness" in saved["topics_explored"]
    assert "alice@example.com" not in str(saved)
    assert "sk-1234567890abcdef1234" not in str(saved)


def test_pipeline_invoke_structured_small_talk_and_rag(monkeypatch):
    class _StubPipeline(rag_pipeline_mod.RagPipeline):
        def __init__(self):
            pass

        def prepare(self, query, history=None, user_id=None, use_ltm=False, scope="course"):
            if query == "hi":
                return {
                    "query": query,
                    "rewritten_query": query,
                    "context": [],
                    "long_term_memory": "",
                    "small_talk_answer": "Hi! Ask me about LLM evals.",
                }
            return {
                "query": query,
                "rewritten_query": query,
                "context": ["Faithfulness measures groundedness."],
                "long_term_memory": "",
                "small_talk_answer": None,
            }

    monkeypatch.setattr(
        rag_pipeline_mod,
        "generate_structured",
        lambda q, ctx, history=None, long_term_memory=None: StructuredAnswer(
            answer="Faithfulness measures groundedness.",
            key_takeaways=["Measures groundedness"],
            citations=[Citation(source_index=1, quote="Faithfulness measures groundedness.")],
            follow_up_questions=["How is it scored?"],
            abstained=False,
            confidence="high",
        ),
    )

    pipe = _StubPipeline()
    st = pipe.invoke_structured("hi")
    assert st["structured"]["abstained"] is False
    assert st["structured"]["confidence"] == "high"
    assert st["context"] == []

    rag_res = pipe.invoke_structured("What is faithfulness?")
    assert rag_res["answer"] == "Faithfulness measures groundedness."
    assert rag_res["structured"]["citations"][0]["source_index"] == 1


def test_api_chat_structured_sync_sse_and_dedicated_endpoint(monkeypatch):
    async def fake_verify(token):
        return {"id": "user_1", "email": "u@example.com"} if token == "valid" else None

    structured_payload = StructuredAnswer(
        answer="Grounded answer.",
        key_takeaways=["Takeaway 1"],
        citations=[Citation(source_index=1, quote="Chunk 1")],
        follow_up_questions=["Next question?"],
        abstained=False,
        confidence="high",
    ).model_dump()

    fake_rag = SimpleNamespace(
        invoke_structured=lambda *args, **kwargs: {
            "query": args[0],
            "rewritten_query": args[0],
            "context": ["Chunk 1"],
            "structured": structured_payload,
            "answer": "Grounded answer.",
        }
    )

    monkeypatch.setattr(server, "_verify_supabase_user", fake_verify)
    monkeypatch.setattr(server, "_get_pipeline", lambda: fake_rag)

    client = TestClient(server.app)
    headers = {"Authorization": "Bearer valid"}

    # 1. /api/chat with stream=False, structured=True
    r_sync = client.post(
        "/api/chat",
        headers=headers,
        json={"query": "What is drift?", "stream": False, "structured": True},
    )
    assert r_sync.status_code == 200
    body = r_sync.json()
    assert body["answer"] == "Grounded answer."
    assert body["structured"]["confidence"] == "high"
    assert body["structured"]["key_takeaways"] == ["Takeaway 1"]

    # 2. /api/chat/structured dedicated endpoint
    r_ded = client.post(
        "/api/chat/structured",
        headers=headers,
        json={"query": "What is drift?"},
    )
    assert r_ded.status_code == 200
    assert r_ded.json()["structured"]["citations"][0]["source_index"] == 1

    # 3. /api/chat with stream=True, structured=True (SSE events)
    r_sse = client.post(
        "/api/chat",
        headers=headers,
        json={"query": "What is drift?", "stream": True, "structured": True},
    )
    assert r_sse.status_code == 200
    assert "event: structured" in r_sse.text
    assert json.dumps("Takeaway 1") in r_sse.text
    assert "event: done" in r_sse.text
