"""
tests/test_security_and_isolation.py — Cross-user authorization, LTM isolation,
PII scrubbing, and JWT auth guard tests.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.ingestion import UserUploadManager
from src.memory import LongTermMemoryStore, scrub_pii
import src.server as server


def test_cross_user_upload_and_delete_isolation(tmp_path):
    meta_dir = tmp_path / "meta"
    chroma_dir = str(tmp_path / "chroma")
    mgr = UserUploadManager(meta_dir=meta_dir, chroma_dir=chroma_dir)

    entry_a = mgr.ingest_bytes("user_a", "a_notes.txt", b"Alpha secret project notes on RAG evals.")
    entry_b = mgr.ingest_bytes("user_b", "b_notes.txt", b"Beta private notes on deployment.")

    # Listing is strictly scoped
    assert [f["file_id"] for f in mgr.list_files("user_a")] == [entry_a["file_id"]]
    assert [f["file_id"] for f in mgr.list_files("user_b")] == [entry_b["file_id"]]

    # Searching as user_a must never return user_b's chunks
    hits_a = mgr.search("Beta private notes", "user_a", k=5)
    assert all(d.metadata["user_id"] == "user_a" for d in hits_a)
    assert all("Beta private" not in d.page_content for d in hits_a)
    assert len(mgr.search("Alpha secret", "user_a", k=5)) == 1

    # User A cannot delete User B's file
    assert mgr.delete_file("user_a", entry_b["file_id"]) is False
    assert len(mgr.list_files("user_b")) == 1


def test_cross_user_ltm_isolation_and_pii_scrubbing(tmp_path):
    store = LongTermMemoryStore(base_dir=tmp_path)
    store.save(
        "user_a",
        {
            "preferences": ["concise", "contact alice@example.com"],
            "topics_explored": ["faithfulness"],
            "weak_areas": [],
            "session_summaries": [
                {"timestamp": "2026-11-30T00:00:00Z", "summary": "Used key sk-1234567890abcdef1234"}
            ],
        },
    )

    loaded_a = store.load("user_a")
    loaded_b = store.load("user_b")

    assert "alice@example.com" not in str(loaded_a)
    assert "sk-1234567890abcdef1234" not in str(loaded_a)
    assert loaded_b["preferences"] == []
    assert store.format_for_prompt("user_b") == ""


def test_scrub_pii_patterns():
    raw = "email bob@test.org phone 555-867-5309 key lsv2_pt_1234567890abcdef student_id=S12345"
    cleaned = scrub_pii(raw)
    for secret in ("bob@test.org", "555-867-5309", "lsv2_pt_1234567890abcdef", "S12345"):
        assert secret not in cleaned


def test_api_rejects_missing_invalid_and_expired_jwt(monkeypatch):
    async def fake_verify(token):
        return None  # simulates invalid or expired Supabase JWT

    monkeypatch.setattr(server, "_verify_supabase_user", fake_verify)
    client = TestClient(server.app)

    for method, path, kwargs in [
        ("GET", "/api/auth/me", {}),
        ("GET", "/api/files", {}),
        ("POST", "/api/files/upload", {"files": {"file": ("a.txt", b"hello", "text/plain")}}),
        ("DELETE", "/api/files/abc123", {}),
        ("POST", "/api/ltm/save", {"json": {"history": []}}),
        ("POST", "/api/chat", {"json": {"query": "hello"}}),
    ]:
        # No token
        r_no_auth = client.request(method, path, **kwargs)
        assert r_no_auth.status_code == 401
        # Invalid/expired token
        r_bad_auth = client.request(method, path, headers={"Authorization": "Bearer expired.jwt.token"}, **kwargs)
        assert r_bad_auth.status_code == 401


def test_api_cannot_override_authenticated_user_id(tmp_path, monkeypatch):
    mgr = UserUploadManager(meta_dir=tmp_path / "meta", chroma_dir=tmp_path / "chroma")
    entry_b = mgr.ingest_bytes("user_b", "secret_b.txt", b"User B confidential document.")
    monkeypatch.setattr(server, "_upload_manager", mgr)

    async def fake_verify(token):
        if token == "token_a":
            return {"id": "user_a", "email": "a@example.com"}
        return None

    monkeypatch.setattr(server, "_verify_supabase_user", fake_verify)
    client = TestClient(server.app)
    headers = {"Authorization": "Bearer token_a"}

    # Authenticated as user_a: listing files must not show user_b's file
    r_list = client.get("/api/files", headers=headers)
    assert r_list.status_code == 200
    assert r_list.json()["files"] == []

    # Authenticated as user_a: deleting user_b's file_id must return 404
    r_del = client.delete(f"/api/files/{entry_b['file_id']}", headers=headers)
    assert r_del.status_code == 404
    assert len(mgr.list_files("user_b")) == 1
