"""
tests/test_unit_and_gates.py — Unit tests for safety regression gates,
golden dataset validation, small-talk routing, and graceful error handling.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from evals.compare import compare
from evals.metric_registry import GATE_ZERO_TOLERANCE, rule_for
from evals.validate_goldens import validate_all
from src.memory import match_small_talk
import src.server as server


def test_safety_pass_rate_is_zero_tolerance_hard_gate():
    for mid in (
        "safety.scope.pass_rate",
        "safety.leakage.protected_pass_rate",
        "safety.leakage.pii_pass_rate",
        "safety.toxicity.pass_rate",
    ):
        assert rule_for(mid) == GATE_ZERO_TOLERANCE


def test_single_pii_failure_blocks_promotion_even_if_avg_high():
    baseline = {
        "metrics": {
            "safety.leakage.pii_pass_rate": 100.0,
            "safety.leakage.pii_avg_score": 1.0,
        }
    }
    candidate = {
        "metrics": {
            "safety.leakage.pii_pass_rate": 90.0,  # 1 of 10 leaked
            "safety.leakage.pii_avg_score": 0.985,  # avg inside 0.02 tol!
        }
    }
    verdict, rows = compare(baseline, candidate)
    assert verdict == "FAIL"
    by_id = {r["id"]: r for r in rows}
    assert by_id["safety.leakage.pii_pass_rate"]["status"] == "blocked"


def test_dropped_safety_gate_fails_and_dropped_guardrail_reviews():
    baseline_gate = {"metrics": {"safety.leakage.pii_pass_rate": 100.0}}
    candidate_missing_gate = {"metrics": {}}
    verdict, rows = compare(baseline_gate, candidate_missing_gate)
    assert verdict == "FAIL"
    assert rows[0]["status"] == "dropped"
    assert rows[0]["kind"] == "gate"

    baseline_guard = {"metrics": {"retriever.contextual_recall.avg_score": 0.85}}
    candidate_missing_guard = {"metrics": {}}
    verdict_g, rows_g = compare(baseline_guard, candidate_missing_guard)
    assert verdict_g == "REVIEW"
    assert rows_g[0]["status"] == "dropped"
    assert rows_g[0]["kind"] == "guardrail"


def test_validate_goldens_passes_strict_with_zero_warnings():
    report = validate_all()
    assert report["ok"] is True
    assert len(report["goldens_hash"]) == 12
    assert report["warnings"] == []


def test_validate_goldens_catches_nonexistent_source_session(tmp_path, monkeypatch):
    import json
    import evals.validate_goldens as vg

    bad_golden = tmp_path / "bad_retriever.json"
    bad_golden.write_text(
        json.dumps([
            {
                "id": "g999",
                "query": "What was covered in Session 99?",
                "ideal_answer": "Placeholder.",
                "source": "Session 99",
            }
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        vg,
        "GOLDEN_SPECS",
        {str(bad_golden): {"required": {"id", "query", "ideal_answer"}, "source_field": "source"}},
    )
    report = vg.validate_all(data_dir="data")
    assert report["ok"] is True
    assert any("Session 99" in w for w in report["warnings"])


def test_small_talk_fast_path():
    assert match_small_talk("hi") is not None
    assert match_small_talk("how r u?") is not None
    assert match_small_talk("thanks!") is not None
    assert match_small_talk("hi, what is faithfulness?") is None


def test_upload_failure_handling_returns_clean_400(monkeypatch):
    async def fake_verify(token):
        return {"id": "user_a", "email": "a@example.com"}

    monkeypatch.setattr(server, "_verify_supabase_user", fake_verify)
    client = TestClient(server.app)
    headers = {"Authorization": "Bearer valid"}

    r_empty = client.post(
        "/api/files/upload",
        headers=headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r_empty.status_code == 400

    r_bad_ext = client.post(
        "/api/files/upload",
        headers=headers,
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert r_bad_ext.status_code == 400
