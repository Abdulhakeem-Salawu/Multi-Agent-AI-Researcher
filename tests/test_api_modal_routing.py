from __future__ import annotations

from fastapi.testclient import TestClient

from research_agent.api import create_app


def test_api_routes_through_modal_and_persists_the_report(tmp_path, monkeypatch):
    report = {
        "question": "How does hybrid retrieval work?",
        "answer": "It combines sparse and dense retrieval.",
        "sources": [],
        "claims": [],
        "claim_verifications": [],
        "report_review": {"status": "not_run"},
        "limitations": [],
        "query_plan": ["hybrid retrieval"],
        "research_rounds": 0,
        "run_id": None,
        "created_at": "2026-11-28T12:00:00Z",
    }
    calls = {}

    class FakeModalClient:
        @classmethod
        def from_environment(cls):
            return cls()

        def run_research(self, question, request_id):
            calls["question"] = question
            calls["request_id"] = request_id
            return report

    monkeypatch.setattr("research_agent.api.ModalResearchClient", FakeModalClient)
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "modal")
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.sqlite3"))

    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )

    assert response.status_code == 200
    assert response.json()["run_id"] == 1
    assert calls["question"] == "How does hybrid retrieval work?"
    assert calls["request_id"]
    run_response = TestClient(create_app()).get("/runs/1")
    assert run_response.status_code == 200
    assert run_response.json()["run_id"] == 1


def test_api_rejects_unknown_execution_backend(monkeypatch):
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "not-a-backend")

    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )

    assert response.status_code == 500
    assert "RESEARCH_EXECUTION_BACKEND" in response.json()["detail"]
