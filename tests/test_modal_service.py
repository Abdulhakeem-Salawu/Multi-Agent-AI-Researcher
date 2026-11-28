from __future__ import annotations

from fastapi.testclient import TestClient

from research_agent.modal_service import create_modal_research_api


class FakeGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, state, *, config):
        self.calls.append((state, config))
        return {
            "report": {
                "question": state["question"],
                "answer": "A tested answer.",
                "sources": [],
                "claims": [],
                "claim_verifications": [],
                "report_review": {"status": "not_run"},
                "limitations": [],
                "query_plan": ["test query"],
                "research_rounds": 0,
                "run_id": None,
                "created_at": "2026-11-28T12:00:00Z",
            }
        }


def test_modal_research_api_executes_graph_and_returns_run_id_header():
    graph = FakeGraph()
    client = TestClient(create_modal_research_api(graph, model_id="Qwen/Qwen3-1.7B"))

    response = client.post(
        "/v1/research",
        json={
            "question": "How does evidence verification work?",
            "request_id": "gcp-run-12345678",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-research-run-id"] == "gcp-run-12345678"
    assert response.json()["answer"] == "A tested answer."
    assert graph.calls[0][0]["question"] == "How does evidence verification work?"
    assert graph.calls[0][1]["configurable"]["thread_id"] == "gcp-run-12345678"


def test_modal_research_api_health_reports_model():
    client = TestClient(create_modal_research_api(FakeGraph(), model_id="Qwen/Qwen3-1.7B"))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model"] == "Qwen/Qwen3-1.7B"


def test_modal_research_api_validates_question_length():
    client = TestClient(create_modal_research_api(FakeGraph(), model_id="Qwen/Qwen3-1.7B"))

    response = client.post("/v1/research", json={"question": "short"})

    assert response.status_code == 422
