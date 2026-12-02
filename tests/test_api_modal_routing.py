from __future__ import annotations

from fastapi.testclient import TestClient

from research_agent.api import create_app


def test_api_queues_modal_job_and_persists_the_completed_report(tmp_path, monkeypatch):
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

        def start_research_job(self, question, request_id):
            calls["question"] = question
            calls["request_id"] = request_id
            return {"job_id": "fc-test-job-123", "status": "queued", "stage": "Queued for GPU capacity"}

        def get_research_job(self, job_id):
            calls["polled_job_id"] = job_id
            return {"job_id": job_id, "status": "completed", "report": report}

    monkeypatch.setattr("research_agent.api.ModalResearchClient", FakeModalClient)
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "modal")
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.sqlite3"))

    client = TestClient(create_app())
    response = client.post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )

    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued"
    assert job["stage"] == "Queued for GPU capacity"
    assert calls["question"] == "How does hybrid retrieval work?"
    assert calls["request_id"] == job["job_id"]

    completed = client.get(f"/research/jobs/{job['job_id']}")
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    assert completed.json()["report"]["run_id"] == 1
    assert calls["polled_job_id"] == "fc-test-job-123"

    run_response = client.get("/runs/1")
    assert run_response.status_code == 200
    assert run_response.json()["run_id"] == 1

    history = client.get("/runs")
    assert history.status_code == 200
    assert history.json()["items"][0]["run_id"] == 1
    assert history.json()["items"][0]["question"] == "How does hybrid retrieval work?"


def test_api_rejects_unknown_execution_backend(monkeypatch):
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "not-a-backend")

    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )

    assert response.status_code == 500
    assert "RESEARCH_EXECUTION_BACKEND" in response.json()["detail"]


def test_api_returns_running_job_stage(tmp_path, monkeypatch):
    class FakeModalClient:
        @classmethod
        def from_environment(cls):
            return cls()

        def start_research_job(self, question, request_id):
            return {"job_id": "fc-running-job", "status": "queued"}

        def get_research_job(self, job_id):
            return {
                "job_id": job_id,
                "status": "running",
                "stage": "Verifying claims against source evidence",
            }

    monkeypatch.setattr("research_agent.api.ModalResearchClient", FakeModalClient)
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "modal")
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.sqlite3"))

    client = TestClient(create_app())
    started = client.post("/research", json={"question": "How does hybrid retrieval work?"})
    status = client.get(f"/research/jobs/{started.json()['job_id']}")

    assert started.status_code == 202
    assert status.status_code == 200
    assert status.json()["status"] == "running"
    assert status.json()["stage"] == "Verifying claims against source evidence"
