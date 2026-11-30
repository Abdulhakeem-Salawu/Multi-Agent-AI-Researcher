from __future__ import annotations

import modal
from fastapi.testclient import TestClient

from research_agent.modal_service import create_modal_research_api

REPORT = {
    "question": "How does evidence verification work?",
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


class FakeCall:
    object_id = "fc-test-call-123"

    def __init__(self, result=REPORT, *, pending=False, error=None):
        self.result = result
        self.pending = pending
        self.error = error
        self.timeout_seen = None

    def get(self, timeout=None):
        self.timeout_seen = timeout
        if self.error is not None:
            raise self.error
        if self.pending:
            raise modal.exception.TimeoutError("Still running")
        return self.result


class FakeWorker:
    def __init__(self, *, pending=False):
        self.calls = []
        self.call = FakeCall(pending=pending)

    def spawn(self, question, request_id):
        self.calls.append((question, request_id))
        return self.call

    def remote(self, question, request_id):
        self.calls.append((question, request_id))
        return REPORT


def test_modal_research_api_starts_and_polls_a_durable_function_call():
    worker = FakeWorker()
    progress_store = {}
    client = TestClient(
        create_modal_research_api(
            worker,
            model_id="Qwen/Qwen3-1.7B",
            progress_store=progress_store,
            call_loader=lambda job_id: worker.call,
        )
    )

    started = client.post(
        "/v1/research/jobs",
        json={
            "question": "How does evidence verification work?",
            "request_id": "gcp-run-12345678",
        },
    )

    assert started.status_code == 202
    assert started.json()["job_id"] == "fc-test-call-123"
    assert started.json()["status"] == "queued"
    assert worker.calls[0][0] == "How does evidence verification work?"
    assert progress_store["fc-test-call-123"]["request_id"] == "gcp-run-12345678"
    assert progress_store["gcp-run-12345678"]["api_job_created_at"]

    completed = client.get("/v1/research/jobs/fc-test-call-123")

    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    assert completed.json()["report"]["answer"] == "A tested answer."
    assert worker.call.timeout_seen == 0


def test_modal_research_api_returns_real_running_stage():
    worker = FakeWorker(pending=True)
    progress_store = {
        "fc-test-call-123": {"request_id": "gcp-run-12345678"},
        "gcp-run-12345678": {
            "status": "running",
            "stage": "Verifying claims against source evidence",
            "events": [
                {
                    "event_id": 1,
                    "type": "search_started",
                    "title": "Searching for evidence",
                    "message": "Looking up sources",
                    "created_at": "2026-11-29T10:00:00Z",
                }
            ],
            "last_event_id": 1,
        },
    }
    client = TestClient(
        create_modal_research_api(
            worker,
            model_id="Qwen/Qwen3-1.7B",
            progress_store=progress_store,
            call_loader=lambda job_id: worker.call,
        )
    )

    response = client.get("/v1/research/jobs/fc-test-call-123")

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["stage"] == "Verifying claims against source evidence"
    assert response.json()["events"][0]["type"] == "search_started"



def test_modal_research_api_keeps_transient_status_errors_nonterminal():
    worker = FakeWorker()
    worker.call = FakeCall(error=RuntimeError("temporary Modal control-plane error"))
    progress_store = {
        "fc-test-call-123": {"request_id": "gcp-run-12345678"},
        "gcp-run-12345678": {
            "status": "running",
            "stage": "Verifying claims against source evidence",
        },
    }
    client = TestClient(
        create_modal_research_api(
            worker,
            model_id="Qwen/Qwen3-1.7B",
            progress_store=progress_store,
            call_loader=lambda job_id: worker.call,
        )
    )

    response = client.get("/v1/research/jobs/fc-test-call-123")

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["stage"] == "Verifying claims against source evidence"


def test_modal_research_api_does_not_mark_progress_completed_before_report_is_ready():
    worker = FakeWorker(pending=True)
    progress_store = {
        "fc-test-call-123": {"request_id": "gcp-run-12345678"},
        "gcp-run-12345678": {
            "status": "completed",
            "stage": "Research complete",
        },
    }
    client = TestClient(
        create_modal_research_api(
            worker,
            model_id="Qwen/Qwen3-1.7B",
            progress_store=progress_store,
            call_loader=lambda job_id: worker.call,
        )
    )

    response = client.get("/v1/research/jobs/fc-test-call-123")

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["stage"] == "Finalising the completed research report"
    assert "report" not in response.json()


def test_modal_research_api_reports_worker_failure_from_progress_store():
    worker = FakeWorker()
    worker.call = FakeCall(error=RuntimeError("worker raised"))
    progress_store = {
        "fc-test-call-123": {"request_id": "gcp-run-12345678"},
        "gcp-run-12345678": {
            "status": "failed",
            "stage": "Research failed",
            "error": "ExecutionError",
        },
    }
    client = TestClient(
        create_modal_research_api(
            worker,
            model_id="Qwen/Qwen3-1.7B",
            progress_store=progress_store,
            call_loader=lambda job_id: worker.call,
        )
    )

    response = client.get("/v1/research/jobs/fc-test-call-123")

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["error"] == "ExecutionError"


def test_modal_research_api_preserves_the_legacy_synchronous_endpoint():
    worker = FakeWorker()
    client = TestClient(create_modal_research_api(worker, model_id="Qwen/Qwen3-1.7B"))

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


def test_modal_research_api_health_reports_model():
    client = TestClient(create_modal_research_api(FakeWorker(), model_id="Qwen/Qwen3-1.7B"))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model"] == "Qwen/Qwen3-1.7B"


def test_modal_research_api_validates_question_length():
    client = TestClient(create_modal_research_api(FakeWorker(), model_id="Qwen/Qwen3-1.7B"))

    response = client.post("/v1/research/jobs", json={"question": "short"})

    assert response.status_code == 422
