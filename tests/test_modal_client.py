from __future__ import annotations

import httpx
import pytest

from research_agent.modal_client import ModalResearchClient, ModalResearchError


def _client() -> ModalResearchClient:
    return ModalResearchClient(
        base_url="https://example--research-api.modal.run",
        proxy_token_id="wk-test",
        proxy_token_secret="ws-test",
        timeout_seconds=10,
    )


def _report() -> dict:
    return {
        "question": "How does hybrid retrieval work?",
        "answer": "It combines sparse and dense retrieval.",
        "sources": [],
        "claims": [],
        "claim_verifications": [],
        "report_review": {"status": "not_run"},
        "limitations": [],
        "query_plan": [],
        "research_rounds": 0,
        "run_id": None,
        "created_at": "2026-11-28T12:00:00Z",
    }


def test_modal_client_sends_proxy_auth_and_request_id(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        return httpx.Response(200, json=_report(), request=httpx.Request("POST", url))

    monkeypatch.setattr("research_agent.modal_client.httpx.post", fake_post)

    result = _client().run_research("How does hybrid retrieval work?", "run-12345678")

    assert result["question"] == "How does hybrid retrieval work?"
    assert captured["url"] == "https://example--research-api.modal.run/v1/research"
    assert captured["headers"]["Modal-Key"] == "wk-test"
    assert captured["headers"]["Modal-Secret"] == "ws-test"
    assert captured["headers"]["X-Research-Run-ID"] == "run-12345678"
    assert captured["payload"]["request_id"] == "run-12345678"


def test_modal_client_starts_async_job_with_proxy_auth(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        return httpx.Response(
            202,
            json={"job_id": "fc-test-job", "status": "queued"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("research_agent.modal_client.httpx.post", fake_post)

    result = _client().start_research_job("How does hybrid retrieval work?", "run-12345678")

    assert result["job_id"] == "fc-test-job"
    assert captured["url"] == "https://example--research-api.modal.run/v1/research/jobs"
    assert captured["headers"]["Modal-Key"] == "wk-test"
    assert captured["headers"]["Modal-Secret"] == "ws-test"
    assert captured["headers"]["X-Research-Run-ID"] == "run-12345678"
    assert captured["payload"]["request_id"] == "run-12345678"


def test_modal_client_polls_job_status(monkeypatch):
    captured = {}

    def fake_get(url, *, headers, timeout):
        captured.update(url=url, headers=headers, timeout=timeout)
        return httpx.Response(
            200,
            json={
                "job_id": "fc-test-job",
                "status": "running",
                "stage": "Verifying claims",
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("research_agent.modal_client.httpx.get", fake_get)

    result = _client().get_research_job("fc-test-job")

    assert result["status"] == "running"
    assert result["stage"] == "Verifying claims"
    assert captured["url"] == "https://example--research-api.modal.run/v1/research/jobs/fc-test-job"
    assert captured["headers"]["Modal-Key"] == "wk-test"
    assert captured["headers"]["Modal-Secret"] == "ws-test"


def test_modal_client_rejects_unknown_job_status(monkeypatch):
    def fake_get(url, **kwargs):
        return httpx.Response(
            200,
            json={"job_id": "fc-test-job", "status": "unknown"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("research_agent.modal_client.httpx.get", fake_get)

    with pytest.raises(ModalResearchError, match="unknown research-job status"):
        _client().get_research_job("fc-test-job")


def test_modal_client_rejects_non_https_or_credential_bearing_urls():
    for url in (
        "http://example.com",
        "https://user:password@example.com",
        "https://example.com?token=secret",
    ):
        with pytest.raises(ValueError, match="HTTPS URL"):
            ModalResearchClient(url, "wk-test", "ws-test")


def test_modal_client_rejects_incomplete_proxy_credentials():
    with pytest.raises(ValueError, match="both required"):
        ModalResearchClient("https://example.com", "wk-test", "")


def test_modal_client_does_not_retry_http_errors(monkeypatch):
    calls = 0

    def fake_post(url, **kwargs):
        nonlocal calls
        calls += 1
        return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setattr("research_agent.modal_client.httpx.post", fake_post)

    with pytest.raises(ModalResearchError, match="HTTP 503"):
        _client().run_research("How does hybrid retrieval work?", "run-12345678")

    assert calls == 1


def test_modal_client_rejects_malformed_research_reports(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(200, json={"question": "not a full report"}, request=httpx.Request("POST", url))

    monkeypatch.setattr("research_agent.modal_client.httpx.post", fake_post)

    with pytest.raises(ModalResearchError, match="does not match ResearchReport"):
        _client().run_research("How does hybrid retrieval work?", "run-12345678")
