from fastapi.testclient import TestClient

from research_agent.api import create_app


def test_research_routes_reject_missing_firebase_token_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )
    assert response.status_code == 401


def test_health_is_public_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    response = TestClient(create_app()).get("/health")
    assert response.status_code == 200


def test_auth_disabled_allows_local_api_requests(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "false")
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "invalid")
    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )
    assert response.status_code == 500
    assert "RESEARCH_EXECUTION_BACKEND" in response.json()["detail"]
