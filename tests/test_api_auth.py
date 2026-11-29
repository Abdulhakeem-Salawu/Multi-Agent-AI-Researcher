from fastapi.testclient import TestClient

import research_agent.auth as auth_module
from research_agent.api import create_app


def test_research_routes_reject_missing_google_token_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-web-client-id")
    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )
    assert response.status_code == 401


def test_health_is_public_when_auth_enabled(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    response = TestClient(create_app()).get("/health")
    assert response.status_code == 200


def test_valid_google_identity_reaches_owned_run_lookup(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-web-client-id")
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "runs.sqlite3"))
    monkeypatch.setenv("RESEARCH_STORAGE_BACKEND", "sqlite")
    monkeypatch.setattr(
        auth_module,
        "verify_google_token",
        lambda token, client_id: {
            "sub": "google-subject-123",
            "email": "researcher@example.com",
            "email_verified": True,
        },
    )

    response = TestClient(create_app()).get(
        "/runs/123",
        headers={"Authorization": "Bearer valid-google-token"},
    )
    # The token was accepted; the requested record simply does not exist.
    assert response.status_code == 404


def test_unverified_google_email_is_rejected(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-web-client-id")
    monkeypatch.setattr(
        auth_module,
        "verify_google_token",
        lambda token, client_id: {
            "sub": "google-subject-123",
            "email": "researcher@example.com",
            "email_verified": False,
        },
    )

    response = TestClient(create_app()).get(
        "/runs/123",
        headers={"Authorization": "Bearer valid-google-token"},
    )
    assert response.status_code == 401


def test_missing_google_client_id_fails_closed(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "true")
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
    response = TestClient(create_app()).get(
        "/runs/123",
        headers={"Authorization": "Bearer present-token"},
    )
    assert response.status_code == 503


def test_auth_disabled_allows_local_api_requests(monkeypatch):
    monkeypatch.setenv("RESEARCH_AUTH_REQUIRED", "false")
    monkeypatch.setenv("RESEARCH_EXECUTION_BACKEND", "invalid")
    response = TestClient(create_app()).post(
        "/research",
        json={"question": "How does hybrid retrieval work?"},
    )
    assert response.status_code == 500
    assert "RESEARCH_EXECUTION_BACKEND" in response.json()["detail"]
