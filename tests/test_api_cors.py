from fastapi.testclient import TestClient

from research_agent.api import create_app


def _preflight(origin: str):
    return TestClient(create_app()).options(
        "/research",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


def test_default_vue_dev_origins_can_call_research_api(monkeypatch):
    monkeypatch.delenv("FRONTEND_ORIGINS", raising=False)

    response = _preflight("http://localhost:5173")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_frontend_origins_can_be_restricted_for_deployment(monkeypatch):
    monkeypatch.setenv("FRONTEND_ORIGINS", "https://research.example.com")

    allowed = _preflight("https://research.example.com")
    rejected = _preflight("http://localhost:5173")

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://research.example.com"
    assert rejected.status_code == 400
    assert "access-control-allow-origin" not in rejected.headers
