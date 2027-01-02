from __future__ import annotations

import httpx
import pytest

from research_core.url_fetch import HttpxURLFetcher, URLFetchError, _validate_public_url


def test_fetcher_extracts_readable_html_and_redacts_access_tokens():
    body = """
    <html><head><title>Assessment guide</title>
    <script>window.secret = 'ignore this';</script></head>
    <body><nav>Navigation text</nav><main>
    <h1>GenAI Engineering Assessment</h1>
    <p>The practical assessment evaluates retrieval, prompt design, and Python implementation.</p>
    <p>Candidates should explain trade-offs and validate the system with tests.</p>
    </main></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=body,
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        hit = HttpxURLFetcher(client=client).fetch(
            "https://8.8.8.8/guide?lookup_token=private"
        )
    finally:
        client.close()

    assert hit.title == "Assessment guide"
    assert "GenAI Engineering Assessment" in hit.content
    assert "retrieval, prompt design" in hit.content
    assert "window.secret" not in hit.content
    assert "Navigation text" not in hit.content
    assert "private" not in str(hit.url)
    assert hit.source_type == "user_url"


def test_fetcher_revalidates_redirect_destination_before_requesting_it():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            302,
            headers={"location": "http://127.0.0.1/private"},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(URLFetchError, match="non-public|private"):
            HttpxURLFetcher(client=client).fetch("https://8.8.8.8/start")
    finally:
        client.close()

    assert len(seen) == 1


def test_public_url_validator_rejects_private_network_addresses():
    with pytest.raises(URLFetchError, match="non-public"):
        _validate_public_url("http://127.0.0.1/internal")

    with pytest.raises(URLFetchError, match="non-public"):
        _validate_public_url("http://192.168.1.10/admin")
