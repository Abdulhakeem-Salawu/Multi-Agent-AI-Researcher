from __future__ import annotations

import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from .schemas import SearchHit


class URLFetchError(RuntimeError):
    """Raised when a user-provided URL cannot be fetched safely or parsed usefully."""


class _ReadableHTML(HTMLParser):
    _IGNORED = {"script", "style", "noscript", "svg", "template", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._in_title = False
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
        if tag in self._IGNORED:
            self._ignored_depth += 1
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.text_parts.append("\\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        if tag in self._IGNORED and self._ignored_depth:
            self._ignored_depth -= 1
        if tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.text_parts.append("\\n")

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if not value:
            return
        if self._in_title:
            self.title_parts.append(value)
        if not self._ignored_depth:
            self.text_parts.append(value)

    @property
    def title(self) -> str:
        return " ".join(self.title_parts).strip()

    @property
    def text(self) -> str:
        import re

        return re.sub(r"\\n{3,}", "\\n\\n", "\\n".join(self.text_parts)).strip()


def _validate_public_url(url: str) -> None:
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise URLFetchError("Only absolute HTTP(S) URLs are supported.")
        if parsed.username or parsed.password:
            raise URLFetchError("URLs containing embedded credentials are not supported.")
        host = parsed.hostname.rstrip(".").lower()
        if host in {"localhost"} or host.endswith((".localhost", ".local", ".internal", ".test")):
            raise URLFetchError("Local and internal network addresses are not allowed.")
        try:
            address = ipaddress.ip_address(host)
            if not address.is_global:
                raise URLFetchError("Private, reserved, and non-public IP addresses are not allowed.")
        except ValueError:
            records = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            if not records:
                raise URLFetchError("The URL hostname did not resolve to a public address.")
            for record in records:
                address = ipaddress.ip_address(record[4][0])
                if not address.is_global:
                    raise URLFetchError("The URL hostname resolves to a private or non-public address.")
    except URLFetchError:
        raise
    except (ValueError, OSError, socket.gaierror) as exc:
        raise URLFetchError("The URL is malformed or its hostname could not be safely resolved.") from exc


class HttpxURLFetcher:
    """Fetch a user-supplied public URL directly and extract readable HTML/text.

    Redirects are followed manually so every destination is validated before the next
    request. JavaScript-only pages and authenticated content that is not available to
    the server-side fetcher fail explicitly rather than silently falling back to search.
    """

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        max_bytes: int = 4_000_000,
        max_redirects: int = 5,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self._client = client

    def fetch(self, url: str) -> SearchHit:
        current_url = url
        owns_client = self._client is None
        client = self._client or httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": "MultiAgentResearcher/1.0 (+user-provided-source-fetch)"},
            follow_redirects=False,
        )
        try:
            response = None
            for redirect_count in range(self.max_redirects + 1):
                _validate_public_url(current_url)
                response = client.get(current_url, follow_redirects=False)
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise URLFetchError("The source returned a redirect without a destination.")
                    if redirect_count >= self.max_redirects:
                        raise URLFetchError("The source exceeded the redirect limit.")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                break
            if response is None:
                raise URLFetchError("The source could not be fetched.")
            _validate_public_url(str(response.url))
            if len(response.content) > self.max_bytes:
                raise URLFetchError("The source is larger than the configured fetch limit.")
            content_type = response.headers.get("content-type", "").lower()
            if "pdf" in content_type or str(response.url).lower().endswith(".pdf"):
                raise URLFetchError("PDF URLs are not supported by the direct HTML/text fetcher yet.")
            raw_text = response.text
            if "html" in content_type or "<html" in raw_text[:1000].lower():
                parser = _ReadableHTML()
                parser.feed(raw_text)
                title = parser.title or str(response.url)
                content = parser.text
            elif content_type.startswith("text/") or not content_type:
                title = str(response.url)
                content = raw_text.strip()
            else:
                raise URLFetchError(f"Unsupported source content type: {content_type or 'unknown'}.")
            if len(content) < 80:
                raise URLFetchError(
                    "The URL returned too little readable text; it may require JavaScript or authentication."
                )
            return SearchHit(
                title=title[:500],
                url=str(response.url),
                content=content[: self.max_bytes],
                raw_content=content[: self.max_bytes],
                score=1.0,
            )
        except httpx.HTTPStatusError as exc:
            raise URLFetchError(f"The source returned HTTP {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise URLFetchError(f"The source request failed ({type(exc).__name__}).") from exc
        finally:
            if owns_client:
                client.close()
