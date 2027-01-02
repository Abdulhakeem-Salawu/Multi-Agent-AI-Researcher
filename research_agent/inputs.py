from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_URL_RE = re.compile(r"""https?://[^\s<>\[\]"']+""", re.IGNORECASE)
_MARKDOWN_TARGET_RE = re.compile(r"\]\((https?://[^)\s]+)\)", re.IGNORECASE)
_INTERVIEW_REQUEST_RE = re.compile(
    r"\b(?:mock|practice)\s+(?:interview|assessment|exam|quiz)\b",
    re.IGNORECASE,
)


def _normalise_candidate(candidate: str) -> str | None:
    value = candidate.strip().strip("<>\"'")
    value = value.rstrip(".,;:!?)]}\\")
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None
        _ = parsed.port
        if parsed.username or parsed.password:
            return None
    except ValueError:
        return None
    return value


def extract_urls(message: str) -> list[str]:
    """Extract HTTP(S) URLs from plain text and Markdown links, preserving query strings."""
    candidates = [match.group(1) for match in _MARKDOWN_TARGET_RE.finditer(message or "")]
    candidates.extend(match.group(0) for match in _URL_RE.finditer(message or ""))
    urls: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        url = _normalise_candidate(candidate)
        if url and url.casefold() not in seen:
            urls.append(url)
            seen.add(url.casefold())
    return urls


def extract_follow_up_requests(message: str) -> list[str]:
    """Keep clear secondary interview/practice requests separate from research planning."""
    requests: list[str] = []
    for line in (message or "").splitlines():
        cleaned = line.strip(" \t-*")
        if not cleaned or not _INTERVIEW_REQUEST_RE.search(cleaned):
            continue
        if re.search(
            r"\b(?:let'?s|can we|could we|please|i want|i would like|start|begin|do)\b",
            cleaned,
            re.IGNORECASE,
        ):
            requests.append(cleaned[:500])
    return list(dict.fromkeys(requests))


def strip_urls_and_follow_ups(message: str, urls: list[str], follow_ups: list[str]) -> str:
    """Create a planner-only query without URL tokens or separate interactive requests."""
    text = message or ""
    for url in urls:
        text = text.replace(url, " ")
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"https?://[^\s<>]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"(?im)^\s*(?:these links|the following links|links below)\s+"
        r"(?:should|will|may)\s+help[^\n]*$",
        " ",
        text,
    )
    for request in follow_ups:
        text = text.replace(request, " ")
    text = re.sub(r"(?im)^\s*\[?https?://.*$", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(" \n\t-")


def redact_url(url: str, *, marker: str = "[REDACTED]") -> str:
    """Redact credential-like query parameters before URLs enter reports or prompts."""
    try:
        parsed = urlsplit(url)
        secret_keys = {
            "token", "lookup_token", "access_token", "refresh_token", "api_key",
            "apikey", "secret", "signature", "sig", "authorization", "auth",
            "password", "passwd", "session", "client_secret",
        }
        query = [
            (key, marker if key.casefold() in secret_keys else value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        ]
        return urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
        )
    except ValueError:
        return "[URL REDACTED]"
