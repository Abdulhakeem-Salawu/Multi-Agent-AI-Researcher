from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from research_core.schemas import ResearchReport


class ModalResearchError(RuntimeError):
    """Raised when the remote Modal research service cannot complete a request."""


@dataclass(frozen=True)
class ModalResearchClient:
    """Small GCP-side client for the private Modal research Web Function."""

    base_url: str
    proxy_token_id: str
    proxy_token_secret: str
    timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "MODAL_RESEARCH_URL must be an HTTPS URL without embedded credentials, "
                "query parameters or fragments."
            )
        if not self.proxy_token_id.strip() or not self.proxy_token_secret.strip():
            raise ValueError("Modal proxy-token ID and secret are both required.")
        if self.timeout_seconds <= 0:
            raise ValueError("Modal request timeout must be positive.")

    @classmethod
    def from_environment(cls) -> ModalResearchClient:
        """Build the client from Cloud Run environment/Secret Manager mappings."""
        base_url = os.getenv("MODAL_RESEARCH_URL", "").strip()
        if not base_url:
            raise RuntimeError("Set MODAL_RESEARCH_URL to the deployed Modal research service URL.")

        token_id = os.getenv("MODAL_PROXY_TOKEN_ID", "").strip()
        token_secret = os.getenv("MODAL_PROXY_TOKEN_SECRET", "").strip()
        if not token_id or not token_secret:
            raise RuntimeError(
                "Set MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET using GCP Secret Manager."
            )

        try:
            timeout_seconds = float(os.getenv("MODAL_RESEARCH_TIMEOUT_SECONDS", "900"))
        except ValueError as exc:
            raise RuntimeError("MODAL_RESEARCH_TIMEOUT_SECONDS must be a number.") from exc

        return cls(
            base_url=base_url,
            proxy_token_id=token_id,
            proxy_token_secret=token_secret,
            timeout_seconds=timeout_seconds,
        )

    @property
    def research_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/research"

    def run_research(self, question: str, request_id: str) -> dict:
        """Call Modal once and validate its response against the public report schema.

        The client intentionally does not retry: repeating a timed-out long-running
        research request could start a duplicate GPU workload.
        """
        headers = {
            "Content-Type": "application/json",
            "Modal-Key": self.proxy_token_id,
            "Modal-Secret": self.proxy_token_secret,
            "X-Research-Run-ID": request_id,
        }
        try:
            response = httpx.post(
                self.research_url,
                headers=headers,
                json={"question": question, "request_id": request_id},
                timeout=httpx.Timeout(
                    self.timeout_seconds,
                    connect=min(self.timeout_seconds, 15.0),
                ),
            )
        except httpx.TimeoutException as exc:
            raise ModalResearchError(
                "The Modal research request timed out. Check the Modal run before submitting it again."
            ) from exc
        except httpx.HTTPError as exc:
            raise ModalResearchError(
                f"Could not reach the Modal research service ({type(exc).__name__})."
            ) from exc

        if response.is_error:
            raise ModalResearchError(
                f"The Modal research service returned HTTP {response.status_code}."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ModalResearchError("The Modal research service returned invalid JSON.") from exc

        try:
            report = ResearchReport.model_validate(payload)
        except (ValidationError, TypeError) as exc:
            raise ModalResearchError(
                "The Modal research service returned a response that does not match ResearchReport."
            ) from exc

        return report.model_dump(mode="json")
