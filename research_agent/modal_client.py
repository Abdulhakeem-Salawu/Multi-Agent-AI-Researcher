from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import quote, urlparse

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

    @property
    def jobs_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/research/jobs"

    def _headers(self, request_id: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Modal-Key": self.proxy_token_id,
            "Modal-Secret": self.proxy_token_secret,
        }
        if request_id:
            headers["X-Research-Run-ID"] = request_id
        return headers

    @staticmethod
    def _json(response: httpx.Response, *, operation: str) -> dict:
        if response.is_error:
            raise ModalResearchError(
                f"The Modal research service returned HTTP {response.status_code} during {operation}."
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ModalResearchError(
                f"The Modal research service returned invalid JSON during {operation}."
            ) from exc
        if not isinstance(payload, dict):
            raise ModalResearchError(
                f"The Modal research service returned an invalid response during {operation}."
            )
        return payload

    def _request_error(self, exc: httpx.HTTPError, *, operation: str) -> ModalResearchError:
        if isinstance(exc, httpx.TimeoutException):
            return ModalResearchError(
                f"The Modal service timed out while {operation}. The remote job may still be running."
            )
        return ModalResearchError(
            f"Could not reach the Modal research service during {operation} ({type(exc).__name__})."
        )

    def start_research_job(self, question: str, request_id: str) -> dict:
        """Start a durable Modal FunctionCall and return without waiting for inference."""
        try:
            response = httpx.post(
                self.jobs_url,
                headers=self._headers(request_id),
                json={"question": question, "request_id": request_id},
                timeout=httpx.Timeout(30.0, connect=15.0),
            )
        except httpx.HTTPError as exc:
            raise self._request_error(exc, operation="starting the research job") from exc

        payload = self._json(response, operation="starting the research job")
        job_id = payload.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ModalResearchError("The Modal service did not return a research job ID.")
        return payload

    def get_research_job(self, job_id: str) -> dict:
        """Read the current remote job state without waiting for its completion."""
        encoded_job_id = quote(job_id, safe="")
        try:
            response = httpx.get(
                f"{self.jobs_url}/{encoded_job_id}",
                headers=self._headers(),
                timeout=httpx.Timeout(15.0, connect=10.0),
            )
        except httpx.HTTPError as exc:
            raise self._request_error(exc, operation="checking research progress") from exc

        payload = self._json(response, operation="checking research progress")
        if payload.get("status") not in {"queued", "running", "completed", "failed"}:
            raise ModalResearchError("The Modal service returned an unknown research-job status.")
        return payload

    def run_research(self, question: str, request_id: str) -> dict:
        """Legacy synchronous call retained for compatibility and smoke tests.

        This client intentionally does not retry: repeating a timed-out long-running
        research request could start a duplicate GPU workload.
        """
        try:
            response = httpx.post(
                self.research_url,
                headers=self._headers(request_id),
                json={"question": question, "request_id": request_id},
                timeout=httpx.Timeout(
                    self.timeout_seconds,
                    connect=min(self.timeout_seconds, 15.0),
                ),
            )
        except httpx.HTTPError as exc:
            raise self._request_error(exc, operation="running research") from exc

        payload = self._json(response, operation="running research")
        try:
            report = ResearchReport.model_validate(payload)
        except (ValidationError, TypeError) as exc:
            raise ModalResearchError(
                "The Modal research service returned a response that does not match ResearchReport."
            ) from exc

        return report.model_dump(mode="json")
