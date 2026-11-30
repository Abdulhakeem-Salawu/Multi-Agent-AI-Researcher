from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import modal
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from research_core.schemas import ResearchReport
from research_observability.tracing import flush_telemetry


class ModalResearchRequest(BaseModel):
    question: str = Field(min_length=8, max_length=2000)
    request_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )


def create_modal_research_api(
    research_worker: object,
    *,
    model_id: str,
    progress_store=None,
    call_loader: Callable | None = None,
) -> FastAPI:
    """Create a lightweight HTTP API that delegates work to durable Modal FunctionCalls."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        flush_telemetry()

    api = FastAPI(
        title="Multi-Agent AI Researcher - Modal runtime",
        version="0.2.0",
        description="Private asynchronous GPU-backed research execution API.",
        lifespan=lifespan,
    )

    def progress_for(job_id: str) -> dict:
        if progress_store is None:
            return {}
        metadata = progress_store.get(job_id, {}) or {}
        request_id = metadata.get("request_id")
        if not request_id:
            return metadata
        return progress_store.get(request_id, {}) or metadata

    def load_call(job_id: str):
        loader = call_loader or modal.FunctionCall.from_id
        try:
            return loader(job_id)
        except Exception as exc:
            # FunctionCall IDs are created by Modal moments before polling starts.
            # Treat control-plane lookup errors as transient; a bad first poll must
            # not terminate a healthy GPU job.
            raise HTTPException(
                status_code=503,
                detail="Modal could not check this research job yet. Please retry.",
            ) from exc

    @api.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "multi-agent-ai-researcher-modal",
            "model": model_id,
        }

    @api.post("/v1/research/jobs", status_code=202)
    def start_research_job(request: ModalResearchRequest) -> JSONResponse:
        request_id = request.request_id or str(uuid4())
        try:
            queued_event = {
                "event_id": 1,
                "type": "job_queued",
                "title": "Research request queued",
                "message": "Your research request has been accepted and is waiting for GPU capacity.",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            api_created_at = datetime.now(timezone.utc).isoformat()
            if progress_store is not None:
                progress_store[request_id] = {
                    "status": "queued",
                    "stage": "Queued for GPU capacity",
                    "events": [queued_event],
                    "last_event_id": 1,
                    "updated_at": api_created_at,
                    "api_job_created_at": api_created_at,
                }
            function_call = research_worker.spawn(request.question, request_id)
            job_id = str(function_call.object_id)
            initial_progress = {
                "request_id": request_id,
                "status": "queued",
                "stage": "Queued for GPU capacity",
            }
            if progress_store is not None:
                progress_store[job_id] = initial_progress
            return JSONResponse(
                status_code=202,
                content={
                    "job_id": job_id,
                    "status": "queued",
                    "stage": "Queued for GPU capacity",
                },
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not start the Modal research job ({type(exc).__name__}).",
            ) from exc

    @api.get("/v1/research/jobs/{job_id}")
    def get_research_job(job_id: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9._-]{3,128}", job_id):
            raise HTTPException(status_code=404, detail="Research job was not found.")

        progress = progress_for(job_id)

        def pending_response(status="running", stage=None, error=None):
            latest = progress_for(job_id)
            payload = {
                "job_id": job_id,
                "status": status,
                "stage": stage or latest.get("stage") or "Research is running on the GPU",
                "events": latest.get("events") or [],
                "last_event_id": latest.get("last_event_id", 0),
                "timings": latest.get("timings") or {},
                "worker_runtime": latest.get("worker_runtime") or {},
            }
            if error:
                payload["error"] = error
            return payload

        function_call = load_call(job_id)
        try:
            result = function_call.get(timeout=0)
        except modal.exception.FunctionTimeoutError:
            latest = progress_for(job_id)
            request_id = latest.get("request_id")
            if progress_store is not None and request_id:
                previous = dict(progress_store.get(request_id, {}) or {})
                updated_events = list(previous.get("events") or [])
                next_event_id = int(previous.get("last_event_id") or 0) + 1
                updated_events.append(
                    {
                        "event_id": next_event_id,
                        "type": "worker_timeout",
                        "title": "Research timed out",
                        "message": "The GPU research task exceeded its execution timeout.",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                progress_store[request_id] = {
                    **previous,
                    "status": "failed",
                    "stage": "Research timed out",
                    "error": "The GPU research task exceeded its execution timeout.",
                    "events": updated_events[-100:],
                    "last_event_id": next_event_id,
                }
            return pending_response(
                "failed",
                "Research timed out",
                "The GPU research task exceeded its execution timeout.",
            )
        except modal.exception.TimeoutError:
            latest = progress_for(job_id)
            progress_status = latest.get("status")
            if progress_status == "failed":
                return pending_response(
                    "failed",
                    latest.get("stage", "Research failed"),
                    latest.get("error", "The GPU research task failed."),
                )
            if progress_status == "completed":
                return pending_response(
                    "running",
                    "Finalising the completed research report",
                )
            return pending_response(
                progress_status if progress_status in {"queued", "running"} else "running"
            )
        except Exception as exc:
            latest = progress_for(job_id)
            progress_status = latest.get("status")
            if progress_status == "failed":
                return pending_response(
                    "failed",
                    latest.get("stage", "Research failed"),
                    latest.get("error") or f"Research execution failed ({type(exc).__name__}).",
                )
            if progress_status == "completed":
                return pending_response(
                    "running",
                    "Finalising the completed research report",
                )
            if progress_status in {"queued", "running"}:
                return pending_response(progress_status)
            raise HTTPException(
                status_code=503,
                detail="Modal temporarily could not check this research job. Please retry.",
            ) from exc

        try:
            report = ResearchReport.model_validate(result)
        except (ValidationError, TypeError) as exc:
            raise HTTPException(
                status_code=502,
                detail="The Modal worker returned a report that does not match ResearchReport.",
            ) from exc

        progress = progress_for(job_id)
        request_id = progress.get("request_id")
        completed_events = progress.get("events") or []
        if progress_store is not None and request_id:
            previous = dict(progress_store.get(request_id, {}) or {})
            completed_events = list(previous.get("events") or completed_events)
            if not any(item.get("type") == "worker_completed" for item in completed_events):
                next_event_id = int(previous.get("last_event_id") or 0) + 1
                completed_events.append(
                    {
                        "event_id": next_event_id,
                        "type": "worker_completed",
                        "title": "GPU research completed",
                        "message": "The research report is ready for delivery.",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
            progress_store[request_id] = {
                **previous,
                "status": "completed",
                "stage": "Research complete",
                "events": completed_events[-100:],
                "last_event_id": max(
                    int(previous.get("last_event_id") or 0),
                    max((int(item.get("event_id") or 0) for item in completed_events), default=0),
                ),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        return {
            "job_id": job_id,
            "status": "completed",
            "stage": "Research complete",
            "events": completed_events[-100:],
            "last_event_id": max((int(item.get("event_id") or 0) for item in completed_events), default=0),
            "timings": progress.get("timings") or {},
            "worker_runtime": progress.get("worker_runtime") or {},
            "report": report.model_dump(mode="json"),
        }

    @api.post("/v1/research")
    def research(request: ModalResearchRequest) -> JSONResponse:
        """Legacy synchronous endpoint retained for existing integrations."""
        request_id = request.request_id or str(uuid4())
        try:
            payload = research_worker.remote(request.question, request_id)
            report = ResearchReport.model_validate(payload)
            return JSONResponse(
                content=report.model_dump(mode="json"),
                headers={"X-Research-Run-ID": request_id},
            )
        except (RuntimeError, ValueError, ValidationError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Research workflow failed: {type(exc).__name__}.",
            ) from exc

    return api
