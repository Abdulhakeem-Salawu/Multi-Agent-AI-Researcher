from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from research_agent.auth import require_authenticated_user

_auth_dependency = Depends(require_authenticated_user)
from research_agent.dependencies import ResearchSettings
from research_agent.graph import build_default_graph
from research_agent.modal_client import ModalResearchClient, ModalResearchError
from research_core.schemas import ResearchReport
from research_core.storage import build_run_store
from research_observability.metrics import prometheus_payload, track_research_run
from research_observability.tracing import flush_telemetry, observation

logger = logging.getLogger(__name__)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=8, max_length=2000)


def _merge_activity_events(existing: list[dict] | None, incoming: list[dict] | None) -> list[dict]:
    merged: dict[int, dict] = {}
    fallback_id = 0
    for event in [*(existing or []), *(incoming or [])]:
        if not isinstance(event, dict):
            continue
        fallback_id += 1
        try:
            event_id = int(event.get("event_id") or fallback_id)
        except (TypeError, ValueError):
            event_id = fallback_id
        merged[event_id] = {**event, "event_id": event_id}
    return [merged[key] for key in sorted(merged)[-100:]]


def create_app() -> FastAPI:
    load_dotenv()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        flush_telemetry()

    app = FastAPI(
        title="Multi-Agent AI Researcher",
        version="0.2.0",
        description="Evidence-grounded multi-agent research orchestrated with LangGraph.",
        lifespan=lifespan,
    )

    configured_origins = os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in configured_origins.split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        max_age=600,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "multi-agent-ai-researcher"}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        payload = prometheus_payload()
        if payload is None:
            raise HTTPException(
                status_code=503,
                detail='Prometheus metrics are not installed. Run: pip install -e ".[observability]"',
            )
        content, content_type = payload
        return Response(content=content, media_type=content_type)

    @app.post("/research")
    def research(request: ResearchRequest, user: dict | None = _auth_dependency):
        backend = os.getenv("RESEARCH_EXECUTION_BACKEND", "local").strip().lower()
        if backend not in {"local", "modal"}:
            raise HTTPException(
                status_code=500,
                detail="RESEARCH_EXECUTION_BACKEND must be either 'local' or 'modal'.",
            )

        if backend == "modal":
            job_id = str(uuid4())
            owner_uid = (user or {}).get("uid")
            try:
                settings = ResearchSettings.from_environment()
                store = build_run_store(settings.database_path)
                store.create_job(job_id, request.question, owner_uid=owner_uid)
                remote_job = ModalResearchClient.from_environment().start_research_job(
                    request.question,
                    request_id=job_id,
                )
                modal_call_id = remote_job["job_id"]
                stage = str(remote_job.get("stage") or "Queued for GPU capacity")
                initial_events = _merge_activity_events([], remote_job.get("events") or [])
                store.update_job(
                    job_id,
                    modal_call_id=modal_call_id,
                    status="queued",
                    stage=stage,
                    events=initial_events,
                )
                logger.info(
                    "Research job submitted to Modal",
                    extra={
                        "research_job_id": job_id,
                        "modal_call_id": modal_call_id,
                        "research_job_status": "queued",
                    },
                )
                return JSONResponse(
                    status_code=202,
                    content={
                        "job_id": job_id,
                        "status": "queued",
                        "stage": stage,
                        "events": initial_events,
                        "last_event_id": max(
                            (int(event.get("event_id") or 0) for event in initial_events),
                            default=0,
                        ),
                    },
                )
            except (RuntimeError, ValueError, ModalResearchError) as exc:
                try:
                    store.update_job(
                        job_id,
                        status="failed",
                        stage="Could not start research",
                        error=str(exc),
                    )
                except (UnboundLocalError, KeyError, RuntimeError):
                    pass
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                try:
                    store.update_job(
                        job_id,
                        status="failed",
                        stage="Could not start research",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                except (UnboundLocalError, KeyError, RuntimeError):
                    pass
                raise HTTPException(
                    status_code=503,
                    detail=f"Could not start the research job ({type(exc).__name__}).",
                ) from exc

        thread_id = str(uuid4())
        try:
            with track_research_run("api"), observation(
                "research.run",
                metadata={
                    "research.entrypoint": "api",
                    "research.execution_backend": backend,
                    "research.run_id": thread_id,
                },
            ) as span:
                graph = build_default_graph()
                result = graph.invoke(
                    {"question": request.question},
                    config={"configurable": {"thread_id": thread_id}},
                )
                report = result["report"]
                if user and report.get("run_id") is not None:
                    store = build_run_store(ResearchSettings.from_environment().database_path)
                    stored = store.get(report["run_id"])
                    if stored is not None:
                        report = stored

                if hasattr(span, "update"):
                    span.update(
                        output={
                            "run_id": report.get("run_id"),
                            "source_count": len(report.get("sources", [])),
                            "claim_count": len(report.get("claim_verifications", [])),
                            "research_rounds": report.get("research_rounds", 0),
                            "execution_backend": backend,
                        }
                    )
                return report
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Research workflow failed: {type(exc).__name__}: {exc}",
            ) from exc

    @app.get("/research/jobs/{job_id}")
    def get_research_job(job_id: str, user: dict | None = _auth_dependency) -> dict:
        settings = ResearchSettings.from_environment()
        store = build_run_store(settings.database_path)
        owner_uid = (user or {}).get("uid")
        job = store.get_job(job_id, owner_uid=owner_uid)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")

        status = job.get("status", "starting")
        if status == "completed":
            run_id = job.get("run_id")
            report = store.get(int(run_id), owner_uid=owner_uid) if run_id is not None else None
            if report is None:
                raise HTTPException(status_code=500, detail="The completed research report could not be loaded.")
            return {
                "job_id": job_id,
                "status": "completed",
                "stage": "Research complete",
                "events": job.get("events") or report.get("activity_events") or [],
                "report": report,
            }
        if status == "failed":
            return {
                "job_id": job_id,
                "status": "failed",
                "stage": job.get("stage") or "Research failed",
                "error": job.get("error") or "The research job failed.",
                "events": job.get("events") or [],
            }

        modal_call_id = job.get("modal_call_id")
        if not modal_call_id:
            return {
                "job_id": job_id,
                "status": status,
                "stage": job.get("stage") or "Submitting research request",
                "events": job.get("events") or [],
            }

        try:
            remote_job = ModalResearchClient.from_environment().get_research_job(str(modal_call_id))
        except ModalResearchError as exc:
            # A transient status-check failure must not mark a healthy GPU run as failed.
            logger.warning(
                "Modal research status check failed",
                extra={
                    "research_job_id": job_id,
                    "modal_call_id": str(modal_call_id),
                    "research_error_type": type(exc).__name__,
                    "research_error": str(exc),
                },
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        remote_status = remote_job["status"]
        stage = str(remote_job.get("stage") or "Research is running on the GPU")
        logger.info(
            "Modal research job status received",
            extra={
                "research_job_id": job_id,
                "modal_call_id": str(modal_call_id),
                "research_job_status": remote_status,
                "research_stage": stage,
            },
        )
        events = _merge_activity_events(job.get("events") or [], remote_job.get("events") or [])
        if remote_status in {"queued", "running"}:
            if (
                remote_status != status
                or stage != job.get("stage")
                or events != (job.get("events") or [])
            ):
                store.update_job(
                    job_id,
                    status=remote_status,
                    stage=stage,
                    events=events,
                )
            return {
                "job_id": job_id,
                "status": remote_status,
                "stage": stage,
                "events": events,
                "last_event_id": max((int(event.get("event_id") or 0) for event in events), default=0),
                "timings": remote_job.get("timings") or {},
                "worker_runtime": remote_job.get("worker_runtime") or {},
            }

        if remote_status == "failed":
            error = str(remote_job.get("error") or "The Modal research job failed.")
            logger.error(
                "Modal research worker reported a terminal failure",
                extra={
                    "research_job_id": job_id,
                    "modal_call_id": str(modal_call_id),
                    "research_job_status": "failed",
                    "research_error": error,
                },
            )
            store.update_job(job_id, status="failed", stage=stage, error=error, events=events)
            return {
                "job_id": job_id,
                "status": "failed",
                "stage": stage,
                "error": error,
                "events": events,
            }

        try:
            report_model = ResearchReport.model_validate(remote_job.get("report"))
            run_id = store.save(
                report_model,
                owner_uid=owner_uid,
                activity_events=events,
            )
            logger.info(
                "Research report persisted to storage",
                extra={
                    "research_job_id": job_id,
                    "research_run_id": run_id,
                    "research_source_count": len(report_model.sources),
                    "research_claim_count": len(report_model.claim_verifications),
                },
            )
            store.update_job(
                job_id,
                status="completed",
                stage="Research complete",
                run_id=run_id,
                error=None,
                events=events,
            )
            report = report_model.model_dump(mode="json")
            report["run_id"] = run_id
            report["activity_events"] = events
            return {
                "job_id": job_id,
                "status": "completed",
                "stage": "Research complete",
                "events": events,
                "timings": remote_job.get("timings") or {},
                "worker_runtime": remote_job.get("worker_runtime") or {},
                "report": report,
            }
        except (RuntimeError, ValueError) as exc:
            logger.exception(
                "Completed research report could not be persisted",
                extra={"research_job_id": job_id, "modal_call_id": str(modal_call_id)},
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception(
                "Completed research report could not be persisted",
                extra={"research_job_id": job_id, "modal_call_id": str(modal_call_id)},
            )
            raise HTTPException(
                status_code=502,
                detail=f"Could not persist the completed research report ({type(exc).__name__}).",
            ) from exc

    @app.get("/runs")
    def list_runs(
        limit: int = 50,
        user: dict | None = _auth_dependency,
    ) -> dict:
        settings = ResearchSettings.from_environment()
        store = build_run_store(settings.database_path)
        owner_uid = (user or {}).get("uid")
        items = store.list_runs(owner_uid=owner_uid, limit=max(1, min(limit, 100)))
        return {"items": items}

    @app.get("/runs/{run_id}")
    def get_run(run_id: int, user: dict | None = _auth_dependency) -> dict:
        settings = ResearchSettings.from_environment()
        report = build_run_store(settings.database_path).get(run_id, owner_uid=(user or {}).get("uid"))
        if report is None:
            raise HTTPException(status_code=404, detail="Research run not found.")
        return report

    return app


app = create_app()
