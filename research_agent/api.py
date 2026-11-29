from __future__ import annotations

import os
from contextlib import asynccontextmanager
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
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


class ResearchRequest(BaseModel):
    question: str = Field(min_length=8, max_length=2000)


def create_app() -> FastAPI:
    load_dotenv()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        flush_telemetry()

    app = FastAPI(
        title="Multi-Agent AI Researcher",
        version="0.1.0",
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
    def research(request: ResearchRequest, user: dict | None = _auth_dependency) -> dict:
        thread_id = str(uuid4())
        backend = os.getenv("RESEARCH_EXECUTION_BACKEND", "local").strip().lower()
        if backend not in {"local", "modal"}:
            raise HTTPException(
                status_code=500,
                detail="RESEARCH_EXECUTION_BACKEND must be either 'local' or 'modal'.",
            )

        try:
            with track_research_run("api"), observation(
                "research.run",
                metadata={
                    "research.entrypoint": "api",
                    "research.execution_backend": backend,
                    "research.run_id": thread_id,
                },
            ) as span:
                if backend == "modal":
                    remote_report = ModalResearchClient.from_environment().run_research(
                        request.question,
                        request_id=thread_id,
                    )
                    report_model = ResearchReport.model_validate(remote_report)
                    settings = ResearchSettings.from_environment()
                    report = report_model.model_dump(mode="json")
                    report["run_id"] = build_run_store(settings.database_path).save(report_model, owner_uid=(user or {}).get("uid"))
                else:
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
        except (RuntimeError, ValueError, ModalResearchError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Research workflow failed: {type(exc).__name__}: {exc}",
            ) from exc

    @app.get("/runs/{run_id}")
    def get_run(run_id: int, user: dict | None = Depends(require_authenticated_user)) -> dict:
        settings = ResearchSettings.from_environment()
        report = build_run_store(settings.database_path).get(run_id, owner_uid=(user or {}).get("uid"))
        if report is None:
            raise HTTPException(status_code=404, detail="Research run not found.")
        return report

    return app


app = create_app()
