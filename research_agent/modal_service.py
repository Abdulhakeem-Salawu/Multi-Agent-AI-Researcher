from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from research_core.schemas import ResearchReport
from research_observability.metrics import track_research_run
from research_observability.tracing import flush_telemetry, observation


class ModalResearchRequest(BaseModel):
    question: str = Field(min_length=8, max_length=2000)
    request_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )


def create_modal_research_api(
    graph: object,
    *,
    model_id: str,
) -> FastAPI:
    """Create the HTTP surface served by Modal; the graph/model are container-scoped."""
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        flush_telemetry()

    api = FastAPI(
        title="Multi-Agent AI Researcher - Modal runtime",
        version="0.1.0",
        description="Private GPU-backed research execution API.",
        lifespan=lifespan,
    )

    @api.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "multi-agent-ai-researcher-modal",
            "model": model_id,
        }

    @api.post("/v1/research")
    def research(request: ModalResearchRequest) -> JSONResponse:
        request_id = request.request_id or str(uuid4())
        try:
            with track_research_run("modal_api"), observation(
                "research.run",
                metadata={
                    "research.entrypoint": "modal_api",
                    "research.run_id": request_id,
                    "research.model_id": model_id,
                },
            ) as span:
                result = graph.invoke(
                    {"question": request.question},
                    config={"configurable": {"thread_id": request_id}},
                )
                report = ResearchReport.model_validate(result["report"])
                if hasattr(span, "update"):
                    span.update(
                        output={
                            "source_count": len(report.sources),
                            "claim_count": len(report.claim_verifications),
                            "research_rounds": report.research_rounds,
                        }
                    )
            return JSONResponse(
                content=report.model_dump(mode="json"),
                headers={"X-Research-Run-ID": request_id},
            )
        except (RuntimeError, ValueError, ValidationError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - the caller receives a safe error class, not a traceback.
            raise HTTPException(
                status_code=502,
                detail=f"Research workflow failed: {type(exc).__name__}.",
            ) from exc

    return api
