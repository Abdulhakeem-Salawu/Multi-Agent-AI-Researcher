from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import modal
from dotenv import load_dotenv

from research_agent.activity import graph_activity_events
from research_agent.dependencies import build_default_dependencies
from research_agent.graph import build_research_graph
from research_agent.modal_service import create_modal_research_api
from research_core.llm import TransformersQwen3ChatModel
from research_core.retrieval import (
    SentenceTransformerCrossEncoder,
    SentenceTransformerSemanticScorer,
)
from research_core.schemas import ResearchReport
from research_observability.metrics import track_research_run
from research_observability.tracing import flush_telemetry, observation

load_dotenv()
logger = logging.getLogger(__name__)

APP_NAME = "multi-agent-ai-researcher"
DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
HF_CACHE_VOLUME_NAME = "multi-agent-ai-research-qwen-cache"
PROGRESS_STORE_NAME = "multi-agent-ai-research-progress"

_STAGE_LABELS = {
    "intake": "Validating the research question",
    "planner": "Planning research directions",
    "researcher": "Searching and collecting source evidence",
    "rank_evidence": "Ranking and selecting the strongest evidence",
    "writer": "Synthesising the research findings",
    "claim_audit": "Auditing citations in the draft",
    "claim_extraction": "Extracting verifiable claims",
    "claim_verifier": "Verifying claims against source evidence",
    "verification_aggregate": "Consolidating claim-verification results",
    "gap_planner": "Planning targeted follow-up research",
    "report_reviewer": "Reviewing report quality and completeness",
    "finalize": "Finalising the research report",
}


def _secret_values() -> dict[str, str | None]:
    keys = (
        "TAVILY_KEY",
        "TAVILY_API_KEY",
        "HF_TOKEN",
        "MODAL_RESEARCH_MODEL_ID",
        "MODAL_RESEARCH_MODEL_REVISION",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PROMPT_MANAGEMENT_ENABLED",
        "LANGFUSE_PROMPT_LABEL",
        "LANGFUSE_TRACE_CONTENT",
        "OTEL_SERVICE_NAME",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "REQUEST_TIMEOUT_SECONDS",
        "MAX_RESEARCH_QUERIES",
        "MAX_RESULTS_PER_QUERY",
        "MAX_EVIDENCE_SOURCES",
        "MAX_RESEARCH_ROUNDS",
        "RETRIEVAL_MODE",
        "RETRIEVAL_RERANKER_ENABLED",
        "RETRIEVAL_SEMANTIC_MODEL",
        "RETRIEVAL_RERANKER_MODEL",
    )
    return {
        key: value.strip().replace("\r", "").replace("\n", "")
        for key in keys
        if (value := os.getenv(key)) is not None and value.strip()
    }


app = modal.App(APP_NAME)
runtime_secret = modal.Secret.from_dict(_secret_values())
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "modal>=1.6.4,<2.0.0",
        "langgraph>=1.2.24,<2.0.0",
        "fastapi>=0.115,<1.0",
        "httpx>=0.27",
        "pydantic>=2.8",
        "python-dotenv>=1.0",
        "prometheus-client>=0.21",
        "opentelemetry-api>=1.27",
        "opentelemetry-sdk>=1.27",
        "opentelemetry-exporter-otlp-proto-http>=1.27",
        "langfuse>=5.0,<6",
        "torch>=2.6",
        "transformers>=4.51,<6.0",
        "accelerate>=1.0",
        "safetensors>=0.4",
        "sentence-transformers>=3.0,<6.0",
    )
    .add_local_python_source(
        "research_agent",
        "research_core",
        "research_observability",
    )
)

_cached_graph = None


def _record_progress(
    progress_store,
    request_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    new_events: list[dict] | None = None,
) -> dict:
    """Append bounded, user-facing events while preserving the worker's current state."""
    current = dict(progress_store.get(request_id, {}) or {})
    events = list(current.get("events") or [])
    last_id = int(current.get("last_event_id") or 0)
    for event in new_events or []:
        last_id += 1
        events.append({**event, "event_id": last_id})
    current["events"] = events[-60:]
    current["last_event_id"] = last_id
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    if status is not None:
        current["status"] = status
    if stage is not None:
        current["stage"] = stage
    progress_store[request_id] = current
    return current


def _get_research_graph():
    global _cached_graph
    if _cached_graph is None:
        model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
        model_revision = os.getenv("MODAL_RESEARCH_MODEL_REVISION", "main")
        chat_model = TransformersQwen3ChatModel(
            model_id=model_id,
            revision=model_revision,
            hf_token=os.getenv("HF_TOKEN"),
            max_new_tokens=4096,
            max_input_tokens=24576,
            enable_thinking=False,
        )
        dependencies = build_default_dependencies(
            llm=chat_model,
            llm_model=model_id,
            store_results=False,
        )
        semantic_scorer = None
        reranker = None
        # These compact retrieval models rerank the web-search candidate set;
        # they do not replace the main Qwen reasoning model.
        if dependencies.reranker_enabled:
            try:
                semantic_scorer = SentenceTransformerSemanticScorer(
                    dependencies.semantic_model_name,
                    device="cuda",
                )
                reranker = SentenceTransformerCrossEncoder(
                    dependencies.reranker_model_name,
                    device="cuda",
                    batch_size=16,
                )
            except Exception:
                logger.exception(
                    "Semantic retrieval models could not be loaded; "
                    "falling back to lexical/provider ranking."
                )
                semantic_scorer = None
                reranker = None
        dependencies.semantic_scorer = semantic_scorer
        dependencies.reranker = reranker
        # Commit newly downloaded Qwen and retrieval weights for later containers.
        hf_cache.commit()
        _cached_graph = build_research_graph(dependencies)
    return _cached_graph


@app.function(
    image=base_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=2,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[runtime_secret],
)
def run_research_task(question: str, request_id: str) -> dict:
    """Execute one research run as an independently managed Modal FunctionCall."""
    progress_store = modal.Dict.from_name(PROGRESS_STORE_NAME, create_if_missing=True)
    report_payload = None
    try:
        _record_progress(
            progress_store,
            request_id,
            status="running",
            stage="Initialising the research workflow",
            new_events=[
                {
                    "type": "worker_started",
                    "title": "Research worker started",
                    "message": "The GPU worker has started preparing the research workflow.",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
        )
        graph = _get_research_graph()
        with track_research_run("modal_worker"), observation(
            "research.run",
            metadata={
                "research.entrypoint": "modal_worker",
                "research.run_id": request_id,
                "research.model_id": os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID),
            },
        ) as span:
            for update in graph.stream(
                {"question": question},
                config={"configurable": {"thread_id": request_id}},
                stream_mode="updates",
            ):
                for node_name, node_update in update.items():
                    stage = _STAGE_LABELS.get(node_name, f"Running {node_name}")
                    activity = graph_activity_events(node_name, node_update)
                    if not activity:
                        activity = [
                            {
                                "type": "stage_update",
                                "title": stage,
                                "message": stage + ".",
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            }
                        ]
                    _record_progress(
                        progress_store,
                        request_id,
                        status="running",
                        stage=stage,
                        new_events=activity,
                    )
                    if node_name == "finalize" and isinstance(node_update, dict):
                        report_payload = node_update.get("report")

            if report_payload is None:
                raise RuntimeError("The LangGraph workflow completed without producing a report.")

            report = ResearchReport.model_validate(report_payload)
            if hasattr(span, "update"):
                span.update(
                    output={
                        "source_count": len(report.sources),
                        "claim_count": len(report.claim_verifications),
                        "research_rounds": report.research_rounds,
                    }
                )
        final_report = report.model_dump(mode="json")
        _record_progress(
            progress_store,
            request_id,
            status="completed",
            stage="Research complete",
            new_events=[
                {
                    "type": "worker_completed",
                    "title": "GPU research completed",
                    "message": (
                        f"Completed the report with {len(report.sources)} sources and "
                        f"{len(report.claim_verifications)} claim-verification records."
                    ),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
        )
        return final_report
    except Exception as exc:
        _record_progress(
            progress_store,
            request_id,
            status="failed",
            stage="Research failed",
            new_events=[
                {
                    "type": "worker_failed",
                    "title": "Research worker failed",
                    "message": f"The GPU worker stopped with {type(exc).__name__}.",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
        )
        raise
    finally:
        flush_telemetry()


@app.function(
    image=base_image,
    timeout=1200,
    max_containers=3,
)
@modal.asgi_app(requires_proxy_auth=True)
def research_api():
    """Serve authenticated, lightweight job endpoints; GPU work runs in run_research_task."""
    progress_store = modal.Dict.from_name(PROGRESS_STORE_NAME, create_if_missing=True)
    model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
    return create_modal_research_api(
        run_research_task,
        model_id=model_id,
        progress_store=progress_store,
    )
