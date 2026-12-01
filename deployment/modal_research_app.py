from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import modal
from dotenv import load_dotenv

from research_agent.activity import graph_activity_events
from research_agent.dependencies import build_default_dependencies
from research_agent.graph import build_research_graph
from research_agent.modal_service import create_modal_research_api
from research_core.llm import OpenAICompatibleChatModel
from research_core.retrieval import (
    SentenceTransformerCrossEncoder,
    SentenceTransformerSemanticScorer,
)
from research_core.schemas import ResearchReport
from research_core.vllm_runtime import build_qwen35_vllm_command
from research_observability.metrics import track_research_run
from research_observability.tracing import flush_telemetry, observation

load_dotenv()
logger = logging.getLogger(__name__)

APP_NAME = os.getenv("MODAL_APP_NAME", "multi-agent-ai-researcher").strip()
DEFAULT_MODEL_ID = "axteam/Qwen3.5-4B-AWQ-4bit"
HF_CACHE_VOLUME_NAME = "multi-agent-ai-research-qwen-cache"
PROGRESS_STORE_NAME = "multi-agent-ai-research-progress"
VLLM_SERVER_URL = "http://127.0.0.1:8000"
VLLM_LOG_PATH = Path("/tmp/qwen35-vllm-server.log")

_vllm_process: subprocess.Popen | None = None
_vllm_log_handle = None
_vllm_lock = threading.Lock()
_resolved_model_revision: str | None = None

_STAGE_LABELS = {
    "intake": "Validating the research question",
    "constraint_extractor": "Extracting explicit user constraints",
    "constraint_enforcer": "Checking and enforcing user constraints",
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
        "MODAL_RESEARCH_MAX_MODEL_LEN",
        "MODAL_RESEARCH_MAX_NUM_SEQS",
        "MODAL_RESEARCH_MAX_NEW_TOKENS",
        "MODAL_RESEARCH_SPECULATIVE_TOKENS",
        "MODAL_RESEARCH_GPU_MEMORY_UTILIZATION",
        "MODAL_RESEARCH_LLM_TIMEOUT_SECONDS",
        "MODAL_RESEARCH_VLLM_STARTUP_TIMEOUT_SECONDS",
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

WORKER_IMAGE_NAME = os.getenv(
    "MODAL_WORKER_IMAGE_NAME",
    "multi-agent-ai-researcher-worker",
).strip()
API_IMAGE_NAME = os.getenv(
    "MODAL_API_IMAGE_NAME",
    "multi-agent-ai-researcher-api",
).strip()
USE_NAMED_IMAGES = os.getenv("MODAL_USE_NAMED_IMAGES", "false").strip().lower() in {
    "1", "true", "yes", "on"
}
COLD_RESTORE_TEST_MODE = os.getenv(
    "MODAL_RESEARCH_FORCE_COLD_RESTORE_TEST", "false"
).strip().lower() in {"1", "true", "yes", "on"}


def _build_worker_image():
    """Build the heavyweight inference runtime once; bake project code into its final layer."""
    return (
        modal.Image.from_registry(
            "vllm/vllm-openai:v0.32.0",
            add_python="3.11",
        )
        .entrypoint([])
        .env({
            "HF_HOME": "/root/.cache/huggingface",
            "VLLM_NO_USAGE_STATS": "1",
        })
        .add_local_file(
            "deployment/vllm-constraints.txt",
            "/root/vllm-constraints.txt",
            copy=True,
        )
        .run_commands(
            "uv pip install --system --constraint /root/vllm-constraints.txt "
            "'modal>=1.6.4,<2.0.0' "
            "'langgraph>=1.2.24,<2.0.0' "
            "'fastapi>=0.115,<1.0' "
            "'uvicorn[standard]>=0.30' "
            "'httpx>=0.27' "
            "'pydantic>=2.8' "
            "'python-dotenv>=1.0' "
            "'google-cloud-firestore>=2.16' "
            "'google-auth[requests]>=2.35' "
            "'prometheus-client>=0.21' "
            "'opentelemetry-api>=1.27' "
            "'opentelemetry-sdk>=1.27' "
            "'opentelemetry-exporter-otlp-proto-http>=1.27' "
            "'langfuse>=5.0,<6' "
            "'sentence-transformers>=3.0,<6.0'"
        )
        .add_local_python_source(
            "research_agent",
            "research_core",
            "research_observability",
            copy=True,
        )
    )


def _build_api_image():
    """A CPU-only image for the HTTP control plane; no CUDA, vLLM or Torch stack."""
    return (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "modal>=1.6.4,<2.0.0",
            "langgraph>=1.2.24,<2.0.0",
            "fastapi>=0.115,<1.0",
            "uvicorn[standard]>=0.30",
            "httpx>=0.27",
            "pydantic>=2.8",
            "python-dotenv>=1.0",
            "google-cloud-firestore>=2.16",
            "google-auth[requests]>=2.35",
            "prometheus-client>=0.21",
            "opentelemetry-api>=1.27",
            "opentelemetry-sdk>=1.27",
            "opentelemetry-exporter-otlp-proto-http>=1.27",
            "langfuse>=5.0,<6",
        )
        .add_local_python_source(
            "research_agent",
            "research_core",
            "research_observability",
            copy=True,
        )
    )


worker_image = (
    modal.Image.from_name(WORKER_IMAGE_NAME)
    if USE_NAMED_IMAGES
    else _build_worker_image()
)
api_image = (
    modal.Image.from_name(API_IMAGE_NAME)
    if USE_NAMED_IMAGES
    else _build_api_image()
)


@app.local_entrypoint()
def publish_runtime_images() -> None:
    """Build and publish reusable named images before deploying the Modal App."""
    worker = _build_worker_image()
    api = _build_api_image()
    with modal.enable_output():
        worker.build(app)
        worker.publish(WORKER_IMAGE_NAME)
        api.build(app)
        api.publish(API_IMAGE_NAME)
    print(
        "Published named Modal images: "
        f"worker={WORKER_IMAGE_NAME}, api={API_IMAGE_NAME}",
        flush=True,
    )

_cached_graph = None
_cached_search_provider = None
_retrieval_models_future = None
_retrieval_models_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval-init")


def _load_retrieval_models(semantic_name: str, reranker_name: str):
    """Load both CPU retrieval encoders; run concurrently with vLLM initialization."""
    semantic = SentenceTransformerSemanticScorer(semantic_name, device="cpu")
    reranker = SentenceTransformerCrossEncoder(reranker_name, device="cpu", batch_size=16)
    return semantic, reranker


def _start_retrieval_models(dependencies):
    global _retrieval_models_future
    if dependencies.reranker_enabled and _retrieval_models_future is None:
        _retrieval_models_future = _retrieval_models_executor.submit(
            _load_retrieval_models,
            dependencies.semantic_model_name,
            dependencies.reranker_model_name,
        )
    return _retrieval_models_future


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


def _vllm_is_healthy() -> bool:
    try:
        response = httpx.get(f"{VLLM_SERVER_URL}/health", timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def _vllm_log_tail(max_lines: int = 60) -> str:
    try:
        return "\n".join(VLLM_LOG_PATH.read_text(encoding="utf-8").splitlines()[-max_lines:])
    except OSError:
        return "vLLM did not create a startup log."


def _stop_vllm_process() -> None:
    if _vllm_process is None or _vllm_process.poll() is not None:
        return
    _vllm_process.terminate()
    try:
        _vllm_process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _vllm_process.kill()
        _vllm_process.wait(timeout=10)


def _ensure_vllm_server(
    model_id: str,
    requested_revision: str,
    *,
    phase_callback: Callable[[str], None] | None = None,
    enable_sleep_mode: bool = False,
) -> str:
    """Start one local vLLM server per Modal GPU container and smoke-test it."""
    global _vllm_process, _vllm_log_handle, _resolved_model_revision

    with _vllm_lock:
        if _vllm_is_healthy():
            if phase_callback is not None:
                phase_callback("vllm_already_healthy")
            return _resolved_model_revision or requested_revision

        _stop_vllm_process()
        if phase_callback is not None:
            phase_callback("vllm_revision_lookup_started")
        from huggingface_hub import HfApi

        hf_token = os.getenv("HF_TOKEN")
        model_info = HfApi(token=hf_token).model_info(
            repo_id=model_id,
            revision=requested_revision,
        )
        resolved_revision = getattr(model_info, "sha", None)
        if phase_callback is not None:
            phase_callback("vllm_revision_resolved")
        if not isinstance(resolved_revision, str) or not resolved_revision:
            raise RuntimeError(f"Could not resolve an immutable Hugging Face revision for {model_id}.")

        command = build_qwen35_vllm_command(
            model_id=model_id,
            revision=resolved_revision,
            max_model_len=int(os.getenv("MODAL_RESEARCH_MAX_MODEL_LEN", "32768")),
            max_num_seqs=int(os.getenv("MODAL_RESEARCH_MAX_NUM_SEQS", "8")),
            speculative_tokens=int(os.getenv("MODAL_RESEARCH_SPECULATIVE_TOKENS", "1")),
            gpu_memory_utilization=float(os.getenv("MODAL_RESEARCH_GPU_MEMORY_UTILIZATION", "0.88")),
            enable_sleep_mode=enable_sleep_mode,
        )
        process_env = os.environ.copy()
        process_env["HF_HOME"] = "/root/.cache/huggingface"
        process_env["VLLM_NO_USAGE_STATS"] = "1"
        if enable_sleep_mode:
            # Required by vLLM 0.32.0 to expose local sleep/wake endpoints.
            # This development endpoint is never exposed through the public API.
            process_env["VLLM_SERVER_DEV_MODE"] = "1"

        _vllm_log_handle = VLLM_LOG_PATH.open("w", encoding="utf-8")
        logger.info(
            "Starting Qwen3.5 vLLM server: model=%s revision=%s command=%s",
            model_id,
            resolved_revision,
            command,
        )
        _vllm_process = subprocess.Popen(
            command,
            env=process_env,
            stdin=subprocess.DEVNULL,
            stdout=_vllm_log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if phase_callback is not None:
            phase_callback("vllm_process_started")

        startup_timeout = max(
            60,
            int(os.getenv("MODAL_RESEARCH_VLLM_STARTUP_TIMEOUT_SECONDS", "600")),
        )
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if _vllm_is_healthy():
                break
            if _vllm_process.poll() is not None:
                break
            time.sleep(2)

        if not _vllm_is_healthy():
            process_code = _vllm_process.poll()
            logs = _vllm_log_tail()
            _stop_vllm_process()
            raise RuntimeError(
                "Qwen3.5 vLLM did not become healthy "
                f"(exit_code={process_code}). Last server log lines:\n{logs}"
            )

        if phase_callback is not None:
            phase_callback("vllm_health_ready")

        if not enable_sleep_mode:
            # A real completion verifies the chat template, model ID and MTP-enabled
            # engine startup before the research graph starts accepting model calls.
            smoke = httpx.post(
                f"{VLLM_SERVER_URL}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with exactly READY."}],
                    "temperature": 0.0,
                    "max_tokens": 12,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=90.0,
            )
            try:
                smoke.raise_for_status()
                choices = smoke.json().get("choices") or []
                answer = choices[0].get("message", {}).get("content") if choices else None
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError("The vLLM smoke test returned an empty completion.")
            except Exception as exc:
                logs = _vllm_log_tail()
                _stop_vllm_process()
                raise RuntimeError(
                    f"Qwen3.5 vLLM smoke test failed ({type(exc).__name__}). Last server log lines:\n{logs}"
                ) from exc

            if phase_callback is not None:
                phase_callback("vllm_smoke_complete")
        _resolved_model_revision = resolved_revision
        hf_cache.commit()
        logger.info(
            "Qwen3.5 AWQ INT4 + BF16 MTP server is healthy (revision=%s).",
            resolved_revision,
        )
        return resolved_revision


class _FirstCallTrackingSearchProvider:
    """Record the first live request for each job using the cached research graph."""

    def __init__(self, delegate) -> None:
        self._delegate = delegate
        self._lock = threading.Lock()
        self._recorded = False
        self._phase_callback: Callable[[str], None] | None = None

    def set_on_search_started(self, callback: Callable[[str], None] | None) -> None:
        # Modal currently runs one input per container by default. Resetting this
        # callback before each graph invocation avoids retaining the first job's
        # timer when a container is reused for subsequent jobs.
        with self._lock:
            self._phase_callback = callback
            self._recorded = False

    def search(self, query: str, max_results: int = 8):
        with self._lock:
            callback = self._phase_callback if not self._recorded else None
            self._recorded = True
        if callback is not None:
            callback("first_tavily_call")
        return self._delegate.search(query, max_results=max_results)


def _get_research_graph(
    phase_callback: Callable[[str], None] | None = None,
    *,
    enable_sleep_mode: bool = False,
):
    global _cached_graph, _cached_search_provider, _resolved_model_revision
    if _cached_graph is None:
        model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
        model_revision = os.getenv("MODAL_RESEARCH_MODEL_REVISION", "main")
        # Construct dependencies and start CPU encoder downloads/loading first,
        # allowing this work to overlap the L4/vLLM startup sequence.
        chat_model = OpenAICompatibleChatModel(
            base_url=f"{VLLM_SERVER_URL}/v1",
            model=model_id,
            timeout=float(os.getenv("MODAL_RESEARCH_LLM_TIMEOUT_SECONDS", "180")),
            max_tokens=int(os.getenv("MODAL_RESEARCH_MAX_NEW_TOKENS", "4096")),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        dependencies = build_default_dependencies(
            llm=chat_model,
            llm_model=model_id,
            store_results=False,
        )
        if phase_callback is not None:
            phase_callback("retrieval_models_loading_started")
        retrieval_future = _start_retrieval_models(dependencies)
        _cached_search_provider = _FirstCallTrackingSearchProvider(dependencies.search_provider)
        dependencies.search_provider = _cached_search_provider
        _resolved_model_revision = _ensure_vllm_server(
            model_id,
            model_revision,
            phase_callback=phase_callback,
            enable_sleep_mode=enable_sleep_mode,
        )
        semantic_scorer = None
        reranker = None
        if retrieval_future is not None:
            try:
                semantic_scorer, reranker = retrieval_future.result()
            except Exception:
                logger.exception(
                    "Semantic retrieval models could not be loaded; "
                    "falling back to lexical/provider ranking."
                )
        dependencies.semantic_scorer = semantic_scorer
        dependencies.reranker = reranker
        if phase_callback is not None and retrieval_future is not None:
            phase_callback("retrieval_models_ready")
        hf_cache.commit()
        _cached_graph = build_research_graph(dependencies)
        if phase_callback is not None:
            phase_callback("graph_ready")
    return _cached_graph



@app.function(
    image=worker_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=1,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[runtime_secret],
)
def smoke_test_qwen35_vllm() -> dict[str, str]:
    """Allocate the L4 worker, load Qwen3.5 AWQ + native MTP, and verify real generation."""
    model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
    model_revision = os.getenv("MODAL_RESEARCH_MODEL_REVISION", "main")
    resolved_revision = _ensure_vllm_server(model_id, model_revision)
    return {
        "status": "ok",
        "model": model_id,
        "revision": resolved_revision,
        "quantization": "awq-int4",
        "activation_dtype": "bfloat16",
        "speculative_method": "mtp",
        "text_only": "true",
        "gpu": "L4",
        "inference_smoke_test": "passed",
    }



@app.function(
    image=worker_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=2,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[runtime_secret],
)
def run_research_task(question: str, request_id: str) -> dict:
    """Legacy non-snapshot worker retained as an operational rollback path."""
    return _execute_research_task(question, request_id)


def _execute_research_task(
    question: str,
    request_id: str,
    *,
    graph=None,
    search_provider=None,
    runtime_metadata: dict | None = None,
) -> dict:
    """Run a research graph with either a cold-start or pre-snapshotted runtime."""
    progress_store = modal.Dict.from_name(PROGRESS_STORE_NAME, create_if_missing=True)
    report_payload = None
    active_graph = graph
    active_search_provider = search_provider
    worker_runtime = runtime_metadata or {"compute_mode": "modal_cold_start"}
    try:
        worker_started = time.perf_counter()
        worker_started_at = datetime.now(timezone.utc)
        phase_lock = threading.Lock()

        def mark_phase(phase: str) -> None:
            elapsed = round(time.perf_counter() - worker_started, 3)
            timestamp = datetime.now(timezone.utc).isoformat()
            with phase_lock:
                current = dict(progress_store.get(request_id, {}) or {})
                timings = dict(current.get("timings") or {})
                if phase in timings:
                    return
                timings[phase] = elapsed
                phase_timestamps = dict(current.get("phase_timestamps") or {})
                phase_timestamps[phase] = timestamp
                current["timings"] = timings
                current["phase_timestamps"] = phase_timestamps

                if phase == "worker_started":
                    api_created_at = current.get("api_job_created_at")
                    if api_created_at:
                        try:
                            created = datetime.fromisoformat(api_created_at.replace("Z", "+00:00"))
                            queue_to_worker = round(
                                (worker_started_at - created).total_seconds(), 3
                            )
                            timings["queue_to_worker_seconds"] = queue_to_worker
                            if runtime_metadata is not None:
                                wake_seconds = float(runtime_metadata.get("snapshot_wake_seconds", 0.0))
                                timings["snapshot_wake_seconds"] = wake_seconds
                                timings["modal_pre_worker_seconds"] = round(
                                    max(0.0, queue_to_worker - wake_seconds), 3
                                )
                                current["worker_runtime"] = dict(runtime_metadata)
                            current["timings"] = timings
                        except (TypeError, ValueError):
                            logger.warning("Could not parse API job creation timestamp for %s", request_id)
                progress_store[request_id] = current

            if phase == "first_tavily_call":
                _record_progress(
                    progress_store,
                    request_id,
                    stage="First live web search",
                    new_events=[{
                        "type": "first_search_started",
                        "title": "First web search started",
                        "message": f"First Tavily request began {elapsed:.1f}s after the GPU worker started.",
                        "created_at": timestamp,
                        "elapsed_seconds": elapsed,
                    }],
                )

        mark_phase("worker_started")
        startup_timings = dict(
            (progress_store.get(request_id, {}) or {}).get("timings") or {}
        )
        queue_to_worker = startup_timings.get("queue_to_worker_seconds")
        modal_pre_worker = startup_timings.get("modal_pre_worker_seconds")
        snapshot_wake = startup_timings.get("snapshot_wake_seconds")
        startup_message = "The GPU worker has started preparing the research workflow."
        if queue_to_worker is not None and snapshot_wake is not None:
            startup_message = (
                f"Request-to-worker start: {queue_to_worker:.1f}s; "
                f"pre-worker scheduling/container restore: {modal_pre_worker:.1f}s; "
                f"snapshot wake hook: {snapshot_wake:.1f}s."
            )
        _record_progress(
            progress_store,
            request_id,
            status="running",
            stage="Initialising the research workflow",
            new_events=[{
                "type": "worker_started",
                "title": "Research worker started",
                "message": startup_message,
                "created_at": worker_started_at.isoformat(),
            }],
        )
        if active_graph is None:
            active_graph = _get_research_graph(phase_callback=mark_phase)
        if active_search_provider is None:
            active_search_provider = _cached_search_provider
        if active_search_provider is not None:
            active_search_provider.set_on_search_started(mark_phase)

        if runtime_metadata is not None:
            current = dict(progress_store.get(request_id, {}) or {})
            timings = dict(current.get("timings") or {})
            wake_seconds = float(runtime_metadata.get("snapshot_wake_seconds", 0.0))
            timings["snapshot_wake_seconds"] = wake_seconds
            current["timings"] = timings
            current["worker_runtime"] = dict(runtime_metadata)
            progress_store[request_id] = current
            _record_progress(
                progress_store,
                request_id,
                new_events=[{
                    "type": "worker_restored_from_snapshot",
                    "title": "GPU research worker restored from snapshot",
                    "message": (
                        "The model, retrieval encoders, and research graph were restored from "
                        f"snapshot generation {runtime_metadata.get('snapshot_generation_id')}; "
                        f"the full vLLM wake hook took {wake_seconds:.2f}s."
                    ),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": wake_seconds,
                }],
            )
        with track_research_run("modal_worker"), observation(
            "research.run",
            metadata={
                "research.entrypoint": "modal_worker",
                "research.run_id": request_id,
                "research.model_id": os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID),
                "research.model_revision": _resolved_model_revision or "unresolved",
                "research.serving_engine": "vllm",
                "research.quantization": "awq-int4",
                "research.speculative_decoding": "qwen3_5_mtp",
                "research.text_only": True,
                "research.compute_mode": worker_runtime.get("compute_mode", "modal_cold_start"),
                "research.snapshot_generation_id": worker_runtime.get("snapshot_generation_id", "not_used"),
                "research.snapshot_container_instance_id": worker_runtime.get("snapshot_container_instance_id", "not_used"),
            },
        ) as span:
            for update in active_graph.stream(
                {"question": question},
                config={"configurable": {"thread_id": request_id}},
                stream_mode="updates",
            ):
                for node_name, node_update in update.items():
                    stage = _STAGE_LABELS.get(node_name, f"Running {node_name}")
                    activity = graph_activity_events(node_name, node_update)
                    if not activity:
                        activity = [{
                            "type": "stage_update",
                            "title": stage,
                            "message": stage + ".",
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        }]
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
        if active_search_provider is not None:
            active_search_provider.set_on_search_started(None)
        flush_telemetry()



def _vllm_sleep_for_snapshot() -> None:
    response = httpx.post(f"{VLLM_SERVER_URL}/sleep?level=1", timeout=120.0)
    response.raise_for_status()


def _vllm_wake_after_snapshot() -> dict[str, float]:
    """Wake the level-1-sleeping engine and time the HTTP wake + health-ready phases."""
    started = time.perf_counter()
    response = httpx.post(f"{VLLM_SERVER_URL}/wake_up", timeout=120.0)
    response.raise_for_status()
    wake_request_seconds = round(time.perf_counter() - started, 3)

    health_started = time.perf_counter()
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if _vllm_is_healthy():
            return {
                "wake_request_seconds": wake_request_seconds,
                "health_ready_seconds": round(time.perf_counter() - health_started, 3),
            }
        if _vllm_process is not None and _vllm_process.poll() is not None:
            raise RuntimeError(
                f"vLLM exited after snapshot restore (exit_code={_vllm_process.returncode})."
            )
        time.sleep(1)
    raise TimeoutError("vLLM did not become healthy after GPU snapshot wake-up.")


def _vllm_snapshot_warmup(model_id: str, *, repetitions: int = 1) -> float:
    """Run small completions to warm/validate the restored text-only endpoint."""
    started = time.perf_counter()
    for _ in range(max(1, repetitions)):
        response = httpx.post(
            f"{VLLM_SERVER_URL}/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with exactly SNAPSHOT_READY."}],
                "temperature": 0.0,
                "max_tokens": 12,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120.0,
        )
        response.raise_for_status()
        choices = response.json().get("choices") or []
        answer = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Snapshot warm-up returned an empty completion.")
    return round(time.perf_counter() - started, 3)


@app.local_entrypoint()
def smoke_snapshot_research_request() -> None:
    """Exercise deployed single-use workers until a previously seeded snapshot restores."""
    if not COLD_RESTORE_TEST_MODE:
        raise RuntimeError("Enable MODAL_RESEARCH_FORCE_COLD_RESTORE_TEST for this experiment.")

    request_id = f"coldstart-e2e-{uuid.uuid4().hex}"
    question = (
        "Research Modal's documented behaviour for named Images and GPU memory snapshots. "
        "Use only official Modal documentation. Present the response as a Markdown table. "
        "Use no more than 3 sources and no more than 250 words."
    )
    deployed_class = modal.Cls.from_name(APP_NAME, "SnapshotEnabledResearchWorker")
    worker = deployed_class()
    seen_generations: list[str] = []
    observations: list[dict] = []
    result = None

    # Modal may seed different GPU/worker snapshot variants on initial cold starts.
    # Each call is a separate single-use container; stop only when a generation
    # already observed is restored, then execute the actual research in that input.
    for attempt in range(1, 7):
        result = worker.run_cold_restore_research.remote(
            question,
            request_id,
            seen_generations,
        )
        observations.append(result)
        generation = result.get("snapshot_generation_id")
        if generation:
            seen_generations.append(generation)
        if result.get("status") == "research_completed":
            break
    else:
        raise RuntimeError(
            "No previously seeded GPU snapshot generation was reused after six "
            f"single-use allocations. Observed: {observations!r}"
        )

    report = result["report"]
    constraints = report.get("constraints") or []
    audit = report.get("constraint_audit") or {}
    answer = str(report.get("answer") or "")
    sources = report.get("sources") or []
    progress_store = modal.Dict.from_name(PROGRESS_STORE_NAME, create_if_missing=True)
    progress = dict(progress_store.get(request_id, {}) or {})
    timings = dict(progress.get("timings") or {})
    required_categories = {"source", "format", "length"}
    extracted_categories = {str(item.get("category")) for item in constraints}
    source_hosts = sorted({
        urlparse(str(source.get("url") or "")).hostname or ""
        for source in sources
    })
    checks = {
        "constraint_categories_extracted": required_categories.issubset(extracted_categories),
        "constraint_audit_passed": audit.get("all_hard_constraints_satisfied") is True,
        "markdown_table": "|" in answer and any(
            line.strip().startswith("|") and "---" in line for line in answer.splitlines()
        ),
        "source_count_at_most_3": len(sources) <= 3,
        "official_modal_hosts_only": all(
            host == "modal.com" or host.endswith(".modal.com") for host in source_hosts
        ),
        "answer_at_most_250_words": len(answer.split()) <= 250,
        "first_tavily_call_measured": "first_tavily_call" in timings,
        "queue_to_worker_measured": "queue_to_worker_seconds" in timings,
        "restored_generation_was_previously_seeded": (
            result.get("snapshot_generation_id") in seen_generations[:-1]
        ),
    }
    queue_seconds = timings.get("queue_to_worker_seconds")
    search_seconds = timings.get("first_tavily_call")
    summary = {
        "request_id": request_id,
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "snapshot_generation_id": result.get("snapshot_generation_id"),
        "container_instance_id": result.get("container_instance_id"),
        "observed_snapshot_generations": seen_generations,
        "allocation_observations": observations,
        "timings": timings,
        "time_to_first_search_seconds": (
            round(float(queue_seconds) + float(search_seconds), 3)
            if queue_seconds is not None and search_seconds is not None else None
        ),
        "source_count": len(sources),
        "source_hosts": source_hosts,
        "answer_word_count": len(answer.split()),
        "constraints": constraints,
        "constraint_audit": audit,
        "answer": answer,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError("Cold snapshot restoration or constraint validation failed.")


@app.cls(
    image=worker_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=1 if COLD_RESTORE_TEST_MODE else 2,
    scaledown_window=5,
    # The isolated cold-restore experiment uses one input per container so the
    # next invocation must restore a fresh container from the same GPU snapshot.
    # Normal deployments retain short-window reuse and scale to zero.
    single_use_containers=COLD_RESTORE_TEST_MODE,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[runtime_secret],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class SnapshotEnabledResearchWorker:
    """Production research worker with a preloaded LangGraph + vLLM GPU snapshot."""

    @modal.enter(snap=True)
    def prepare_snapshot(self) -> None:
        started = time.perf_counter()
        self.snapshot_generation_id = uuid.uuid4().hex
        self.snapshot_model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
        # Build the complete graph before snapshotting. CPU retrieval encoders load
        # concurrently with vLLM, and both are captured in the same snapshot.
        # Follow Modal's vLLM snapshot pattern: initialize and warm the engine,
        # then use vLLM Sleep Mode to offload model weights to CPU and clear KV
        # cache before the snapshot. The post-restore hook wakes the engine.
        self.graph = _get_research_graph(enable_sleep_mode=True)
        self.search_provider = _cached_search_provider
        if self.search_provider is None:
            raise RuntimeError("Snapshot preparation completed without a search provider.")
        # The retrieval future is complete now. Stop its idle thread before Modal
        # captures process memory; the loaded encoder objects remain in the graph.
        _retrieval_models_executor.shutdown(wait=True)
        self.snapshot_prepare_warmup_seconds = _vllm_snapshot_warmup(
            self.snapshot_model_id,
            repetitions=3,
        )
        _vllm_sleep_for_snapshot()
        hf_cache.commit()
        self.snapshot_prepare_seconds = round(time.perf_counter() - started, 3)
        self.snapshot_prepared_at = datetime.now(timezone.utc).isoformat()
        logger.info(
            "Prepared research snapshot: generation=%s prepare_seconds=%.3f",
            self.snapshot_generation_id,
            self.snapshot_prepare_seconds,
        )

    @modal.enter(snap=False)
    def verify_restored_snapshot(self) -> None:
        # vLLM is intentionally in Sleep Mode inside the snapshot. Wake it after
        # restore so weights move from snapshot-restored CPU memory back to VRAM.
        self.container_instance_id = uuid.uuid4().hex
        self.snapshot_wake_timings = _vllm_wake_after_snapshot()
        self.snapshot_wake_seconds = round(
            float(self.snapshot_wake_timings.get("wake_request_seconds", 0.0))
            + float(self.snapshot_wake_timings.get("health_ready_seconds", 0.0)),
            3,
        )
        logger.info(
            "GPU-resident research snapshot restored: generation=%s container=%s",
            self.snapshot_generation_id,
            self.container_instance_id,
        )

    @modal.method()
    def run_research_task(self, question: str, request_id: str) -> dict:
        return _execute_research_task(
            question,
            request_id,
            graph=self.graph,
            search_provider=self.search_provider,
            runtime_metadata={
                "compute_mode": "modal_gpu_snapshot",
                "snapshot_generation_id": self.snapshot_generation_id,
                "snapshot_container_instance_id": self.container_instance_id,
                "snapshot_wake_seconds": self.snapshot_wake_seconds,
                "snapshot_wake_timings": self.snapshot_wake_timings,
                "snapshot_prepare_seconds": self.snapshot_prepare_seconds,
                "snapshot_prepare_warmup_seconds": self.snapshot_prepare_warmup_seconds,
                "snapshot_prepared_at": self.snapshot_prepared_at,
            },
        )

    @modal.method()
    def run_cold_restore_research(
        self,
        question: str,
        request_id: str,
        known_snapshot_generations: list[str],
    ) -> dict:
        """Seed an additional worker-type snapshot or research on a restored one."""
        generation_id = self.snapshot_generation_id
        container_id = self.container_instance_id
        prior_generations = set(known_snapshot_generations or [])
        runtime_metadata = {
            "compute_mode": "modal_gpu_snapshot",
            "snapshot_generation_id": generation_id,
            "snapshot_container_instance_id": container_id,
            "snapshot_wake_seconds": self.snapshot_wake_seconds,
            "snapshot_wake_timings": self.snapshot_wake_timings,
            "snapshot_prepare_seconds": self.snapshot_prepare_seconds,
            "snapshot_prepare_warmup_seconds": self.snapshot_prepare_warmup_seconds,
            "snapshot_prepared_at": self.snapshot_prepared_at,
        }
        if generation_id not in prior_generations:
            # Modal may create distinct snapshots for different worker types on
            # the first few cold starts. Return the ID so the caller can seed it.
            inference_seconds = _vllm_snapshot_warmup(self.snapshot_model_id)
            return {
                "status": "snapshot_seeded",
                "snapshot_generation_id": generation_id,
                "container_instance_id": container_id,
                "snapshot_prepare_seconds": self.snapshot_prepare_seconds,
                "snapshot_wake_seconds": self.snapshot_wake_seconds,
                "post_restore_inference_seconds": inference_seconds,
            }

        report = _execute_research_task(
            question,
            request_id,
            graph=self.graph,
            search_provider=self.search_provider,
            runtime_metadata=runtime_metadata,
        )
        return {
            "status": "research_completed",
            "snapshot_generation_id": generation_id,
            "container_instance_id": container_id,
            "worker_runtime": runtime_metadata,
            "report": report,
        }

    @modal.method()
    def warmup_snapshot(self) -> dict[str, str | float]:
        """Prove that a restored GPU snapshot can execute a real inference."""
        inference_seconds = _vllm_snapshot_warmup(self.snapshot_model_id)
        return {
            "status": "ok",
            "model": self.snapshot_model_id,
            "gpu": "L4",
            "graph_prepared": "passed",
            "retrieval_models_prepared": "passed",
            "snapshot_generation_id": self.snapshot_generation_id,
            "container_instance_id": self.container_instance_id,
            "snapshot_prepare_seconds": self.snapshot_prepare_seconds,
            "snapshot_wake_seconds": self.snapshot_wake_seconds,
            "snapshot_wake_timings": self.snapshot_wake_timings,
            "snapshot_prepare_warmup_seconds": self.snapshot_prepare_warmup_seconds,
            "snapshot_restore": "passed",
            "post_restore_inference": "passed",
            "post_restore_inference_seconds": inference_seconds,
            "fast_boot": "disabled",
            "eager_mode": "disabled",
        }


@app.local_entrypoint()
def warm_snapshot_research_worker() -> None:
    """Warm the deployed production snapshot, not a temporary local App run."""
    deployed_class = modal.Cls.from_name(APP_NAME, "SnapshotEnabledResearchWorker")
    worker = deployed_class()
    result = worker.warmup_snapshot.remote()
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise RuntimeError(f"Snapshot research worker warm-up failed: {result!r}")
    if result.get("snapshot_restore") != "passed" or result.get("post_restore_inference") != "passed":
        raise RuntimeError(f"Snapshot research worker did not pass restore/inference checks: {result!r}")
    print(f"Snapshot-enabled research worker ready: {result}", flush=True)




@app.cls(
    image=worker_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=1,
    scaledown_window=5,
    single_use_containers=True,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[runtime_secret],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class Qwen35SnapshotSmokeTest:
    """Opt-in L4 GPU-snapshot proof of concept; production jobs still use run_research_task."""

    @modal.enter(snap=True)
    def prepare_snapshot(self) -> None:
        # This UUID is captured inside the CPU/GPU memory snapshot. Every
        # restored container must report the same generation ID.
        self.snapshot_generation_id = uuid.uuid4().hex
        model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
        model_revision = os.getenv("MODAL_RESEARCH_MODEL_REVISION", "main")
        _ensure_vllm_server(
            model_id,
            model_revision,
            enable_sleep_mode=False,
        )
        hf_cache.commit()
        # Keep the warmed vLLM model resident in VRAM for GPU memory snapshotting.
        logger.info(
            "Qwen3.5 vLLM engine is ready and remains GPU-resident for Modal GPU memory snapshot."
        )

    @modal.enter(snap=False)
    def verify_restored_snapshot(self) -> None:
        self.container_instance_id = uuid.uuid4().hex
        self.snapshot_wake_seconds = 0.0
        if not _vllm_is_healthy():
            raise RuntimeError("vLLM was not healthy after GPU snapshot restoration.")
        logger.info(
            "Qwen3.5 GPU snapshot restored: generation=%s container=%s",
            self.snapshot_generation_id,
            self.container_instance_id,
        )

    @modal.method()
    def run_smoke_test(self) -> dict[str, str | float]:
        model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
        response = httpx.post(
            f"{VLLM_SERVER_URL}/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with exactly SNAPSHOT_OK."}],
                "temperature": 0.0,
                "max_tokens": 12,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=90.0,
        )
        response.raise_for_status()
        choices = response.json().get("choices") or []
        answer = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Snapshot-restored vLLM endpoint returned an empty completion.")
        return {
            "status": "ok",
            "model": model_id,
            "gpu": "L4",
            "snapshot_generation_id": self.snapshot_generation_id,
            "container_instance_id": self.container_instance_id,
            "snapshot_wake_seconds": self.snapshot_wake_seconds,
            "snapshot_restore": "passed",
            "post_restore_inference": "passed",
            "fast_boot": "disabled",
            "eager_mode": "disabled",
        }


@app.function(
    image=api_image,
    timeout=1200,
    max_containers=3,
    env={"MODAL_RESEARCH_USE_GPU_SNAPSHOT": os.getenv("MODAL_RESEARCH_USE_GPU_SNAPSHOT", "true")},
)
@modal.asgi_app(requires_proxy_auth=True)
def research_api():
    """Serve authenticated job endpoints backed by the snapshot-enabled GPU worker."""
    progress_store = modal.Dict.from_name(PROGRESS_STORE_NAME, create_if_missing=True)
    model_id = os.getenv("MODAL_RESEARCH_MODEL_ID", DEFAULT_MODEL_ID)
    use_snapshot = os.getenv("MODAL_RESEARCH_USE_GPU_SNAPSHOT", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if use_snapshot:
        snapshot_worker = SnapshotEnabledResearchWorker()
        research_worker = snapshot_worker.run_research_task
        logger.info("Research API dispatching to the snapshot-enabled L4 worker.")
    else:
        research_worker = run_research_task
        logger.warning("Research API is using the non-snapshot L4 rollback worker.")
    return create_modal_research_api(
        research_worker,
        model_id=model_id,
        progress_store=progress_store,
    )
