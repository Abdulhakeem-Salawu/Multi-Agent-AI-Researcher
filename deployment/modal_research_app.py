from __future__ import annotations

import os

import modal
from dotenv import load_dotenv

from research_agent.dependencies import build_default_dependencies
from research_agent.graph import build_research_graph
from research_agent.modal_service import create_modal_research_api
from research_core.llm import TransformersQwen3ChatModel

load_dotenv()

APP_NAME = "multi-agent-ai-researcher"
DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
HF_CACHE_VOLUME_NAME = "multi-agent-ai-research-qwen-cache"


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
    )
    .add_local_python_source(
        "research_agent",
        "research_core",
        "research_observability",
    )
)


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
@modal.asgi_app(requires_proxy_auth=True)
def research_api():
    """Serve the existing LangGraph research workflow behind Modal proxy auth."""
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
    # Persist the downloaded model snapshot so later cold starts can reuse it.
    hf_cache.commit()

    dependencies = build_default_dependencies(
        llm=chat_model,
        llm_model=model_id,
        store_results=False,
    )
    graph = build_research_graph(dependencies)
    return create_modal_research_api(graph, model_id=model_id)
