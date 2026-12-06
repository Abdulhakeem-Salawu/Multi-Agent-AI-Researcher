from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

from .final_report import aggregate_frames_run

APP_NAME = "multi-agent-ai-researcher-eval-reporting"
VOLUME_NAME = "multi-agent-ai-research-benchmarks"
VOLUME_ROOT = Path("/mnt/research-benchmarks")
RUNS_ROOT = VOLUME_ROOT / "runs"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "modal>=1.6.4,<2.0.0",
        "langgraph>=1.2.24,<2.0.0",
        "httpx>=0.27",
        "pydantic>=2.8",
        "python-dotenv>=1.0",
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
        "evaluation",
    )
)

app = modal.App(APP_NAME)
result_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    image=image,
    volumes={str(VOLUME_ROOT): result_volume},
    cpu=4,
    memory=16384,
    timeout=1800,
    max_containers=1,
)
def aggregate_frames_outputs(
    *,
    primary_run_prefix: str,
    repeat_run_tag: str = "",
    expected_count: int = 824,
) -> dict[str, Any]:
    result_volume.reload()
    result = aggregate_frames_run(
        RUNS_ROOT,
        primary_run_prefix=primary_run_prefix,
        expected_count=expected_count,
        repeat_run_tag=repeat_run_tag or None,
    )
    result_volume.commit()
    return result


@app.local_entrypoint()
def aggregate_frames(
    primary_run_prefix: str,
    repeat_run_tag: str = "",
    expected_count: int = 824,
) -> None:
    result = aggregate_frames_outputs.remote(
        primary_run_prefix=primary_run_prefix,
        repeat_run_tag=repeat_run_tag,
        expected_count=expected_count,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
