from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal
from dotenv import load_dotenv

from research_core.llm import ModelUsageAccumulator, bind_model_usage_recorder

from .adapters import load_browsecomp_plus_jsonl, load_deepresearch_bench_ii_jsonl, load_frames_tsv
from .corpus import BrowseCompPlusCorpusSearchProvider, build_browsecomp_plus_index
from .downloads import DOWNLOADS, download_benchmark_file
from .preparation import (
    BROWSECOMP_PLUS_CODE_REVISION,
    BROWSECOMP_PLUS_QUERY_REVISION,
    prepare_browsecomp_plus_queries,
)
from .production_judge import _parse_json, judge_frames_report
from .production_runner import run_production_frames_experiment
from .runner import run_experiment
from .vllm_judge import Qwen35VllmJudge

load_dotenv()

APP_NAME = "multi-agent-ai-researcher-benchmarks"
VOLUME_NAME = "multi-agent-ai-research-benchmarks"
QWEN_CACHE_VOLUME_NAME = "multi-agent-ai-research-qwen-cache"
EVALUATOR_CACHE_VOLUME_NAME = "multi-agent-ai-research-frames-judge-cache"
PRODUCTION_APP_NAME = "multi-agent-ai-researcher"
PRODUCTION_PROGRESS_STORE_NAME = "multi-agent-ai-research-progress"
DEFAULT_EVALUATOR_MODEL_ID = "axteam/Qwen3.5-4B-AWQ-4bit"
DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
VOLUME_ROOT = Path("/mnt/research-benchmarks")
DATA_ROOT = VOLUME_ROOT / "data" / "external"
RUNS_ROOT = VOLUME_ROOT / "runs"
BROWSECOMP_CORPUS_REVISION = "89e412cede7d9904f0e8b717aebd9b317c46dfdc"
BROWSECOMP_CODE_URL = "https://github.com/texttron/BrowseComp-Plus.git"

# These values are copied from the local Modal CLI process (GitHub Actions in CI)
# into a short-lived Modal Secret. The secret values are never printed or returned.
RUNTIME_SECRET_KEYS = [
    "TAVILY_KEY",
    "TAVILY_API_KEY",
    "HF_TOKEN",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "EVAL_JUDGE_LLM_BASE_URL",
    "EVAL_JUDGE_LLM_API_KEY",
    "EVAL_JUDGE_LLM_MODEL",
    "EVAL_JUDGE_TIMEOUT_SECONDS",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_TRACE_CONTENT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
]

def _normalize_secret_values(values: dict[str, str | None]) -> dict[str, str | None]:
    """Trim copy/paste line endings and omit absent optional secrets."""
    return {
        key: (value.strip() or None) if value is not None else None
        for key, value in values.items()
    }


runtime_secret = modal.Secret.from_dict(
    _normalize_secret_values({key: os.getenv(key) for key in RUNTIME_SECRET_KEYS})
)
benchmark_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
qwen_cache_volume = modal.Volume.from_name(QWEN_CACHE_VOLUME_NAME, create_if_missing=True)
evaluator_cache_volume = modal.Volume.from_name(EVALUATOR_CACHE_VOLUME_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "modal>=1.6.4,<2.0.0",
        "langgraph>=1.2.24,<2.0.0",
        "httpx>=0.27",
        "pydantic>=2.8",
        "python-dotenv>=1.0",
        "datasets>=3.0,<5.0",
        "prometheus-client>=0.21",
        "opentelemetry-api>=1.27",
        "opentelemetry-sdk>=1.27",
        "opentelemetry-exporter-otlp-proto-http>=1.27",
        "langfuse>=5.0,<6",
    )
)

LOCAL_PYTHON_PACKAGES = (
    "research_agent",
    "research_core",
    "research_observability",
    "evaluation",
)

image = base_image.add_local_python_source(*LOCAL_PYTHON_PACKAGES)

qwen_image = (
    base_image
    .pip_install(
        "torch>=2.6",
        "torchvision==0.29.0",
        "pillow>=10.0",
        "transformers>=5.2.0,<6.0",
        "compressed-tensors>=0.15.0,<1.0",
        "json-repair>=0.30",
        "accelerate>=1.0",
        "safetensors>=0.4",
    )
    .add_local_python_source(*LOCAL_PYTHON_PACKAGES)
)

# The FRAMES judge uses the same tested vLLM image/constraints as production.
# This keeps AWQ INT4 loading on the supported vLLM 0.32 path instead of the
# unvalidated Transformers loading path for this 4B checkpoint.
vllm_evaluator_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0", add_python="3.11")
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
        "'httpx>=0.27' "
        "'pydantic>=2.8' "
        "'python-dotenv>=1.0' "
        "'datasets>=3.0,<5.0' "
        "'prometheus-client>=0.21' "
        "'opentelemetry-api>=1.27' "
        "'opentelemetry-sdk>=1.27' "
        "'opentelemetry-exporter-otlp-proto-http>=1.27' "
        "'langfuse>=5.0,<6' "
        "'google-cloud-firestore>=2.16' "
        "'google-auth[requests]>=2.35' "
        "'json-repair>=0.30'"
    )
    .add_local_python_source(*LOCAL_PYTHON_PACKAGES)
)

app = modal.App(APP_NAME)

_evaluator_vllm_server: Qwen35VllmJudge | None = None


def _get_qwen35_evaluator(
    *,
    model_id: str,
    expected_revision: str,
    hf_token: str | None,
) -> Qwen35VllmJudge:
    """Reuse a healthy evaluator server inside a warm Modal container."""
    global _evaluator_vllm_server
    current = _evaluator_vllm_server
    if (
        current is not None
        and current.model_id == model_id
        and current.resolved_revision == expected_revision
        and current.is_healthy()
    ):
        return current
    if current is not None:
        current.close()
    _evaluator_vllm_server = Qwen35VllmJudge(
        model_id=model_id,
        requested_revision=expected_revision,
        expected_revision=expected_revision,
        hf_token=hf_token,
        max_model_len=32768,
        max_num_seqs=1,
        speculative_tokens=1,
        gpu_memory_utilization=0.88,
        startup_timeout_seconds=900,
        request_timeout_seconds=300.0,
    )
    return _evaluator_vllm_server


def validate_hf_model_id(model_id: str) -> str:
    value = model_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
        raise ValueError("model_id must be a Hugging Face repo ID such as Qwen/Qwen3-1.7B.")
    return value


def safe_run_tag(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        normalized = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", normalized):
        raise ValueError("run_tag must contain only letters, numbers, dot, underscore or hyphen (max 80 chars).")
    return normalized


def validate_remote_model_endpoint(endpoint: str, name: str) -> None:
    from urllib.parse import urlparse

    parsed = urlparse(endpoint)
    hostname = (parsed.hostname or "").lower()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise ValueError(
            f"{name} points to localhost. Modal runs in the cloud; use a publicly reachable HTTPS endpoint."
        )
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"{name} must be an absolute HTTPS URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            f"{name} must not embed credentials, query parameters or fragments; pass credentials separately."
        )


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_small_dataset(dataset_id: str) -> tuple[Path, dict[str, Any]]:
    if dataset_id not in DOWNLOADS:
        raise ValueError(f"Unsupported small benchmark dataset: {dataset_id}")
    spec = DOWNLOADS[dataset_id]
    path = DATA_ROOT / spec["relative_path"]
    manifest_path = path.with_name(path.name + ".manifest.json")

    if path.is_file() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            valid_revision = manifest.get("upstream_revision") == spec["revision"]
            valid_hash = manifest.get("sha256") == _file_sha256(path)
            if dataset_id == "deepresearch-bench-ii":
                count = len(load_deepresearch_bench_ii_jsonl(path, include_noncommercial=True))
            else:
                count = len(load_frames_tsv(path))
            if valid_revision and valid_hash and count == spec["expected_records"]:
                return path, {"downloaded": False, **manifest}
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass

    result = download_benchmark_file(dataset_id, DATA_ROOT, overwrite=path.exists())
    return path, {"downloaded": True, **result}


def _clone_pinned_browsecomp_code() -> Path:
    temporary_root = Path(tempfile.mkdtemp(prefix="browsecomp-plus-upstream-"))
    checkout = temporary_root / "BrowseComp-Plus"
    try:
        subprocess.run(
            ["git", "clone", "--quiet", "--filter=blob:none", BROWSECOMP_CODE_URL, str(checkout)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--quiet", BROWSECOMP_PLUS_CODE_REVISION],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return checkout
    except (OSError, subprocess.SubprocessError):
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def _ensure_browsecomp_queries() -> tuple[Path, dict[str, Any]]:
    path = DATA_ROOT / "browsecomp-plus" / "queries.jsonl"
    manifest_path = path.with_name(path.name + ".manifest.json")
    if path.is_file() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            valid = (
                manifest.get("upstream_revision") == BROWSECOMP_PLUS_QUERY_REVISION
                and manifest.get("upstream_decoder_revision") == BROWSECOMP_PLUS_CODE_REVISION
                and manifest.get("complete_split") is True
                and manifest.get("sha256") == _file_sha256(path)
                and manifest.get("record_count") == 830
            )
            if valid and len(load_browsecomp_plus_jsonl(path)) == 830:
                return path, {"prepared": False, **manifest}
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
        path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    checkout = _clone_pinned_browsecomp_code()
    try:
        result = prepare_browsecomp_plus_queries(
            checkout,
            path,
            revision=BROWSECOMP_PLUS_QUERY_REVISION,
        )
    finally:
        shutil.rmtree(checkout.parent, ignore_errors=True)
    return path, {"prepared": True, **result}


def _ensure_browsecomp_corpus() -> tuple[Path, dict[str, Any]]:
    path = DATA_ROOT / "browsecomp-plus" / "corpus.sqlite3"
    if path.is_file():
        try:
            provider = BrowseCompPlusCorpusSearchProvider(path)
            if (
                provider.revision == BROWSECOMP_CORPUS_REVISION
                and provider.document_count == 100195
            ):
                return path, {
                    "indexed": False,
                    "revision": provider.revision,
                    "document_count": provider.document_count,
                    "index_path": str(path),
                    "reused_existing_index": True,
                }
        except (OSError, RuntimeError, ValueError):
            pass
        path.unlink(missing_ok=True)
        Path(str(path) + "-wal").unlink(missing_ok=True)
        Path(str(path) + "-shm").unlink(missing_ok=True)

    result = build_browsecomp_plus_index(
        path,
        revision=BROWSECOMP_CORPUS_REVISION,
    )
    result["indexed"] = True
    return path, result


def _validate_runtime_config(dataset_id: str) -> None:
    if dataset_id in {"frames", "deepresearch-bench-ii"}:
        tavily_key = os.getenv("TAVILY_API_KEY") or os.getenv("TAVILY_KEY")
        if not tavily_key:
            raise RuntimeError(
                "Missing TAVILY_KEY. Add it as a GitHub Actions secret; the workflow forwards it to Modal."
            )
        os.environ["TAVILY_API_KEY"] = tavily_key


@app.function(
    image=qwen_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=6 * 60 * 60,
    max_containers=1,
    volumes={
        str(VOLUME_ROOT): benchmark_volume,
        "/root/.cache/huggingface": qwen_cache_volume,
    },
    secrets=[runtime_secret],
)
def execute_qwen_experiment(
    dataset_id: str,
    input_path: str,
    output_dir: str,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = "main",
    limit: int = 3,
    offset: int = 0,
    language: str = "",
    include_noncommercial: bool = False,
    corpus_index: str = "",
    source_commit: str = "",
) -> dict[str, Any]:
    """Load the selected Hugging Face model once and score a benchmark slice on an L4."""
    model_id = validate_hf_model_id(model_id)
    benchmark_volume.reload()
    qwen_cache_volume.reload()
    os.environ["RESEARCH_DB_PATH"] = "/tmp/modal-research-benchmark-runs.sqlite3"
    if source_commit:
        os.environ["GITHUB_SHA"] = source_commit

    from research_core.llm import TransformersQwen3ChatModel

    try:
        chat_model = TransformersQwen3ChatModel(
            model_id,
            revision=model_revision,
            hf_token=os.getenv("HF_TOKEN"),
            max_new_tokens=4096,
            max_input_tokens=24576,
            enable_thinking=False,
        )
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if (output_path / "predictions.jsonl").exists():
            raise FileExistsError(
                f"Run output already exists at {output_path}; choose a different run_tag."
            )

        manifest = run_experiment(
            dataset_id,
            input_path,
            output_path,
            limit=limit,
            offset=offset,
            language=language or None,
            include_noncommercial=include_noncommercial,
            corpus_index=corpus_index or None,
            agent_model=chat_model,
            agent_model_id=model_id,
            evaluator_model=chat_model,
            evaluator_model_id=model_id,
            model_revision=chat_model.resolved_revision,
        )
        summary_path = output_path / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return {
            "status": manifest["status"],
            "dataset_id": dataset_id,
            "model_id": model_id,
            "model_revision": chat_model.resolved_revision,
            "completed_count": summary["completed_count"],
            "failed_count": summary["failed_count"],
            "summary": summary,
            "run_manifest_path": str(output_path / "run_manifest.json"),
            "predictions_path": str(output_path / "predictions.jsonl"),
        }
    finally:
        qwen_cache_volume.commit()
        benchmark_volume.commit()


@app.function(
    image=image,
    volumes={str(VOLUME_ROOT): benchmark_volume},
    secrets=[runtime_secret],
    cpu=4,
    memory=16384,
    max_containers=1,
    timeout=6 * 60 * 60,
)
def execute_external_benchmark(
    dataset_id: str,
    stage: str = "run",
    limit: int = 5,
    offset: int = 0,
    language: str = "",
    include_noncommercial: bool = False,
    run_tag: str = "",
    source_commit: str = "",
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = "main",
) -> dict[str, Any]:
    """Download, index and/or evaluate an external benchmark entirely inside Modal."""
    if dataset_id not in {"frames", "deepresearch-bench-ii", "browsecomp-plus"}:
        raise ValueError("dataset_id must be frames, deepresearch-bench-ii or browsecomp-plus.")
    if stage not in {"inspect-existing", "prepare", "build-corpus", "run", "all"}:
        raise ValueError("stage must be inspect-existing, prepare, build-corpus, run or all.")
    if limit < 1 or offset < 0:
        raise ValueError("limit must be positive and offset must be non-negative.")
    model_id = validate_hf_model_id(model_id)
    if language and (dataset_id != "deepresearch-bench-ii" or language not in {"en", "zh"}):
        raise ValueError("language is only supported for DRB II and must be en or zh.")
    if include_noncommercial and dataset_id != "deepresearch-bench-ii":
        raise ValueError("include_noncommercial is only supported for DRB II.")
    if stage == "build-corpus" and dataset_id != "browsecomp-plus":
        raise ValueError("build-corpus is only supported for BrowseComp-Plus.")
    if stage == "inspect-existing" and dataset_id != "frames":
        raise ValueError("inspect-existing currently supports only FRAMES.")

    benchmark_volume.reload()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    os.environ["RESEARCH_DB_PATH"] = "/tmp/modal-research-benchmark-runs.sqlite3"
    if source_commit:
        os.environ["GITHUB_SHA"] = source_commit

    input_path: Path | None = None
    corpus_index: Path | None = None
    preparation_details: dict[str, Any] = {}

    if stage == "inspect-existing":
        # Strictly read-only: never download, replace, repair or normalise the source file.
        input_path = DATA_ROOT / "frames" / "test.tsv"
        manifest_path = input_path.with_name(input_path.name + ".manifest.json")
        if not input_path.is_file():
            return {
                "status": "not_found",
                "dataset_id": "frames",
                "expected_path": str(input_path),
                "volume": VOLUME_NAME,
                "message": "No existing FRAMES test.tsv was found at the registered volume path. No download was attempted.",
            }

        records = load_frames_tsv(input_path)
        if len(records) != DOWNLOADS["frames"]["expected_records"]:
            return {
                "status": "dataset_discrepancy",
                "dataset_id": "frames",
                "path": str(input_path),
                "record_count": len(records),
                "expected_record_count": DOWNLOADS["frames"]["expected_records"],
                "message": "Existing file was preserved. Full evaluation is blocked pending dataset identity/schema review.",
            }

        task_ids = [item.task_id for item in records]
        if len(set(task_ids)) != len(task_ids):
            return {
                "status": "dataset_discrepancy",
                "dataset_id": "frames",
                "path": str(input_path),
                "record_count": len(records),
                "unique_id_count": len(set(task_ids)),
                "message": "Existing file has duplicate task IDs. Full evaluation is blocked; source file was not modified.",
            }

        import hashlib
        from collections import Counter

        reasoning_counts: Counter[str] = Counter()
        manifest_rows = []
        for item in records:
            labels = list((item.annotations or {}).get("reasoning_types", []))
            reasoning_counts.update(labels)
            manifest_rows.append({
                "question_id": item.task_id,
                "question": item.question,
                "reference_answer": item.reference_answer,
                "relevant_article_urls": (item.annotations or {}).get("relevant_article_urls", []),
                "reasoning_types": labels,
            })

        digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
        manifest = {
            "manifest_version": "1.0",
            "dataset_id": "frames",
            "dataset_name": "FRAMES: Factuality, Retrieval, And reasoning MEasurement Set",
            "upstream_revision": DOWNLOADS["frames"]["revision"],
            "source_path": str(input_path),
            "source_sha256": digest,
            "source_size_bytes": input_path.stat().st_size,
            "source_file_modified": False,
            "record_count": len(records),
            "unique_question_id_count": len(set(task_ids)),
            "question_ids": task_ids,
            "reasoning_category_counts": dict(sorted(reasoning_counts.items())),
            "records": manifest_rows,
            "inspected_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_dir = RUNS_ROOT / "frames"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_output = manifest_dir / "dataset_manifest.json"
        manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        benchmark_volume.commit()
        return {
            "status": "verified",
            "dataset_id": "frames",
            "path": str(input_path),
            "manifest_path": str(manifest_output),
            "sha256": digest,
            "record_count": len(records),
            "unique_question_id_count": len(set(task_ids)),
            "reasoning_category_counts": dict(sorted(reasoning_counts.items())),
            "sidecar_manifest_present": manifest_path.is_file(),
            "source_file_modified": False,
            "manifest_created": True,
            "storage": "Modal Volume (persistent)",
        }

    if dataset_id in {"frames", "deepresearch-bench-ii"}:
        if stage == "build-corpus":
            raise ValueError("This dataset does not have a fixed corpus index.")
        if stage in {"prepare", "run", "all"}:
            input_path, detail = _ensure_small_dataset(dataset_id)
            preparation_details["dataset_input"] = detail
            benchmark_volume.commit()
            if stage == "prepare":
                return {
                    "status": "prepared",
                    "dataset_id": dataset_id,
                    "input_path": str(input_path),
                    "preparation": preparation_details,
                    "storage": "Modal Volume (persistent)",
                }

    else:
        if stage in {"prepare", "all"}:
            input_path, detail = _ensure_browsecomp_queries()
            preparation_details["query_dataset"] = detail
            benchmark_volume.commit()
            if stage == "prepare":
                return {
                    "status": "prepared",
                    "dataset_id": dataset_id,
                    "input_path": str(input_path),
                    "preparation": preparation_details,
                    "storage": "Modal Volume (persistent)",
                }

        if stage in {"build-corpus", "all"}:
            corpus_index, detail = _ensure_browsecomp_corpus()
            preparation_details["fixed_corpus"] = detail
            benchmark_volume.commit()
            if stage == "build-corpus":
                return {
                    "status": "corpus_ready",
                    "dataset_id": dataset_id,
                    "corpus_index": str(corpus_index),
                    "preparation": preparation_details,
                    "storage": "Modal Volume (persistent)",
                }

        if stage == "run":
            input_path = DATA_ROOT / "browsecomp-plus" / "queries.jsonl"
            corpus_index = DATA_ROOT / "browsecomp-plus" / "corpus.sqlite3"
            if not input_path.is_file():
                raise FileNotFoundError(
                    "BrowseComp-Plus queries are not prepared. Run this workflow with stage=prepare first, "
                    "or stage=all to prepare, build the full corpus index and evaluate."
                )
            if not corpus_index.is_file():
                raise FileNotFoundError(
                    "The full BrowseComp-Plus corpus index is not built. Run this workflow with "
                    "stage=build-corpus first, or stage=all."
                )

    if stage not in {"run", "all"}:
        raise RuntimeError("The selected stage did not produce a runnable benchmark input.")

    _validate_runtime_config(dataset_id)
    if dataset_id == "browsecomp-plus":
        provider = BrowseCompPlusCorpusSearchProvider(corpus_index)
        if provider.document_count != 100195 or provider.revision != BROWSECOMP_CORPUS_REVISION:
            raise RuntimeError(
                "Refusing to score BrowseComp-Plus with a partial corpus or an unexpected revision."
            )

    selected_tag = safe_run_tag(run_tag)
    output_dir = RUNS_ROOT / dataset_id / selected_tag
    result = execute_qwen_experiment.remote(
        dataset_id=dataset_id,
        input_path=str(input_path),
        output_dir=str(output_dir),
        model_id=model_id,
        model_revision=model_revision,
        limit=limit,
        offset=offset,
        language=language,
        include_noncommercial=include_noncommercial,
        corpus_index=str(corpus_index) if corpus_index else "",
        source_commit=source_commit,
    )
    return {
        **result,
        "run_tag": selected_tag,
        "storage": "Modal Volume (persistent)",
        "preparation": preparation_details,
        "inference": {
            "runtime": "Modal L4 GPU",
            "weights_source": "Hugging Face Hub",
            "weights_cache": QWEN_CACHE_VOLUME_NAME,
            "agent_and_evaluator_share_model": True,
            "judge_type": "same_model_llm_judge",
        },
    }


@app.local_entrypoint()
def main(
    dataset_id: str = "frames",
    stage: str = "run",
    limit: int = 5,
    offset: int = 0,
    language: str = "",
    include_noncommercial: bool = False,
    run_tag: str = "",
    source_commit: str = "",
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = "main",
) -> None:
    result = execute_external_benchmark.remote(
        dataset_id=dataset_id,
        stage=stage,
        limit=limit,
        offset=offset,
        language=language,
        include_noncommercial=include_noncommercial,
        run_tag=run_tag,
        source_commit=source_commit,
        model_id=model_id,
        model_revision=model_revision,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


@app.function(
    image=vllm_evaluator_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=6 * 60 * 60,
    max_containers=1,
    volumes={
        str(VOLUME_ROOT): benchmark_volume,
        "/root/.cache/huggingface": evaluator_cache_volume,
    },
    secrets=[runtime_secret],
)
def execute_production_frames_batch(
    *,
    limit: int = 3,
    offset: int = 0,
    run_tag: str = "pilot-0000",
    source_commit: str = "",
    seed: int = 42,
    sample_mode: str = "contiguous",
    retrieval_k: int = 10,
) -> dict[str, Any]:
    """Run a reproducible FRAMES batch on the deployed production Modal class."""
    if limit < 1 or offset < 0 or offset + limit > 824:
        raise ValueError("Require 1 <= limit, offset >= 0 and offset + limit <= 824.")
    selected_tag = safe_run_tag(run_tag)
    benchmark_volume.reload()

    input_path = DATA_ROOT / "frames" / "test.tsv"
    sidecar_path = input_path.with_name(input_path.name + ".manifest.json")
    if not input_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(
            "The already-downloaded FRAMES file and its original download sidecar must exist. "
            "This production evaluation does not download or replace datasets."
        )

    file_sha = _file_sha256(input_path)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if (
        file_sha != sidecar.get("sha256")
        or sidecar.get("upstream_revision") != DOWNLOADS["frames"]["revision"]
        or int(sidecar.get("record_count", 0)) != 824
    ):
        raise RuntimeError(
            "FRAMES file checksum/revision/record-count validation failed. The source file was left unchanged."
        )

    records = load_frames_tsv(input_path)
    if len(records) != 824 or len({item.task_id for item in records}) != 824:
        raise RuntimeError("FRAMES must contain exactly 824 records with unique IDs.")

    # Resolve the already-deployed production class rather than building a second graph/model.
    production_class = modal.Cls.from_name(PRODUCTION_APP_NAME, "SnapshotEnabledResearchWorker")
    production_worker = production_class()
    production_warmup = production_worker.warmup_snapshot.remote()
    if not isinstance(production_warmup, dict) or production_warmup.get("status") != "ok":
        raise RuntimeError(f"Production research worker failed its warm-up check: {production_warmup!r}")
    agent_model_id = str(production_warmup.get("model") or DEFAULT_MODEL_ID)
    if agent_model_id != "axteam/Qwen3.5-4B-AWQ-4bit":
        raise RuntimeError(
            f"Production worker model mismatch: expected axteam/Qwen3.5-4B-AWQ-4bit, got {agent_model_id}."
        )

    agent_revision_at_evaluation = str(production_warmup.get("model_revision") or "")
    agent_deployment_commit = str(production_warmup.get("deployment_commit") or "")
    agent_deployment_branch = str(production_warmup.get("deployment_branch") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", agent_revision_at_evaluation):
        raise RuntimeError(
            "The deployed production worker did not expose its immutable Hugging Face revision. "
            "Deploy the updated feature/langgraph-foundation worker before evaluating."
        )
    if not re.fullmatch(r"[0-9a-f]{40}", agent_deployment_commit):
        raise RuntimeError(
            "The deployed production worker did not expose its deployment commit SHA. "
            "Deploy through the updated GitHub Actions workflow before evaluating."
        )

    from research_agent.dependencies import ResearchSettings

    # This is a separately served vLLM process on the evaluation GPU. It loads
    # the same AWQ checkpoint and immutable revision as production, without
    # sharing the production worker process, GPU memory or request state.
    evaluator_cache_volume.reload()
    evaluator_model = _get_qwen35_evaluator(
        model_id=DEFAULT_EVALUATOR_MODEL_ID,
        expected_revision=agent_revision_at_evaluation,
        hf_token=os.getenv("HF_TOKEN"),
    )
    if (
        evaluator_model.model_id != agent_model_id
        or evaluator_model.resolved_revision != agent_revision_at_evaluation
        or not evaluator_model.is_healthy()
    ):
        raise RuntimeError(
            "The independent vLLM evaluator does not match the production Qwen3.5-4B checkpoint revision."
        )

    evaluator_warmup_usage = ModelUsageAccumulator()
    with bind_model_usage_recorder(evaluator_warmup_usage.add):
        evaluator_warmup_output = evaluator_model.warmup()
    evaluator_warmup_result = _parse_json(evaluator_warmup_output)
    if evaluator_warmup_result.get("status") != "ok":
        raise RuntimeError(
            "The independent Qwen3.5-4B vLLM evaluator failed its structured-output smoke test."
        )
    evaluator_warmup = {
        "status": "ok",
        "model_id": evaluator_model.model_id,
        "model_revision": evaluator_model.resolved_revision,
        "serving_engine": "vLLM 0.32.0",
        "quantization": "AWQ INT4",
        "usage": evaluator_warmup_usage.snapshot(),
    }
    evaluator_cache_volume.commit()

    progress_store = modal.Dict.from_name(
        PRODUCTION_PROGRESS_STORE_NAME,
        create_if_missing=True,
    )

    def call_research(item, request_id):
        api_created_at = datetime.now(timezone.utc).isoformat()
        progress_store[request_id] = {
            "request_id": request_id,
            "status": "queued",
            "stage": "Queued for production GPU worker",
            "events": [],
            "last_event_id": 0,
            "updated_at": api_created_at,
            "api_job_created_at": api_created_at,
        }
        # This invokes the deployed production class and the exact normal LangGraph
        # research worker. It bypasses only the GCP OAuth/API wrapper.
        report = production_worker.run_research_task.remote(item.question, request_id)
        progress = dict(progress_store.get(request_id, {}) or {})
        if not isinstance(report, dict):
            raise TypeError("Deployed production worker returned a non-object report.")
        progress.setdefault("status", "completed")
        return report, progress

    def extract_answer(item, report):
        judge_usage = ModelUsageAccumulator()
        extraction = None
        last_error = None
        # One bounded retry protects the pilot from transient truncated/invalid
        # structured output without hiding a persistent evaluator failure.
        with bind_model_usage_recorder(judge_usage.add):
            for attempt in range(1, 3):
                try:
                    extraction = judge_frames_report(
                        item,
                        report,
                        evaluator_model,
                        judge_model_id=DEFAULT_EVALUATOR_MODEL_ID,
                        judge_revision=evaluator_model.resolved_revision,
                    )
                    extraction["judge_attempt_count"] = attempt
                    break
                except Exception as exc:  # noqa: BLE001 - retry once, then let runner record the failure.
                    last_error = exc
        if extraction is None:
            raise RuntimeError(f"Independent evaluator failed after 2 attempts: {type(last_error).__name__}: {last_error}") from last_error
        extraction["judge_usage"] = judge_usage.snapshot()
        extraction["judge_usage"]["model_id"] = DEFAULT_EVALUATOR_MODEL_ID
        extraction["judge_usage"]["model_revision"] = evaluator_model.resolved_revision
        return extraction

    settings = ResearchSettings.from_environment()
    output_dir = RUNS_ROOT / "frames" / selected_tag
    result = run_production_frames_experiment(
        records,
        input_path,
        output_dir,
        limit=limit,
        offset=offset,
        seed=seed,
        sample_mode=sample_mode,
        k=retrieval_k,
        agent_model_id=agent_model_id,
        agent_model_revision=agent_revision_at_evaluation,
        agent_hub_main_sha_at_evaluation=None,
        agent_deployment_commit=agent_deployment_commit,
        agent_deployment_branch=agent_deployment_branch,
        evaluator_model_id=DEFAULT_EVALUATOR_MODEL_ID,
        evaluator_model_revision=evaluator_model.resolved_revision,
        source_commit=source_commit or os.getenv("GITHUB_SHA"),
        call_research=call_research,
        extract_answer=extract_answer,
    )
    result["run_tag"] = selected_tag
    result["dataset"] = {
        "record_count": len(records),
        "input_sha256": file_sha,
        "upstream_revision": sidecar.get("upstream_revision"),
        "selected_task_ids": result["summary"]["batch_question_ids"],
    }
    result["production_worker"] = production_warmup
    # Add the deployed worker's live warm-up identity to the immutable run manifest.
    run_manifest_path = output_dir / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_manifest["agent"]["production_worker_warmup"] = production_warmup
    run_manifest["agent"]["production_worker_warmup_verified_at"] = datetime.now(timezone.utc).isoformat()
    run_manifest["agent"]["production_deployment_source_branch"] = agent_deployment_branch
    run_manifest["agent"]["production_deployment_commit"] = agent_deployment_commit
    run_manifest["agent"]["model_revision"] = agent_revision_at_evaluation
    run_manifest["agent"]["revision_verification"] = (
        "Exact immutable Hugging Face revision and deployment commit were read directly from the "
        "deployed production worker's warm-up response."
    )
    run_manifest["evaluator"]["model_id"] = DEFAULT_EVALUATOR_MODEL_ID
    run_manifest["evaluator"]["model_revision"] = evaluator_model.resolved_revision
    run_manifest["evaluator"]["role"] = "separate automated answer extractor and evidence judge"
    run_manifest["evaluator"]["serving_engine"] = "vLLM 0.32.0"
    run_manifest["evaluator"]["quantization"] = "AWQ INT4"
    run_manifest["evaluator"]["runtime_isolation"] = "separate Modal L4 container and vLLM process"
    run_manifest["evaluator"]["same_checkpoint_as_agent"] = (
        evaluator_model.model_id == agent_model_id
    )
    run_manifest["evaluator"]["same_revision_as_agent"] = (
        evaluator_model.resolved_revision == agent_revision_at_evaluation
    )
    run_manifest["evaluator"]["warmup_smoke_test"] = evaluator_warmup
    run_manifest["configuration_note"] = (
        "ResearchSettings values below are read in the evaluation controller. The deployed worker's "
        "effective search/retrieval settings are not exposed by its warm-up response and are not assumed "
        "to be identical."
    )
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result["configuration"] = {
        "max_queries": settings.max_queries,
        "max_results_per_query": settings.max_results_per_query,
        "max_evidence_sources": settings.max_evidence_sources,
        "max_research_rounds": settings.max_research_rounds,
        "retrieval_mode": settings.retrieval_mode,
        "reranker_enabled": settings.reranker_enabled,
        "semantic_model_name": settings.semantic_model_name,
        "reranker_model_name": settings.reranker_model_name,
        "note": (
            "These are evaluation-controller environment values only. The deployed worker's effective "
            "search/retrieval settings are not exposed in warmup_snapshot and are not assumed to be identical."
        ),
    }
    benchmark_volume.commit()
    return result


@app.function(
    image=image,
    volumes={str(VOLUME_ROOT): benchmark_volume},
    cpu=2,
    memory=8192,
    timeout=10 * 60,
)
def read_saved_production_frames_artifacts(run_tag: str) -> dict[str, str]:
    """Read an existing FRAMES run from the persistent volume without rerunning research."""
    selected_tag = safe_run_tag(run_tag)
    benchmark_volume.reload()
    output_dir = RUNS_ROOT / "frames" / selected_tag
    required_files = ("predictions.jsonl", "summary.json", "run_manifest.json")
    payload: dict[str, str] = {}
    for filename in required_files:
        path = output_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Saved FRAMES run {selected_tag!r} is missing required file {filename!r}."
            )
        payload[filename] = path.read_text(encoding="utf-8")
    return payload


@app.local_entrypoint()
def export_frames_pilot_artifacts(
    run_tag: str = "pilot-qwen35-vllm-47706422713",
    output_dir: str = "frames-pilot-artifacts",
) -> None:
    """Export a completed Modal-volume FRAMES run to the caller's local workspace."""
    import hashlib

    selected_tag = safe_run_tag(run_tag)
    payload = read_saved_production_frames_artifacts.remote(selected_tag)
    destination = Path(output_dir) / selected_tag
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for filename, file_content in payload.items():
        target = destination / filename
        target.write_text(file_content, encoding="utf-8")
        manifest.append({
            "file": filename,
            "size_bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
    print(json.dumps({
        "status": "exported",
        "run_tag": selected_tag,
        "output_dir": str(destination),
        "files": manifest,
        "research_reexecuted": False,
    }, indent=2), flush=True)


@app.local_entrypoint()
def run_production_frames_batch(
    limit: int = 3,
    offset: int = 0,
    run_tag: str = "pilot-0000",
    source_commit: str = "",
    seed: int = 42,
    sample_mode: str = "contiguous",
    retrieval_k: int = 10,
) -> None:
    """Invoke the separate evaluation runner; the deployed production app is never redeployed."""
    result = execute_production_frames_batch.remote(
        limit=limit,
        offset=offset,
        run_tag=run_tag,
        source_commit=source_commit,
        seed=seed,
        sample_mode=sample_mode,
        retrieval_k=retrieval_k,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
