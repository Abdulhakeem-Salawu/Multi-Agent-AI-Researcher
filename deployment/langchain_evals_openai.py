from __future__ import annotations

import hmac
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import modal
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

APP_NAME = "langchain-academy-evals-qwen"
MODEL_ID = os.getenv("COURSE_QWEN_MODEL_ID", "axteam/Qwen3.5-4B-AWQ-4bit")
MODEL_REVISION = os.getenv("COURSE_QWEN_MODEL_REVISION", "main")
MODEL_ALIAS = "gpt-5.5"
VLLM_URL = "http://127.0.0.1:8000"
LOG_PATH = Path("/tmp/course-qwen-vllm.log")
CACHE_VOLUME_NAME = "langchain-academy-evals-qwen-cache"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

runtime_values = {
    key: os.environ[key]
    for key in ("HF_TOKEN", "COURSE_QWEN_MODEL_ID", "COURSE_QWEN_MODEL_REVISION", "COURSE_QWEN_API_KEY")
    if os.getenv(key)
}
runtime_secret = modal.Secret.from_dict(runtime_values)

image = (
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
        "'modal>=1.6.4,<2.0.0' 'fastapi>=0.115,<1.0' "
        "'uvicorn[standard]>=0.30' 'httpx>=0.27' "
        "'huggingface-hub>=0.30'"
    )
)

_vllm_process: subprocess.Popen | None = None
_vllm_log = None
_start_lock = threading.Lock()
_resolved_revision: str | None = None


def _server_healthy() -> bool:
    try:
        response = httpx.get(f"{VLLM_URL}/health", timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def _start_vllm() -> str:
    global _vllm_process, _vllm_log, _resolved_revision

    with _start_lock:
        if _server_healthy():
            return _resolved_revision or MODEL_REVISION

        from huggingface_hub import HfApi

        info = HfApi(token=os.getenv("HF_TOKEN")).model_info(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
        )
        revision = getattr(info, "sha", None)
        if not revision:
            raise RuntimeError(f"Could not resolve an immutable revision for {MODEL_ID}.")

        command = [
            "vllm", "serve", MODEL_ID,
            "--revision", revision,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--dtype", "bfloat16",
            "--max-model-len", os.getenv("COURSE_QWEN_MAX_MODEL_LEN", "32768"),
            "--max-num-seqs", os.getenv("COURSE_QWEN_MAX_NUM_SEQS", "8"),
            "--gpu-memory-utilization", "0.88",
            "--reasoning-parser", "qwen3",
            "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),
            "--enable-prefix-caching",
            "--speculative-config", json.dumps({
                "method": "mtp",
                "num_speculative_tokens": 1,
            }),
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
        ]

        _vllm_log = LOG_PATH.open("w", encoding="utf-8")
        _vllm_process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=_vllm_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "HF_HOME": "/root/.cache/huggingface",
                "VLLM_NO_USAGE_STATS": "1",
            },
        )

        timeout = time.monotonic() + 600
        while time.monotonic() < timeout:
            if _server_healthy():
                _resolved_revision = revision
                cache_volume.commit()
                logger.info("Course vLLM ready: model=%s revision=%s", MODEL_ID, revision)
                return revision
            if _vllm_process.poll() is not None:
                break
            time.sleep(2)

        try:
            tail = "\n".join(LOG_PATH.read_text(encoding="utf-8").splitlines()[-80:])
        except OSError:
            tail = "No vLLM startup log was created."
        raise RuntimeError(f"vLLM did not become healthy. Recent server logs:\n{tail}")


@app.cls(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=900,
    max_containers=1,
    scaledown_window=300,
    volumes={"/root/.cache/huggingface": cache_volume},
    secrets=[runtime_secret],
)
class CourseQwenWorker:
    """OpenAI-compatible course model worker, isolated from the production research app."""

    @modal.enter()
    def start(self) -> None:
        self.model_revision = _start_vllm()

    @modal.method()
    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("stream"):
            raise ValueError("Streaming is not enabled on this course endpoint yet.")

        request = dict(payload)
        requested_model = request.get("model")
        if requested_model not in (MODEL_ALIAS, MODEL_ID, None):
            raise ValueError(f"Unsupported model alias: {requested_model}")

        request["model"] = MODEL_ID
        template_kwargs = dict(request.get("chat_template_kwargs") or {})
        template_kwargs["enable_thinking"] = False
        request["chat_template_kwargs"] = template_kwargs

        response = httpx.post(
            f"{VLLM_URL}/v1/chat/completions",
            json=request,
            timeout=httpx.Timeout(600.0, connect=15.0),
        )
        if response.is_error:
            # Do not include request prompts or API credentials in error messages.
            raise RuntimeError(
                f"vLLM returned HTTP {response.status_code}: {response.text[:1200]}"
            )
        result = response.json()
        result["model"] = MODEL_ALIAS
        return result

    @modal.method()
    def model_status(self) -> dict[str, str]:
        return {
            "status": "ok" if _server_healthy() else "unhealthy",
            "model": MODEL_ID,
            "model_alias": MODEL_ALIAS,
            "revision": self.model_revision,
            "engine": "vLLM 0.32.0",
            "gpu": "L4",
            "tool_parser": "qwen3_coder",
            "vision": "enabled",
        }


@app.function(image=image, timeout=900, max_containers=3, secrets=[runtime_secret])
@modal.asgi_app()
def openai_api():
    api = FastAPI(
        title="LangChain Academy Qwen OpenAI-Compatible API",
        version="1.0.0",
    )

    def verify_api_key(authorization: str = Header(default="")) -> None:
        expected = os.getenv("COURSE_QWEN_API_KEY", "")
        supplied = authorization.removeprefix("Bearer ").strip()
        if not expected or not hmac.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    @api.get("/health")
    def health():
        return {
            "status": "ok",
            "model": MODEL_ALIAS,
            "provider_model": MODEL_ID,
            "vision": True,
        }

    @api.get("/v1/models", dependencies=[Depends(verify_api_key)])
    def models():
        return {
            "object": "list",
            "data": [{
                "id": MODEL_ALIAS,
                "object": "model",
                "owned_by": "qwen",
            }],
        }

    @api.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
    def chat_completions(payload: dict[str, Any]):
        if payload.get("stream"):
            raise HTTPException(
                status_code=400,
                detail="Streaming is not enabled for this course endpoint.",
            )
        try:
            worker = CourseQwenWorker()
            result = worker.chat_completion.remote(payload)
            return JSONResponse(content=result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Course model request failed")
            raise HTTPException(
                status_code=502,
                detail=f"Qwen inference failed ({type(exc).__name__}).",
            ) from exc

    return api


@app.local_entrypoint()
def smoke_test_course_api():
    """Check basic generation and an actual OpenAI tool-call response."""
    worker = CourseQwenWorker()
    basic = worker.chat_completion.remote({
        "model": MODEL_ALIAS,
        "messages": [{"role": "user", "content": "Reply with exactly COURSE_QWEN_READY."}],
        "temperature": 0,
        "max_tokens": 24,
    })
    content = basic["choices"][0]["message"].get("content") or ""
    if "COURSE_QWEN_READY" not in content:
        raise RuntimeError(f"Basic inference smoke test returned an unexpected answer: {content[:200]!r}")

    tool_result = worker.chat_completion.remote({
        "model": MODEL_ALIAS,
        "messages": [{
            "role": "user",
            "content": "Call lookup_weather for Lagos. Do not answer without calling the tool.",
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Look up weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": 128,
    })
    calls = tool_result["choices"][0]["message"].get("tool_calls") or []
    if not calls or calls[0].get("function", {}).get("name") != "lookup_weather":
        raise RuntimeError(
            "Qwen did not return a parsed OpenAI tool call. "
            "The course travel agent must not be considered ready until this passes."
        )

    # Verify that the checkpoint is loaded with its multimodal pathway enabled.
    # This uses the public sample image from the model card; the course notebook
    # later sends its own screenshot through the same OpenAI-compatible route.
    vision_result = worker.chat_completion.remote({
        "model": MODEL_ALIAS,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg"
                    },
                },
                {"type": "text", "text": "Describe the main subject in five words or fewer."},
            ],
        }],
        "temperature": 0,
        "max_tokens": 48,
    })
    vision_text = vision_result["choices"][0]["message"].get("content") or ""
    if not vision_text.strip():
        raise RuntimeError("Multimodal image smoke test returned an empty completion.")

    status = worker.model_status.remote()
    print(json.dumps({
        "basic_generation": "passed",
        "tool_call": "passed",
        "multimodal_image": "passed",
        "model": status["model"],
        "revision": status["revision"],
        "gpu": status["gpu"],
        "tool_parser": status["tool_parser"],
        "vision": status["vision"],
    }, indent=2))
