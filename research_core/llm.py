from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

import httpx

_ModelUsageRecorder = Callable[[dict[str, Any]], None]
_model_usage_recorder: ContextVar[_ModelUsageRecorder | None] = ContextVar(
    "research_model_usage_recorder",
    default=None,
)


@contextmanager
def bind_model_usage_recorder(recorder: _ModelUsageRecorder) -> Iterator[None]:
    """Bind a per-request usage collector across LangGraph's propagated task contexts."""
    token = _model_usage_recorder.set(recorder)
    try:
        yield
    finally:
        _model_usage_recorder.reset(token)


def record_model_usage(record: dict[str, Any]) -> None:
    """Record token usage without retaining prompts, responses, or user content."""
    recorder = _model_usage_recorder.get()
    if recorder is not None:
        recorder(dict(record))


class ModelUsageAccumulator:
    """Thread-safe per-request accumulator for actual model-reported/tokenized usage."""

    def __init__(self, *, max_call_records: int = 200) -> None:
        self._lock = threading.Lock()
        self._max_call_records = max_call_records
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._reported_calls = 0
        self._missing_usage_calls = 0
        self._calls: list[dict[str, Any]] = []
        self._model_ids: set[str] = set()

    def add(self, record: dict[str, Any]) -> None:
        model_id = str(record.get("model_id") or "unknown")
        usage_status = str(record.get("usage_status") or "missing")
        with self._lock:
            self._model_ids.add(model_id)
            if usage_status == "reported":
                prompt = record.get("prompt_tokens")
                completion = record.get("completion_tokens")
                total = record.get("total_tokens")
                if all(type(value) is int and value >= 0 for value in (prompt, completion, total)):
                    self._prompt_tokens += prompt
                    self._completion_tokens += completion
                    self._total_tokens += total
                    self._reported_calls += 1
                else:
                    self._missing_usage_calls += 1
                    usage_status = "invalid"
            else:
                self._missing_usage_calls += 1
            if len(self._calls) < self._max_call_records:
                safe = {
                    key: value
                    for key, value in record.items()
                    if key not in {"prompt", "completion", "messages", "content", "response_text"}
                }
                safe["usage_status"] = usage_status
                self._calls.append(safe)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._reported_calls and not self._missing_usage_calls:
                status = "complete"
            elif self._reported_calls:
                status = "partial"
            else:
                status = "unavailable"
            return {
                "usage_status": status,
                "usage_source": "vllm_chat_completion_usage_or_transformers_token_ids",
                "model_ids": sorted(self._model_ids),
                "request_count": self._reported_calls + self._missing_usage_calls,
                "reported_usage_request_count": self._reported_calls,
                "missing_usage_request_count": self._missing_usage_calls,
                "prompt_tokens": self._prompt_tokens if self._reported_calls else None,
                "completion_tokens": self._completion_tokens if self._reported_calls else None,
                "total_tokens": self._total_tokens if self._reported_calls else None,
                "calls": list(self._calls),
                "call_records_truncated": self._reported_calls + self._missing_usage_calls > len(self._calls),
            }


class ChatModel(Protocol):
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str: ...


class OpenAICompatibleChatModel:
    """Adapter for Ollama, vLLM, LM Studio and hosted OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 45.0,
        max_tokens: int | None = None,
        extra_body: dict[str, object] | None = None,
    ) -> None:
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive when provided.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        payload.update(self.extra_body)
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        started = time.perf_counter()
        response.raise_for_status()
        payload = response.json()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        content = payload["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("The chat completion endpoint returned non-text content.")
        usage = payload.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
            if (
                type(prompt_tokens) is int and prompt_tokens >= 0
                and type(completion_tokens) is int and completion_tokens >= 0
                and type(total_tokens) is int and total_tokens >= 0
            ):
                record_model_usage({
                    "model_id": str(payload.get("model") or self.model),
                    "usage_status": "reported",
                    "usage_source": "vllm_chat_completion_usage",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "request_duration_ms": elapsed_ms,
                    "response_id": payload.get("id"),
                })
            else:
                record_model_usage({
                    "model_id": str(payload.get("model") or self.model),
                    "usage_status": "invalid",
                    "usage_source": "vllm_chat_completion_usage",
                    "request_duration_ms": elapsed_ms,
                    "response_id": payload.get("id"),
                })
        else:
            record_model_usage({
                "model_id": str(payload.get("model") or self.model),
                "usage_status": "missing",
                "usage_source": "vllm_chat_completion_usage",
                "request_duration_ms": elapsed_ms,
                "response_id": payload.get("id"),
            })
        return content



class TransformersQwen3ChatModel:
    """Run a Hugging Face Transformers chat model inside a GPU worker.

    Qwen3's thinking mode is disabled by default to return concise final content
    for the existing agent and JSON-oriented benchmark evaluators.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-1.7B",
        *,
        revision: str = "main",
        hf_token: str | None = None,
        max_new_tokens: int = 4096,
        max_input_tokens: int = 24576,
        enable_thinking: bool = False,
    ) -> None:
        import threading

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not model_id or "/" not in model_id:
            raise ValueError("model_id must be a Hugging Face repository ID such as Qwen/Qwen3-1.7B.")
        if max_new_tokens < 1 or max_input_tokens < 1:
            raise ValueError("Token limits must be positive.")

        # Resolve mutable refs (for example, "main") to an immutable commit
        # before loading any files. Both tokenizer and weights must use this SHA.
        from huggingface_hub import HfApi

        model_info = HfApi(token=hf_token).model_info(
            repo_id=model_id,
            revision=revision,
        )
        resolved_revision = getattr(model_info, "sha", None)
        if not isinstance(resolved_revision, str) or not resolved_revision:
            raise RuntimeError(
                f"Could not resolve an immutable Hugging Face commit for {model_id}@{revision}."
            )

        hf_kwargs: dict[str, str] = {"revision": resolved_revision}
        if hf_token:
            hf_kwargs["token"] = hf_token

        self.model_id = model_id
        self.requested_revision = revision
        self.resolved_revision = resolved_revision
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.enable_thinking = enable_thinking
        self._torch = torch
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **hf_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
            **hf_kwargs,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        # Keep the Hub-resolved SHA as the authoritative revision. Transformers
        # may omit _commit_hash for some cached/offline loading paths.

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        generation: dict[str, object] = {
            "max_new_tokens": self.max_new_tokens,
            "use_cache": True,
            "repetition_penalty": 1.05,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation.update({
                "do_sample": True,
                "temperature": max(0.05, float(temperature)),
                "top_p": 0.8,
                "top_k": 20,
            })
        else:
            generation["do_sample"] = False

        with self._lock, self._torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generation)

        prompt_tokens = inputs["input_ids"].shape[-1]
        new_tokens = output_ids[0][prompt_tokens:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError(f"{self.model_id} returned an empty completion.")
        return answer



class TransformersQwen35ChatModel:
    """Text-only Qwen3.5 chat adapter with immutable Hub revision and token accounting.

    Uses the checkpoint's native compressed-tensors/AWQ weights through Transformers.
    It is intended for the separately executed automated evaluation-judge role.
    """

    def __init__(
        self,
        model_id: str = "axteam/Qwen3.5-4B-AWQ-4bit",
        *,
        revision: str = "main",
        hf_token: str | None = None,
        max_new_tokens: int = 1536,
        max_input_tokens: int = 20000,
        enable_thinking: bool = False,
    ) -> None:
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if not model_id or "/" not in model_id:
            raise ValueError("model_id must be a Hugging Face repository ID.")
        if max_new_tokens < 1 or max_input_tokens < 1:
            raise ValueError("Token limits must be positive.")

        model_info = HfApi(token=hf_token).model_info(repo_id=model_id, revision=revision)
        resolved_revision = getattr(model_info, "sha", None)
        if not isinstance(resolved_revision, str) or not resolved_revision:
            raise RuntimeError(f"Could not resolve an immutable Hugging Face commit for {model_id}@{revision}.")

        hf_kwargs: dict[str, str] = {"revision": resolved_revision}
        if hf_token:
            hf_kwargs["token"] = hf_token

        self.model_id = model_id
        self.requested_revision = revision
        self.resolved_revision = resolved_revision
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.enable_thinking = enable_thinking
        self._torch = torch
        self._lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(model_id, **hf_kwargs)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            device_map="auto",
            low_cpu_mem_usage=True,
            **hf_kwargs,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
            enable_thinking=self.enable_thinking,
        )
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        input_ids = inputs.get("input_ids")
        if input_ids is None:
            raise RuntimeError("Qwen3.5 processor did not return input_ids.")
        prompt_tokens = int(input_ids.shape[-1])
        generation: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "use_cache": True,
        }
        if temperature > 0:
            generation.update({
                "do_sample": True,
                "temperature": max(0.05, float(temperature)),
                "top_p": 0.8,
                "top_k": 20,
            })
        else:
            generation["do_sample"] = False

        started = time.perf_counter()
        with self._lock, self._torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generation)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        new_tokens = output_ids[0][prompt_tokens:]
        completion_tokens = int(new_tokens.shape[-1])
        answer = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError(f"{self.model_id} returned an empty completion.")
        record_model_usage({
            "model_id": self.model_id,
            "usage_status": "reported",
            "usage_source": "transformers_token_ids",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "request_duration_ms": elapsed_ms,
            "model_revision": self.resolved_revision,
        })
        return answer
