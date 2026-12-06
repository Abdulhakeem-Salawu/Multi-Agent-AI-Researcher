from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from research_core.llm import OpenAICompatibleChatModel
from research_core.vllm_runtime import build_qwen35_vllm_command


class Qwen35VllmJudge:
    """Independent Qwen3.5-4B AWQ judge served by its own vLLM process.

    The evaluator is isolated from the production worker process/container while
    using the same checkpoint and immutable Hugging Face revision. This follows the
    checkpoint's tested vLLM serving path rather than loading the AWQ weights through
    a Transformers path that is not validated for this 4B artifact.
    """

    def __init__(
        self,
        *,
        model_id: str,
        requested_revision: str,
        expected_revision: str,
        hf_token: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        max_model_len: int = 32768,
        max_num_seqs: int = 1,
        speculative_tokens: int = 1,
        gpu_memory_utilization: float = 0.88,
        startup_timeout_seconds: int = 900,
        request_timeout_seconds: float = 300.0,
        log_path: str = "/tmp/qwen35-independent-judge-vllm.log",
    ) -> None:
        if not model_id or "/" not in model_id:
            raise ValueError("model_id must be a Hugging Face repository ID.")
        if not requested_revision or not expected_revision:
            raise ValueError("Both requested and expected immutable model revisions are required.")

        self.model_id = model_id
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}/v1"
        self.log_path = Path(log_path)
        self._log_handle: Any = None
        self.process: subprocess.Popen | None = None

        from huggingface_hub import HfApi

        hf_api = HfApi(token=hf_token)
        info = hf_api.model_info(repo_id=model_id, revision=requested_revision)
        self.resolved_revision = str(getattr(info, "sha", "") or "")
        if not self.resolved_revision:
            raise RuntimeError(f"Could not resolve an immutable Hugging Face revision for {model_id}.")
        if self.resolved_revision != expected_revision:
            raise RuntimeError(
                "Independent evaluator revision mismatch: "
                f"expected production SHA {expected_revision}, loaded Hub SHA {self.resolved_revision}."
            )

        command = build_qwen35_vllm_command(
            model_id=model_id,
            revision=self.resolved_revision,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            speculative_tokens=speculative_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            host=host,
            port=port,
            enable_sleep_mode=False,
        )
        process_env = os.environ.copy()
        process_env["HF_HOME"] = os.getenv("HF_HOME", "/root/.cache/huggingface")
        process_env["VLLM_NO_USAGE_STATS"] = "1"
        if hf_token:
            process_env["HF_TOKEN"] = hf_token

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            command,
            env=process_env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.monotonic() + max(60, startup_timeout_seconds)
        while time.monotonic() < deadline:
            if self._is_healthy():
                break
            if self.process.poll() is not None:
                break
            time.sleep(2)

        if not self._is_healthy():
            exit_code = self.process.poll()
            logs = self._log_tail()
            self.close()
            raise RuntimeError(
                "Independent Qwen3.5 vLLM evaluator did not become healthy "
                f"(exit_code={exit_code}). Last server log lines:\n{logs}"
            )

        self.client = OpenAICompatibleChatModel(
            base_url=self.base_url,
            model=self.model_id,
            timeout=request_timeout_seconds,
            max_tokens=4096,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            },
        )
        self.warmup_client = OpenAICompatibleChatModel(
            base_url=self.base_url,
            model=self.model_id,
            timeout=request_timeout_seconds,
            max_tokens=64,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            },
        )

    def _is_healthy(self) -> bool:
        try:
            response = httpx.get(f"http://{self.host}:{self.port}/health", timeout=2.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def is_healthy(self) -> bool:
        """Report whether this judge's local vLLM server is still responding."""
        return self._is_healthy()

    def _log_tail(self, max_lines: int = 80) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8").splitlines()[-max_lines:])
        except OSError:
            return "The evaluator vLLM process did not create a startup log."

    def warmup(self) -> str:
        """Run a real JSON-only inference before any benchmark question is processed."""
        if not self._is_healthy():
            raise RuntimeError("Independent Qwen3.5 vLLM evaluator became unhealthy before warm-up.")
        result = self.warmup_client.complete(
            "Return JSON only with exactly one key, status, whose value is ok. Do not add explanation.",
            "Run the independent evaluator readiness check.",
            temperature=0.0,
        )
        return result

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """OpenAI-compatible completion; actual vLLM usage is recorded by the caller's context."""
        if not self._is_healthy():
            raise RuntimeError("Independent Qwen3.5 vLLM evaluator is no longer healthy.")
        return self.client.complete(system_prompt, user_prompt, temperature=temperature)

    def close(self) -> None:
        """Terminate this local evaluator server cleanly."""
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
