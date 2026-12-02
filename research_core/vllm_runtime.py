from __future__ import annotations

import json

DEFAULT_QWEN35_AWQ_MODEL = "axteam/Qwen3.5-4B-AWQ-4bit"


def build_qwen35_vllm_command(
    *,
    model_id: str = DEFAULT_QWEN35_AWQ_MODEL,
    revision: str,
    max_model_len: int = 32768,
    max_num_seqs: int = 8,
    speculative_tokens: int = 1,
    gpu_memory_utilization: float = 0.88,
    host: str = "127.0.0.1",
    port: int = 8000,
    enable_sleep_mode: bool = False,
) -> list[str]:
    """Build a text-only vLLM command for Qwen3.5 AWQ INT4 with its BF16 MTP head."""
    if not model_id or "/" not in model_id or any(char.isspace() for char in model_id):
        raise ValueError("model_id must be a valid Hugging Face repository ID.")
    if not revision or any(char.isspace() for char in revision):
        raise ValueError("revision must be a non-empty branch, tag or commit SHA.")
    if not 8192 <= max_model_len <= 262144:
        raise ValueError("max_model_len must be between 8192 and 262144.")
    if not 1 <= max_num_seqs <= 64:
        raise ValueError("max_num_seqs must be between 1 and 64.")
    if not 1 <= speculative_tokens <= 5:
        raise ValueError("speculative_tokens must be between 1 and 5.")
    if not 0.5 <= gpu_memory_utilization <= 0.95:
        raise ValueError("gpu_memory_utilization must be between 0.5 and 0.95.")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535.")

    command = [
        "vllm",
        "serve",
        model_id,
        "--revision",
        revision,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:g}",
        "--language-model-only",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
        "--enable-prefix-caching",
        "--speculative-config",
        json.dumps(
            {
                "method": "mtp",
                "num_speculative_tokens": speculative_tokens,
            }
        ),
    ]
    if enable_sleep_mode:
        command.append("--enable-sleep-mode")
    return command
