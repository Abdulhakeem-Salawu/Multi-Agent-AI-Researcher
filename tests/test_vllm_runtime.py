from __future__ import annotations

import json

import pytest

from research_core.vllm_runtime import build_qwen35_vllm_command


def _option_value(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


def test_qwen35_vllm_command_uses_awq_text_only_bf16_mtp_configuration():
    command = build_qwen35_vllm_command(
        model_id="axteam/Qwen3.5-4B-AWQ-4bit",
        revision="a" * 40,
    )

    assert command[:3] == [
        "vllm",
        "serve",
        "axteam/Qwen3.5-4B-AWQ-4bit",
    ]
    assert _option_value(command, "--revision") == "a" * 40
    assert _option_value(command, "--dtype") == "bfloat16"
    assert "--language-model-only" in command
    assert "--enable-prefix-caching" in command
    assert _option_value(command, "--reasoning-parser") == "qwen3"

    template_kwargs = json.loads(_option_value(command, "--default-chat-template-kwargs"))
    speculative = json.loads(_option_value(command, "--speculative-config"))
    assert template_kwargs == {"enable_thinking": False}
    assert speculative == {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }


def test_qwen35_vllm_sleep_mode_is_explicitly_opt_in():
    standard = build_qwen35_vllm_command(revision="main")
    snapshot = build_qwen35_vllm_command(revision="main", enable_sleep_mode=True)

    assert "--enable-sleep-mode" not in standard
    assert "--enable-sleep-mode" in snapshot
    assert _option_value(snapshot, "--speculative-config") == _option_value(
        standard, "--speculative-config"
    )


def test_qwen35_vllm_command_accepts_overrides():
    command = build_qwen35_vllm_command(
        revision="main",
        max_model_len=16384,
        max_num_seqs=4,
        speculative_tokens=1,
        gpu_memory_utilization=0.8,
    )

    assert _option_value(command, "--max-model-len") == "16384"
    assert _option_value(command, "--max-num-seqs") == "4"
    assert _option_value(command, "--gpu-memory-utilization") == "0.8"
    assert json.loads(_option_value(command, "--speculative-config"))["num_speculative_tokens"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_id": "Qwen"},
        {"revision": ""},
        {"max_model_len": 4096},
        {"max_num_seqs": 0},
        {"speculative_tokens": 0},
        {"gpu_memory_utilization": 0.99},
    ],
)
def test_qwen35_vllm_command_rejects_invalid_configuration(kwargs):
    configuration = {"revision": "main", **kwargs}
    with pytest.raises(ValueError):
        build_qwen35_vllm_command(**configuration)
