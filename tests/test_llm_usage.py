from __future__ import annotations

from typing import Any

from research_core.llm import (
    ModelUsageAccumulator,
    OpenAICompatibleChatModel,
    bind_model_usage_recorder,
)


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


def test_openai_compatible_model_records_actual_vllm_usage(monkeypatch) -> None:
    payload = {
        "id": "chatcmpl-test",
        "model": "axteam/Qwen3.5-4B-AWQ-4bit",
        "choices": [{"message": {"content": "Answer"}}],
        "usage": {
            "prompt_tokens": 123,
            "completion_tokens": 45,
            "total_tokens": 168,
        },
    }
    monkeypatch.setattr(
        "research_core.llm.httpx.post",
        lambda *args, **kwargs: FakeResponse(payload),
    )
    accumulator = ModelUsageAccumulator()
    model = OpenAICompatibleChatModel(
        base_url="http://127.0.0.1:8000/v1",
        model="axteam/Qwen3.5-4B-AWQ-4bit",
    )

    with bind_model_usage_recorder(accumulator.add):
        assert model.complete("system", "question", temperature=0.0) == "Answer"

    usage = accumulator.snapshot()
    assert usage["usage_status"] == "complete"
    assert usage["model_ids"] == ["axteam/Qwen3.5-4B-AWQ-4bit"]
    assert usage["request_count"] == 1
    assert usage["prompt_tokens"] == 123
    assert usage["completion_tokens"] == 45
    assert usage["total_tokens"] == 168
    assert usage["calls"][0]["response_id"] == "chatcmpl-test"
    assert "question" not in str(usage)


def test_missing_vllm_usage_is_not_reported_as_zero_tokens(monkeypatch) -> None:
    payload = {
        "id": "chatcmpl-no-usage",
        "model": "axteam/Qwen3.5-4B-AWQ-4bit",
        "choices": [{"message": {"content": "Answer"}}],
    }
    monkeypatch.setattr(
        "research_core.llm.httpx.post",
        lambda *args, **kwargs: FakeResponse(payload),
    )
    accumulator = ModelUsageAccumulator()
    model = OpenAICompatibleChatModel(
        base_url="http://127.0.0.1:8000/v1",
        model="axteam/Qwen3.5-4B-AWQ-4bit",
    )

    with bind_model_usage_recorder(accumulator.add):
        model.complete("system", "question", temperature=0.0)

    usage = accumulator.snapshot()
    assert usage["usage_status"] == "unavailable"
    assert usage["reported_usage_request_count"] == 0
    assert usage["missing_usage_request_count"] == 1
    assert usage["prompt_tokens"] is None
    assert usage["completion_tokens"] is None
    assert usage["total_tokens"] is None


def test_model_usage_accumulator_combines_parallel_calls() -> None:
    accumulator = ModelUsageAccumulator()
    records = [
        {
            "model_id": "axteam/Qwen3.5-4B-AWQ-4bit",
            "usage_status": "reported",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        for _ in range(8)
    ]
    import threading

    threads = [
        threading.Thread(target=accumulator.add, args=(record,))
        for record in records
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    usage = accumulator.snapshot()
    assert usage["request_count"] == 8
    assert usage["prompt_tokens"] == 80
    assert usage["completion_tokens"] == 40
    assert usage["total_tokens"] == 120
