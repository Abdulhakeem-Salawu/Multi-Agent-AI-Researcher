from __future__ import annotations

from research_core.llm import OpenAICompatibleChatModel


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "A useful answer."}}]}


def test_openai_compatible_adapter_sends_max_tokens_and_extra_body(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured.update(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return FakeResponse()

    monkeypatch.setattr("research_core.llm.httpx.post", fake_post)
    adapter = OpenAICompatibleChatModel(
        "http://127.0.0.1:8000/v1/",
        "axteam/Qwen3.5-4B-AWQ-4bit",
        timeout=180,
        max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    result = adapter.complete("System prompt", "Research question", temperature=0.1)

    assert result == "A useful answer."
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["timeout"] == 180
    assert captured["json"]["model"] == "axteam/Qwen3.5-4B-AWQ-4bit"
    assert captured["json"]["max_tokens"] == 4096
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["json"]["messages"] == [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Research question"},
    ]


def test_openai_compatible_adapter_omits_optional_max_tokens_by_default(monkeypatch):
    captured = {}

    def fake_post(_url, *, headers, json, timeout):
        captured.update(json)
        return FakeResponse()

    monkeypatch.setattr("research_core.llm.httpx.post", fake_post)
    adapter = OpenAICompatibleChatModel("http://localhost:11434/v1", "local-model")

    assert adapter.complete("System", "Question") == "A useful answer."
    assert "max_tokens" not in captured
