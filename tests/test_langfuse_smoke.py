from __future__ import annotations

from contextlib import contextmanager

import pytest

from scripts import langfuse_smoke
from scripts.langfuse_smoke import (
    SMOKE_QUESTION,
    SMOKE_SEARCH_QUERY,
    SMOKE_SOURCE_TEXT,
    SMOKE_SYSTEM_PROMPT,
    run_smoke_test,
)


class FakeSpan:
    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class FakeLangfuseClient:
    def __init__(self, auth_result: bool = True):
        self.auth_result = auth_result
        self.auth_checked = False
        self.flushed = False
        self.observations = []
        self.scores = []
        self.trace_id = "a" * 32

    def get_current_trace_id(self):
        return self.trace_id

    def score_current_trace(self, **kwargs):
        self.scores.append(kwargs)

    def auth_check(self):
        self.auth_checked = True
        return self.auth_result

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        span = FakeSpan()
        self.observations.append({"kwargs": kwargs, "span": span})
        yield span

    def flush(self):
        self.flushed = True


def set_required_credentials(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")


def _by_name(client, name):
    return next(
        item for item in client.observations if item["kwargs"]["name"] == name
    )


def _stub_score_visibility(monkeypatch):
    calls = []

    def verify(base_url, public_key, secret_key, trace_id):
        calls.append((base_url, public_key, secret_key, trace_id))
        return []

    monkeypatch.setattr(langfuse_smoke, "_wait_for_trace_scores", verify)
    return calls


def test_langfuse_smoke_captures_synthetic_llm_search_and_node_content_by_default(monkeypatch):
    set_required_credentials(monkeypatch)
    monkeypatch.delenv("LANGFUSE_TRACE_CONTENT", raising=False)
    client = FakeLangfuseClient()
    score_visibility_calls = _stub_score_visibility(monkeypatch)

    run_smoke_test(client)

    assert score_visibility_calls == [
        ("https://cloud.langfuse.com", "pk-test", "sk-test", client.trace_id)
    ]
    assert client.auth_checked is True
    assert client.flushed is True

    root = _by_name(client, "github-actions.langfuse-content-capture-check")
    assert root["kwargs"]["input"] == {"synthetic_question": SMOKE_QUESTION}
    assert root["kwargs"]["metadata"]["content_capture_enabled"] is True
    assert root["span"].updates[-1]["output"]["synthetic_llm_call_completed"] is True
    assert root["span"].updates[-1]["output"]["synthetic_trace_score_count"] == 2
    assert {score["name"] for score in client.scores} == {
        "github_actions.langfuse_smoke.pipeline.synthetic_llm_completed",
        "github_actions.langfuse_smoke.pipeline.synthetic_search_returned_results",
    }
    assert all(score["data_type"] == "BOOLEAN" for score in client.scores)

    llm = _by_name(client, "llm.completion")
    assert llm["kwargs"]["input"] == {
        "system_prompt": SMOKE_SYSTEM_PROMPT,
        "user_prompt": SMOKE_QUESTION,
    }
    assert llm["span"].updates[-1]["output"].startswith("Synthetic model response")

    search = _by_name(client, "search.web")
    assert search["kwargs"]["input"] == {
        "query": SMOKE_SEARCH_QUERY,
        "max_results": 3,
    }
    search_output = search["span"].updates[-1]["output"]
    assert search_output["results"][0]["raw_content"] == SMOKE_SOURCE_TEXT

    node = _by_name(client, "langfuse_content_capture_smoke_node")
    assert node["kwargs"]["input"]["question"] == SMOKE_QUESTION
    assert node["span"].updates[-1]["output"]["status"] == "completed"


def test_langfuse_smoke_respects_explicit_content_capture_opt_out(monkeypatch):
    set_required_credentials(monkeypatch)
    monkeypatch.setenv("LANGFUSE_TRACE_CONTENT", "false")
    client = FakeLangfuseClient()
    score_visibility_calls = _stub_score_visibility(monkeypatch)

    run_smoke_test(client)

    assert score_visibility_calls == [
        ("https://cloud.langfuse.com", "pk-test", "sk-test", client.trace_id)
    ]
    llm = _by_name(client, "llm.completion")
    assert "input" not in llm["kwargs"]
    assert not llm["span"].updates

    search = _by_name(client, "search.web")
    assert "input" not in search["kwargs"]
    assert not search["span"].updates

    node = _by_name(client, "langfuse_content_capture_smoke_node")
    assert "input" not in node["kwargs"]
    assert not node["span"].updates
    assert len(client.scores) == 2


def test_langfuse_smoke_test_fails_when_required_credentials_are_missing(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY"):
        run_smoke_test(FakeLangfuseClient())


def test_langfuse_smoke_test_fails_when_authentication_is_rejected(monkeypatch):
    set_required_credentials(monkeypatch)

    with pytest.raises(RuntimeError, match="rejected"):
        run_smoke_test(FakeLangfuseClient(auth_result=False))


def test_langfuse_base_url_accepts_dotenv_assignment_value(monkeypatch):
    from research_observability.tracing import normalize_langfuse_base_url

    monkeypatch.setenv("LANGFUSE_BASE_URL", "LANGFUSE_BASE_URL=https://cloud.langfuse.com")

    assert normalize_langfuse_base_url() == "https://cloud.langfuse.com"


def test_langfuse_base_url_accepts_yaml_style_assignment_value(monkeypatch):
    from research_observability.tracing import normalize_langfuse_base_url

    monkeypatch.setenv("LANGFUSE_BASE_URL", "LANGFUSE_BASE_URL: https://cloud.langfuse.com")

    assert normalize_langfuse_base_url() == "https://cloud.langfuse.com"


def test_wait_for_trace_scores_polls_until_both_expected_scores_are_visible(monkeypatch):
    trace_id = "b" * 32
    visible_rows = [
        {
            "name": name,
            "value": True,
            "dataType": "BOOLEAN",
            "subject": {"kind": "trace", "id": trace_id},
        }
        for name in langfuse_smoke.EXPECTED_SMOKE_SCORES
    ]
    responses = iter([[], visible_rows])
    attempts = []

    def fetch_scores(base_url, public_key, secret_key, requested_trace_id):
        attempts.append((base_url, public_key, secret_key, requested_trace_id))
        return next(responses)

    monkeypatch.setattr(langfuse_smoke, "_fetch_trace_scores", fetch_scores)
    monkeypatch.setattr(langfuse_smoke.time, "sleep", lambda _: None)

    result = langfuse_smoke._wait_for_trace_scores(
        "https://cloud.langfuse.com",
        "pk",
        "sk",
        trace_id,
    )

    assert len(attempts) == 2
    assert all(item[3] == trace_id for item in attempts)
    assert {row["name"] for row in result} == langfuse_smoke.EXPECTED_SMOKE_SCORES


def test_wait_for_trace_scores_rejects_score_attached_to_different_trace(monkeypatch):
    trace_id = "c" * 32
    rows = [
        {
            "name": name,
            "value": True,
            "dataType": "BOOLEAN",
            "subject": {"kind": "trace", "id": "d" * 32},
        }
        for name in langfuse_smoke.EXPECTED_SMOKE_SCORES
    ]
    monkeypatch.setattr(langfuse_smoke, "_fetch_trace_scores", lambda *_: rows)

    with pytest.raises(RuntimeError, match="not attached to the expected trace"):
        langfuse_smoke._wait_for_trace_scores(
            "https://cloud.langfuse.com",
            "pk",
            "sk",
            trace_id,
        )

