from __future__ import annotations

import base64
import json
import os
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from unittest.mock import patch

from research_core.schemas import SearchHit
from research_observability.instrumentation import InstrumentedChatModel, InstrumentedSearchProvider
from research_observability.tracing import (
    flush_telemetry,
    instrument_node,
    observation,
    score_current_trace_metrics,
    trace_content_enabled,
)

REQUIRED_ENV_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
SMOKE_QUESTION = "Synthetic Langfuse content-capture smoke question; no user data."
SMOKE_SYSTEM_PROMPT = "Synthetic system prompt used only to verify Langfuse content capture."
SMOKE_SEARCH_QUERY = "Synthetic search query for Langfuse telemetry verification."
SMOKE_SOURCE_TEXT = (
    "Synthetic source passage used only to verify that retrieved evidence appears in Langfuse."
)

SCORE_POLL_INTERVAL_SECONDS = 10
SCORE_VISIBILITY_TIMEOUT_SECONDS = 180
EXPECTED_SMOKE_SCORES = {
    "github_actions.langfuse_smoke.pipeline.synthetic_llm_completed",
    "github_actions.langfuse_smoke.pipeline.synthetic_search_returned_results",
}


class _SmokeLLM:
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        del system_prompt, user_prompt, temperature
        return "Synthetic model response used only for Langfuse content-capture verification."


class _SmokeSearch:
    def search(self, query: str, max_results: int = 8) -> list[SearchHit]:
        del query
        return [
            SearchHit(
                title="Synthetic Langfuse test source",
                url="https://example.org/langfuse-content-capture-test",
                content="Synthetic search result snippet.",
                raw_content=SMOKE_SOURCE_TEXT,
                score=0.99,
                published_date="2026-11-28",
            )
        ][:max_results]




def _fetch_trace_scores(
    base_url: str,
    public_key: str,
    secret_key: str,
    trace_id: str,
) -> list[dict[str, Any]]:
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    params = urlencode({"traceId": trace_id, "fields": "details,subject", "limit": "100"})
    request = Request(
        f"{base_url.rstrip('/')}/api/public/v3/scores?{params}",
        headers={"Authorization": f"Basic {token}", "Accept": "application/json"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"Langfuse Scores API returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError("Could not reach the Langfuse Scores API.") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise TypeError("Langfuse Scores API returned an unexpected response.")
    return [row for row in payload["data"] if isinstance(row, dict)]


def _wait_for_trace_scores(
    base_url: str,
    public_key: str,
    secret_key: str,
    trace_id: str,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + SCORE_VISIBILITY_TIMEOUT_SECONDS
    attempt = 0
    while True:
        attempt += 1
        rows = _fetch_trace_scores(base_url, public_key, secret_key, trace_id)
        matching = {
            str(row.get("name")): row
            for row in rows
            if str(row.get("name")) in EXPECTED_SMOKE_SCORES
        }
        if EXPECTED_SMOKE_SCORES.issubset(matching):
            for name, row in matching.items():
                subject = row.get("subject")
                if not isinstance(subject, dict):
                    raise RuntimeError(f"Langfuse score {name} has no subject details.")
                if subject.get("kind") != "trace" or str(subject.get("id")) != trace_id:
                    raise RuntimeError(f"Langfuse score {name} is not attached to the expected trace.")
                if row.get("dataType") != "BOOLEAN" or row.get("value") is not True:
                    raise RuntimeError(f"Langfuse score {name} has an unexpected type or value.")
            print(
                "LANGFUSE_TRACE_SCORES_VERIFIED "
                + json.dumps(
                    {
                        "trace_id": trace_id,
                        "score_names": sorted(matching),
                        "score_count": len(matching),
                        "attempts": attempt,
                    }
                )
            )
            return [matching[name] for name in sorted(matching)]

        if time.monotonic() >= deadline:
            missing = sorted(EXPECTED_SMOKE_SCORES - set(matching))
            raise TimeoutError(
                "Langfuse did not expose all synthetic trace scores before the deadline; "
                f"missing {len(missing)} expected scores."
            )
        time.sleep(SCORE_POLL_INTERVAL_SECONDS)

def run_smoke_test(client: Any | None = None) -> None:
    missing = [name for name in REQUIRED_ENV_VARS if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Missing GitHub Actions environment variables: " + ", ".join(missing)
        )

    from research_observability.tracing import normalize_langfuse_base_url

    normalize_langfuse_base_url()

    if client is None:
        try:
            from langfuse import get_client
        except ImportError as exc:
            raise RuntimeError(
                'Langfuse SDK is not installed. Install with: pip install -e ".[observability]"'
            ) from exc
        client = get_client()

    if not client.auth_check():
        raise RuntimeError("Langfuse rejected the configured API credentials.")

    content_capture = trace_content_enabled()
    metadata = {
        "source": "github-actions",
        "branch": os.getenv("GITHUB_REF_NAME", "local"),
        "content_capture_enabled": content_capture,
        "test_kind": "synthetic_content_capture",
    }

    # Reuse the authenticated client for the application's actual instrumentation.
    # The test data below is synthetic and contains no real research question or source text.
    from research_observability import tracing

    with patch.object(tracing, "get_langfuse_client", return_value=client):
        with observation(
            "github-actions.langfuse-content-capture-check",
            metadata=metadata,
            input={"synthetic_question": SMOKE_QUESTION},
        ) as root_span:
            trace_id = client.get_current_trace_id()
            if not trace_id:
                raise RuntimeError("Langfuse did not expose the active smoke-test trace ID.")
            answer = InstrumentedChatModel(
                _SmokeLLM(),
                model_name="langfuse-content-capture-smoke-model",
            ).complete(
                SMOKE_SYSTEM_PROMPT,
                SMOKE_QUESTION,
                temperature=0.0,
            )
            hits = InstrumentedSearchProvider(
                _SmokeSearch(),
                provider_name="synthetic",
            ).search(SMOKE_SEARCH_QUERY, max_results=3)
            node = instrument_node(
                "langfuse_content_capture_smoke_node",
                lambda state: {
                    "status": "completed",
                    "question": state["question"],
                    "answer": state["answer"],
                    "source_count": state["source_count"],
                },
            )
            node_output = node(
                {
                    "question": SMOKE_QUESTION,
                    "answer": answer,
                    "source_count": len(hits),
                }
            )
            score_count = score_current_trace_metrics(
                {
                    "pipeline": {
                        "synthetic_llm_completed": bool(answer),
                        "synthetic_search_returned_results": len(hits) > 0,
                    }
                },
                prefix="github_actions.langfuse_smoke",
                comment="Synthetic-only connectivity and trace-score smoke test.",
                metadata=metadata,
            )
            if score_count != 2:
                raise RuntimeError(
                    f"Expected 2 synthetic Langfuse trace scores to be queued; received {score_count}."
                )
            if hasattr(root_span, "update"):
                root_span.update(
                    output={
                        "status": "connected",
                        "authentication": "passed",
                        "content_capture_enabled": content_capture,
                        "synthetic_llm_call_completed": bool(answer),
                        "synthetic_search_results": len(hits),
                        "synthetic_graph_node_status": node_output["status"],
                        "synthetic_trace_score_count": score_count,
                    }
                )

        flush_telemetry()

    _wait_for_trace_scores(
        os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com").rstrip("/"),
        os.environ["LANGFUSE_PUBLIC_KEY"].strip(),
        os.environ["LANGFUSE_SECRET_KEY"].strip(),
        trace_id,
    )

    mode = "full synthetic inputs/outputs" if content_capture else "metadata-only (explicit opt-out)"
    print(
        "Langfuse authentication succeeded; flushed synthetic LLM, search and "
        f"graph-node traces and 2 synthetic trace scores ({mode})."
    )


def main() -> int:
    try:
        run_smoke_test()
    except Exception as exc:  # noqa: BLE001 - CLI converts connectivity failures into a nonzero exit.
        print(f"Langfuse smoke test failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
