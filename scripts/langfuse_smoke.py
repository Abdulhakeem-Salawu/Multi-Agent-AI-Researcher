from __future__ import annotations

import os
import sys
from typing import Any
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
