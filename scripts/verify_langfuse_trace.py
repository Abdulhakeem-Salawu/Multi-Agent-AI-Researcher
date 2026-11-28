from __future__ import annotations

import base64
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT_NAME = "benchmark.task"
GRAPH_NODES = {
    "intake",
    "planner",
    "researcher",
    "rank_evidence",
    "writer",
    "claim_audit",
    "claim_extraction",
    "claim_verifier",
    "verification_aggregate",
    "gap_planner",
    "report_reviewer",
    "finalize",
}
POLL_SECONDS = 15
MAX_WAIT_SECONDS = 20 * 60


def _base_url() -> str:
    value = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com").strip()
    if value.lower().startswith("export "):
        value = value[7:].strip()
    if value.upper().startswith("LANGFUSE_BASE_URL"):
        key, sep, rest = value.partition("=")
        if sep and key.strip().upper() == "LANGFUSE_BASE_URL":
            value = rest.strip()
        elif ":" in value:
            key, sep, rest = value.partition(":")
            if sep and key.strip().upper() == "LANGFUSE_BASE_URL":
                value = rest.strip()
    value = value.strip().strip("\"'")
    if "://" not in value:
        value = f"https://{value}"
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("LANGFUSE_BASE_URL must be an absolute HTTP(S) URL.")
    return value.rstrip("/")


def _api_get(base_url: str, public_key: str, secret_key: str, params: dict[str, str]) -> dict:
    token = base64.b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode("ascii")
    url = f"{base_url}/api/public/v2/observations?{urlencode(params)}"
    request = Request(
        url,
        headers={
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        # Do not echo response bodies: server errors can contain request context.
        raise RuntimeError(f"Langfuse Observations API returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError("Could not reach the Langfuse Observations API.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError("Langfuse Observations API returned an unexpected response.")
    return payload


def _all_pages(
    base_url: str,
    public_key: str,
    secret_key: str,
    params: dict[str, str],
) -> list[dict]:
    rows: list[dict] = []
    cursor = None
    for _ in range(10):
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = str(cursor)
        page = _api_get(base_url, public_key, secret_key, page_params)
        rows.extend(row for row in page["data"] if isinstance(row, dict))
        cursor = (page.get("meta") or {}).get("cursor")
        if not cursor:
            return rows
    raise RuntimeError("Langfuse returned more than 10 observation pages for one trace query.")


def _find_task_root(
    base_url: str,
    public_key: str,
    secret_key: str,
    run_tag: str,
) -> dict | None:
    now = datetime.now(timezone.utc)
    params = {
        "fromStartTime": (now - timedelta(days=2)).isoformat(),
        "toStartTime": (now + timedelta(minutes=5)).isoformat(),
        "name": ROOT_NAME,
        "fields": "core,basic,metadata",
        "limit": "1000",
    }
    candidates = _all_pages(base_url, public_key, secret_key, params)
    for row in candidates:
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            continue
        if (
            metadata.get("benchmark.run_tag") == run_tag
            and metadata.get("benchmark.dataset_id") == "frames"
        ):
            return row
    return None


def _verify_hierarchy(rows: list[dict], task_root: dict) -> dict:
    root_id = str(task_root.get("id") or "")
    trace_id = str(task_root.get("traceId") or "")
    if not root_id or not trace_id:
        raise RuntimeError("The benchmark.task observation is missing its ID or trace ID.")

    trace_rows = [row for row in rows if str(row.get("traceId") or "") == trace_id]
    roots = [row for row in trace_rows if row.get("name") == ROOT_NAME]
    if len(roots) != 1 or str(roots[0].get("id")) != root_id:
        raise RuntimeError(
            f"Expected one benchmark.task root in trace {trace_id}; found {len(roots)}."
        )
    if roots[0].get("parentObservationId"):
        raise RuntimeError("benchmark.task is not a physical root observation.")

    graph_children = [
        row
        for row in trace_rows
        if row.get("name") in GRAPH_NODES
        and str(row.get("parentObservationId") or "") == root_id
    ]
    graph_ids = {str(row.get("id")) for row in graph_children if row.get("id")}
    if not graph_children:
        raise RuntimeError("No LangGraph node observations are direct children of benchmark.task.")

    searches = [
        row
        for row in trace_rows
        if row.get("name") == "search.web"
        and str(row.get("parentObservationId") or "") in graph_ids
    ]
    if not searches:
        raise RuntimeError("No search.web observation is nested under a LangGraph node.")

    generations = [row for row in trace_rows if row.get("name") == "llm.completion"]
    agent_generations = [
        row
        for row in generations
        if str(row.get("parentObservationId") or "") in graph_ids
    ]
    evaluator_generations = [
        row
        for row in generations
        if str(row.get("parentObservationId") or "") == root_id
    ]
    if not agent_generations:
        raise RuntimeError("No agent llm.completion observation is nested under a graph node.")
    if not evaluator_generations:
        raise RuntimeError("No evaluator llm.completion observation is nested under benchmark.task.")

    return {
        "trace_id": trace_id,
        "task_observation_id": root_id,
        "task_id": (task_root.get("metadata") or {}).get("benchmark.task_id"),
        "observation_count": len(trace_rows),
        "graph_node_children": sorted({str(row.get("name")) for row in graph_children}),
        "search_observations_nested_under_graph": len(searches),
        "agent_generations_nested_under_graph": len(agent_generations),
        "evaluator_generations_nested_under_task": len(evaluator_generations),
        "trace_structure": [
            {
                "name": row.get("name"),
                "id": row.get("id"),
                "parent_observation_id": row.get("parentObservationId"),
            }
            for row in trace_rows
        ],
    }


def verify_trace(run_tag: str) -> dict:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        raise RuntimeError("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required.")
    if not run_tag.strip():
        raise ValueError("A non-empty benchmark run tag is required.")

    base_url = _base_url()
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        root = _find_task_root(base_url, public_key, secret_key, run_tag)
        if root is not None:
            now = datetime.now(timezone.utc)
            params = {
                "fromStartTime": (now - timedelta(days=2)).isoformat(),
                "toStartTime": (now + timedelta(minutes=5)).isoformat(),
                "traceId": str(root["traceId"]),
                "fields": "core,basic,metadata,model",
                "limit": "1000",
            }
            observations = _all_pages(base_url, public_key, secret_key, params)
            summary = _verify_hierarchy(observations, root)
            print("LANGFUSE_TRACE_HIERARCHY_VERIFIED")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return summary
        print(f"Langfuse trace not visible yet for run tag {run_tag}; poll {attempt}.")
        time.sleep(POLL_SECONDS)

    raise TimeoutError(
        f"No benchmark.task trace for run tag {run_tag} became visible within "
        f"{MAX_WAIT_SECONDS // 60} minutes."
    )


def main() -> int:
    run_tag = os.getenv("LANGFUSE_EXPECTED_RUN_TAG", "").strip()
    try:
        verify_trace(run_tag)
    except Exception as exc:  # noqa: BLE001 - CLI reports verification failures without exposing payloads.
        print(f"Langfuse trace verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
