from __future__ import annotations

import json
from typing import Any

import modal

PROGRESS_STORE_NAME = "multi-agent-ai-research-progress"
app = modal.App("multi-agent-ai-research-progress-diagnostic-lite")
image = modal.Image.debian_slim(python_version="3.11").pip_install("modal>=1.6.4,<2.0.0")


@app.function(image=image, timeout=120, cpu=1, memory=2048)
def inspect_progress() -> dict[str, Any]:
    store = modal.Dict.from_name(PROGRESS_STORE_NAME)
    rows = []
    for key, value in store.items():
        request_id = str(key)
        if not request_id.startswith("frames-"):
            continue
        if not isinstance(value, dict):
            continue
        events = value.get("events") or []
        rows.append({
            "request_id": request_id,
            "status": value.get("status"),
            "stage": value.get("stage"),
            "updated_at": value.get("updated_at"),
            "event_count": len(events),
            "first_event_type": events[0].get("type") if events and isinstance(events[0], dict) else None,
            "last_event_type": events[-1].get("type") if events and isinstance(events[-1], dict) else None,
            "event_types": [
                str(event.get("type"))
                for event in events
                if isinstance(event, dict) and event.get("type")
            ],
            "timings": value.get("timings") or {},
        })
    return {
        "matching_request_count": len(rows),
        "requests": sorted(rows, key=lambda row: row["updated_at"] or ""),
    }


@app.local_entrypoint()
def main() -> None:
    result = inspect_progress.remote()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
