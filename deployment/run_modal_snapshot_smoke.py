from __future__ import annotations

import json
import time
from time import perf_counter

import modal


APP_NAME = "multi-agent-ai-researcher"
SNAPSHOT_CLASS_NAME = "Qwen35SnapshotSmokeTest"


def main() -> None:
    worker_class = modal.Cls.from_name(APP_NAME, SNAPSHOT_CLASS_NAME)
    worker = worker_class()
    results = []

    # The experimental worker has scaledown_window=5. Waiting 15 seconds after
    # each completed call gives Modal time to scale to zero before the next call.
    for attempt in range(1, 4):
        started = perf_counter()
        result = worker.run_smoke_test.remote()
        elapsed = round(perf_counter() - started, 3)
        if result.get("status") != "ok":
            raise RuntimeError(f"Snapshot smoke test {attempt} returned an unexpected status: {result}")
        item = {
            "attempt": attempt,
            "elapsed_seconds": elapsed,
            **result,
        }
        results.append(item)
        print(json.dumps(item, sort_keys=True), flush=True)
        if attempt < 3:
            time.sleep(15)

    print(
        json.dumps(
            {
                "status": "ok",
                "snapshot_probe_count": len(results),
                "elapsed_seconds": [item["elapsed_seconds"] for item in results],
                "all_restored_inference_passed": all(
                    item.get("post_restore_inference") == "passed" for item in results
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
