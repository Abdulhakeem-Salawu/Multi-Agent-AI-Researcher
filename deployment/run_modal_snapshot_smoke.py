from __future__ import annotations

import json
import time

APP_NAME = "multi-agent-ai-researcher"
SNAPSHOT_CLASS_NAME = "Qwen35SnapshotSmokeTest"


def main() -> None:
    import modal

    worker_class = modal.Cls.from_name(APP_NAME, SNAPSHOT_CLASS_NAME)
    worker = worker_class()
    results = []

    # single_use_containers=True forces a new container for every input.
    # Each worker reports both a per-container UUID and its snapshot-generation
    # UUID, allowing us to distinguish real snapshot restores from warm reuse.
    for attempt in range(1, 6):
        started = time.perf_counter()
        result = worker.run_smoke_test.remote()
        elapsed = round(time.perf_counter() - started, 3)
        if result.get("status") != "ok":
            raise RuntimeError(f"Snapshot smoke test {attempt} returned an unexpected status: {result}")
        item = {
            "attempt": attempt,
            "probe_kind": "single_use_container_snapshot_restore",
            "elapsed_seconds": elapsed,
            **result,
        }
        results.append(item)
        print(json.dumps(item, sort_keys=True), flush=True)

    container_ids = [item.get("container_instance_id") for item in results]
    snapshot_ids = {item.get("snapshot_generation_id") for item in results}
    if len(set(container_ids)) != len(results) or None in container_ids:
        raise RuntimeError(
            "Cold-start isolation failed: expected a distinct, non-empty container ID for every probe."
        )
    if len(snapshot_ids) != 1 or None in snapshot_ids:
        raise RuntimeError(
            "Snapshot generation changed between probes; the run did not consistently restore one snapshot."
        )
    if not all(item.get("snapshot_restore") == "passed" for item in results):
        raise RuntimeError("At least one probe did not pass the snapshot-restore check.")
    if not all(item.get("post_restore_inference") == "passed" for item in results):
        raise RuntimeError("At least one restored container failed its inference smoke test.")

    print(
        json.dumps(
            {
                "status": "ok",
                "snapshot_probe_count": len(results),
                "distinct_container_count": len(set(container_ids)),
                "snapshot_generation_id": next(iter(snapshot_ids)),
                "container_instance_ids": container_ids,
                "snapshot_wake_seconds": [item.get("snapshot_wake_seconds") for item in results],
                "elapsed_seconds": [item["elapsed_seconds"] for item in results],
                "all_distinct_containers_restored_same_snapshot": True,
                "all_restored_inference_passed": True,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
