from __future__ import annotations

import builtins
import json
import os
import time

APP_NAME = "multi-agent-ai-researcher"
SNAPSHOT_CLASS_NAME = "Qwen35SnapshotSmokeTest"
PROBE_TIMEOUT_SECONDS = 12 * 60
HEARTBEAT_SECONDS = 15


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def inspect_existing_call(modal, function_call_id: str) -> None:
    """Read retained logs and execution-graph state without allocating a GPU."""
    emit("inspect_existing_function_call", function_call_id=function_call_id)
    call = modal.FunctionCall.from_id(function_call_id)

    try:
        graph = call.get_call_graph()
        emit(
            "modal_call_graph",
            function_call_id=function_call_id,
            nodes=[
                {
                    "input_id": getattr(node, "input_id", None),
                    "function_name": getattr(node, "function_name", None),
                    "module_name": getattr(node, "module_name", None),
                    "status": str(getattr(node, "status", "unknown")),
                }
                for node in graph
            ],
        )
    except (modal.exception.Error, builtins.TimeoutError) as exc:
        emit(
            "modal_call_graph_unavailable",
            function_call_id=function_call_id,
            error_type=type(exc).__name__,
            message=str(exc),
        )

    try:
        entries = list(call.logs.tail(entries=100))
        emit(
            "modal_call_logs",
            function_call_id=function_call_id,
            count=len(entries),
            entries=[
                {
                    "timestamp": str(getattr(entry, "timestamp", "")),
                    "source": str(getattr(entry, "source", "")),
                    "message": str(getattr(entry, "message", "")).rstrip(),
                }
                for entry in entries
            ],
        )
    except modal.exception.Error as exc:
        emit(
            "modal_call_logs_unavailable",
            function_call_id=function_call_id,
            error_type=type(exc).__name__,
            message=str(exc),
        )

    try:
        result = call.get(timeout=0)
        emit("modal_call_result_available", function_call_id=function_call_id, result=result)
    except (builtins.TimeoutError, modal.exception.TimeoutError):
        emit("modal_call_result_not_available", function_call_id=function_call_id)
    except modal.exception.Error as exc:
        emit(
            "modal_call_result_error",
            function_call_id=function_call_id,
            error_type=type(exc).__name__,
            message=str(exc),
        )


def inspect_existing_calls(modal) -> bool:
    call_ids = [
        item.strip()
        for item in os.getenv("MODAL_INSPECT_FUNCTION_CALL_IDS", "").split(",")
        if item.strip()
    ]
    if not call_ids:
        return False

    for function_call_id in call_ids:
        try:
            inspect_existing_call(modal, function_call_id)
        except modal.exception.Error as exc:
            emit(
                "modal_call_inspection_failed",
                function_call_id=function_call_id,
                error_type=type(exc).__name__,
                message=str(exc),
            )
    return True


def main() -> None:
    import modal

    if inspect_existing_calls(modal):
        emit("diagnostic_complete", gpu_probe_started=False)
        return

    emit("lookup_snapshot_class", app=APP_NAME, class_name=SNAPSHOT_CLASS_NAME)
    worker_class = modal.Cls.from_name(APP_NAME, SNAPSHOT_CLASS_NAME)
    worker = worker_class()

    emit("spawn_snapshot_probe")
    started = time.monotonic()
    call = worker.run_smoke_test.spawn()
    call_id = getattr(call, "object_id", None)
    emit("snapshot_probe_enqueued", function_call_id=call_id)

    deadline = started + PROBE_TIMEOUT_SECONDS
    next_heartbeat = started + HEARTBEAT_SECONDS

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            emit(
                "snapshot_probe_timeout",
                timeout_seconds=PROBE_TIMEOUT_SECONDS,
                elapsed_seconds=round(time.monotonic() - started, 2),
                function_call_id=call_id,
            )
            try:
                call.cancel(terminate_containers=True)
                emit("snapshot_probe_cancel_requested", function_call_id=call_id)
            except modal.exception.Error as exc:
                emit(
                    "snapshot_probe_cancel_error",
                    error_type=type(exc).__name__,
                    function_call_id=call_id,
                )
            raise TimeoutError(
                f"Modal snapshot probe did not finish within {PROBE_TIMEOUT_SECONDS} seconds."
            )

        try:
            result = call.get(timeout=0)
        except (builtins.TimeoutError, modal.exception.TimeoutError):
            now = time.monotonic()
            if now >= next_heartbeat:
                emit(
                    "snapshot_probe_waiting",
                    elapsed_seconds=round(now - started, 2),
                    remaining_seconds=round(max(0, deadline - now), 2),
                    function_call_id=call_id,
                )
                next_heartbeat = now + HEARTBEAT_SECONDS
            time.sleep(min(2.0, max(0.1, deadline - now)))
            continue

        elapsed = round(time.monotonic() - started, 3)
        if not isinstance(result, dict) or result.get("status") != "ok":
            raise RuntimeError(f"Snapshot smoke test returned an unexpected result: {result!r}")

        required_fields = (
            "snapshot_generation_id",
            "container_instance_id",
            "snapshot_wake_seconds",
        )
        missing = [field for field in required_fields if result.get(field) in (None, "")]
        if missing:
            raise RuntimeError(
                "Snapshot smoke test omitted required evidence fields: " + ", ".join(missing)
            )
        if result.get("snapshot_restore") != "passed":
            raise RuntimeError("Snapshot restore was not explicitly marked as passed.")
        if result.get("post_restore_inference") != "passed":
            raise RuntimeError("Post-restore inference was not explicitly marked as passed.")

        emit(
            "snapshot_probe_succeeded",
            probe_count=1,
            elapsed_seconds=elapsed,
            **result,
        )
        emit(
            "snapshot_probe_summary",
            status="ok",
            snapshot_probe_count=1,
            container_instance_id=result["container_instance_id"],
            snapshot_generation_id=result["snapshot_generation_id"],
            snapshot_wake_seconds=result["snapshot_wake_seconds"],
            total_elapsed_seconds=elapsed,
            post_restore_inference="passed",
            fast_boot="disabled",
            eager_mode="disabled",
        )
        return


if __name__ == "__main__":
    main()
