from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

PROGRESS_STORE_NAME = "multi-agent-ai-research-progress"
VOLUME_NAME = "multi-agent-ai-research-benchmarks"
VOLUME_ROOT = Path("/mnt/research-benchmarks")
app = modal.App("multi-agent-ai-research-progress-diagnostic-lite")
image = modal.Image.debian_slim(python_version="3.11").pip_install("modal>=1.6.4,<2.0.0")


benchmark_volume = modal.Volume.from_name(VOLUME_NAME)


@app.function(
    image=image,
    timeout=120,
    cpu=1,
    memory=2048,
    volumes={str(VOLUME_ROOT): benchmark_volume},
)
def inspect_progress() -> dict[str, Any]:
    store = modal.Dict.from_name(PROGRESS_STORE_NAME)
    benchmark_volume.reload()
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
            "worker_runtime": value.get("worker_runtime") or {},
            "production_model": value.get("production_model"),
            "production_model_usage": value.get("production_model_usage"),
            "production_model_cost": value.get("production_model_cost"),
        })
    pilot_dirs = []
    frames_runs = VOLUME_ROOT / "runs" / "frames"
    if frames_runs.is_dir():
        for run_dir in sorted(frames_runs.iterdir()):
            if not run_dir.is_dir():
                continue
            files = {}
            prediction_rows = []
            run_manifest = {}
            for name in (
                "run_manifest.json",
                "dataset_manifest.json",
                "predictions.jsonl",
                "summary.json",
            ):
                path = run_dir / name
                if path.is_file():
                    files[name] = {
                        "size_bytes": path.stat().st_size,
                        "line_count": sum(1 for _ in path.open("r", encoding="utf-8"))
                        if name.endswith(".jsonl") else None,
                    }
                    if name == "run_manifest.json":
                        try:
                            run_manifest = json.loads(path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            run_manifest = {"parse_error": True}
                    if name == "predictions.jsonl":
                        try:
                            with path.open("r", encoding="utf-8") as handle:
                                for line in handle:
                                    if not line.strip():
                                        continue
                                    row = json.loads(line)
                                    metrics = row.get("metrics") or {}
                                    production_model = metrics.get("production_model") or {}
                                    production_usage = metrics.get("production_model_usage") or {}
                                    production_cost = metrics.get("production_model_cost") or {}
                                    answer_metrics = metrics.get("end_to_end_answer") or {}
                                    judge_metrics = metrics.get("independent_judge") or {}
                                    extraction = row.get("answer_extraction") or {}
                                    evaluator_usage = extraction.get("judge_usage") or {}
                                    prediction_rows.append({
                                        "task_id": row.get("task_id"),
                                        "status": row.get("status"),
                                        "evaluation_status": row.get("evaluation_status"),
                                        "exact_match": answer_metrics.get("exact_match"),
                                        "token_f1": answer_metrics.get("token_f1"),
                                        "answer_verdict": judge_metrics.get("answer_verdict"),
                                        "factual_correctness_score": judge_metrics.get("factual_correctness_score"),
                                        "faithfulness_score": judge_metrics.get("faithfulness_score"),
                                        "claim_to_evidence_support_rate": judge_metrics.get("claim_to_evidence_support_rate"),
                                        "unsupported_claim_rate": judge_metrics.get("unsupported_claim_rate"),
                                        "claim_count_judged": judge_metrics.get("claim_count_judged"),
                                        "supported_claim_count": judge_metrics.get("supported_claim_count"),
                                        "unsupported_or_unverified_claim_count": judge_metrics.get(
                                            "unsupported_or_unverified_claim_count"
                                        ),
                                        "question_preview": str(row.get("question") or "")[:320],
                                        "reference_answer_preview": str(row.get("reference_answer") or "")[:240],
                                        "report_answer_preview": str(
                                            (row.get("report") or {}).get("answer") or ""
                                        )[:320],
                                        "agent_model_id": (
                                            production_model.get("model_id") or row.get("agent_model_id")
                                        ),
                                        "agent_model_revision": (
                                            production_model.get("resolved_hugging_face_revision")
                                            or row.get("agent_model_revision")
                                        ),
                                        "agent_deployment_commit": (
                                            production_model.get("deployment_commit")
                                            or row.get("agent_deployment_commit")
                                        ),
                                        "agent_prompt_tokens": production_usage.get("prompt_tokens"),
                                        "agent_completion_tokens": production_usage.get("completion_tokens"),
                                        "agent_total_tokens": production_usage.get("total_tokens"),
                                        "agent_usage_status": production_usage.get("usage_status"),
                                        "estimated_compute_cost_usd": production_cost.get(
                                            "estimated_total_compute_cost_usd"
                                        ),
                                        "cost_status": production_cost.get("estimate_status"),
                                        "evaluator_model_id": (
                                            evaluator_usage.get("model_id") or row.get("evaluator_model_id")
                                        ),
                                        "evaluator_model_revision": evaluator_usage.get("model_revision"),
                                        "evaluator_prompt_tokens": evaluator_usage.get("prompt_tokens"),
                                        "evaluator_completion_tokens": evaluator_usage.get("completion_tokens"),
                                        "evaluator_total_tokens": evaluator_usage.get("total_tokens"),
                                        "evaluator_usage_status": evaluator_usage.get("usage_status"),
                                        "extractor_model": extraction.get("extractor_model"),
                                        "extractor_revision": extraction.get("extractor_revision"),
                                        "extractor_type": extraction.get("extractor_type"),
                                        "judge_status": extraction.get("judge_status"),
                                        "extracted_answer_preview": str(
                                            extraction.get("predicted_answer") or ""
                                        )[:240],
                                        "extracted_answer_length": len(
                                            str(extraction.get("predicted_answer") or "")
                                        ),
                                        "report_answer_present": bool((row.get("report") or {}).get("answer")),
                                        "predicted_answer_present": bool(row.get("predicted_answer")),
                                        "judge_error": extraction.get("judge_error"),
                                        "error": row.get("error"),
                                    })
                        except (OSError, json.JSONDecodeError):
                            prediction_rows = [{"parse_error": True}]
            if run_dir.name.startswith(("pilot-", "primary-", "repeat-")):
                pilot_dirs.append({
                    "run_tag": run_dir.name,
                    "manifest_status": run_manifest.get("status"),
                    "manifest_started_at": run_manifest.get("started_at"),
                    "manifest_finished_at": run_manifest.get("finished_at"),
                    "manifest_completed_count": run_manifest.get("completed_count"),
                    "manifest_failed_count": run_manifest.get("failed_count"),
                    "agent_identity": run_manifest.get("agent"),
                    "evaluator_identity": run_manifest.get("evaluator"),
                    "evaluator_warmup_status": (
                        (run_manifest.get("evaluator") or {})
                        .get("warmup_smoke_test", {})
                        .get("status")
                    ),
                    "predictions": prediction_rows,
                    "files": files,
                })
    pilot_dirs.sort(
        key=lambda item: item.get("manifest_started_at") or "",
        reverse=True,
    )
    recent_requests = sorted(rows, key=lambda row: row["updated_at"] or "", reverse=True)
    request_status_counts = {}
    request_stage_counts = {}
    for request in recent_requests:
        status = str(request.get("status") or "unknown")
        stage = str(request.get("stage") or "unknown")
        request_status_counts[status] = request_status_counts.get(status, 0) + 1
        request_stage_counts[stage] = request_stage_counts.get(stage, 0) + 1
    return {
        "captured_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "matching_request_count": len(rows),
        "request_status_counts": request_status_counts,
        "request_stage_counts": request_stage_counts,
        "requests_with_model_identity": sum(bool(row.get("production_model")) for row in recent_requests),
        "requests_with_token_usage": sum(bool(row.get("production_model_usage")) for row in recent_requests),
        "requests_with_cost_estimate": sum(bool(row.get("production_model_cost")) for row in recent_requests),
        "latest_request": recent_requests[0] if recent_requests else None,
        "requests": recent_requests,
        "benchmark_run_directories": pilot_dirs[:20],
    }


@app.local_entrypoint()
def main() -> None:
    result = inspect_progress.remote()
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

# Snapshot diagnostics are read-only and scoped to FRAMES evaluation outputs.
