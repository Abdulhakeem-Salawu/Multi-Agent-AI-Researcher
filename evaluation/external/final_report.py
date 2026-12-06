from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .production_runner import summarize_production_frames_run


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected JSON object at {path}:{number}.")
            rows.append(row)
    return rows


def _normalise_answer(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)


def _repeat_comparison(
    primary: dict[str, dict[str, Any]],
    repeat_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    repeat_by_id = {str(row.get("task_id")): row for row in repeat_rows}
    if len(repeat_by_id) != len(repeat_rows):
        raise ValueError("Repeated-run predictions contain duplicate task IDs.")
    primary_ids = set(primary)
    repeat_ids = set(repeat_by_id)
    if not repeat_ids.issubset(primary_ids):
        raise ValueError("The repeated sample contains question IDs not present in the primary benchmark.")

    comparable = [
        (primary[task_id], row)
        for task_id, row in repeat_by_id.items()
        if primary[task_id].get("status") == "completed" and row.get("status") == "completed"
    ]
    answer_matches: list[float] = []
    verdict_matches: list[float] = []
    retrieval_jaccards: list[float] = []
    latency_deltas: list[float] = []
    for first, second in comparable:
        first_answer = _normalise_answer(first.get("predicted_answer"))
        second_answer = _normalise_answer(second.get("predicted_answer"))
        if first_answer and second_answer:
            answer_matches.append(float(first_answer == second_answer))

        first_verdict = first.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
        second_verdict = second.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
        if first_verdict and second_verdict:
            verdict_matches.append(float(first_verdict == second_verdict))

        first_urls = set(first.get("retrieved_source_urls") or [])
        second_urls = set(second.get("retrieved_source_urls") or [])
        union = first_urls | second_urls
        if union:
            retrieval_jaccards.append(len(first_urls & second_urls) / len(union))

        first_latency = (
            first.get("metrics", {}).get("operational_diagnostics", {})
            .get("total_wall_seconds_including_modal_queue")
        )
        second_latency = (
            second.get("metrics", {}).get("operational_diagnostics", {})
            .get("total_wall_seconds_including_modal_queue")
        )
        if isinstance(first_latency, (int, float)) and isinstance(second_latency, (int, float)):
            latency_deltas.append(float(second_latency) - float(first_latency))

    return {
        "repeat_question_count": len(repeat_rows),
        "unique_repeat_question_count": len(repeat_ids),
        "overlap_with_primary_count": len(repeat_ids & primary_ids),
        "completed_on_both_runs_count": len(comparable),
        "repeat_failed_count": sum(1 for row in repeat_rows if row.get("status") != "completed"),
        "answer_text_consistency": (
            round(sum(answer_matches) / len(answer_matches), 6) if answer_matches else None
        ),
        "independent_judge_verdict_consistency": (
            round(sum(verdict_matches) / len(verdict_matches), 6) if verdict_matches else None
        ),
        "retrieved_url_set_jaccard_mean": (
            round(sum(retrieval_jaccards) / len(retrieval_jaccards), 6)
            if retrieval_jaccards else None
        ),
        "mean_latency_change_repeat_minus_primary_seconds": (
            round(sum(latency_deltas) / len(latency_deltas), 3) if latency_deltas else None
        ),
        "interpretation": (
            "Consistency diagnostics over the repeated subset; this is not additional unique benchmark coverage."
        ),
    }


def _manual_review_sample(rows: list[dict[str, Any]], per_group: int = 10) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {
        "judge_correct": [],
        "judge_partial": [],
        "judge_incorrect_or_ambiguous": [],
        "judge_missing_or_failed": [],
    }
    for row in rows:
        if row.get("status") != "completed":
            continue
        judge = row.get("metrics", {}).get("independent_judge", {})
        verdict = judge.get("answer_verdict")
        if verdict == "correct":
            group = "judge_correct"
        elif verdict == "partial":
            group = "judge_partial"
        elif verdict in {"incorrect", "unanswerable", "ambiguous"}:
            group = "judge_incorrect_or_ambiguous"
        else:
            group = "judge_missing_or_failed"
        if len(groups[group]) < per_group:
            groups[group].append({
                "task_id": row.get("task_id"),
                "question": row.get("question"),
                "reference_answer": row.get("reference_answer"),
                "predicted_answer": row.get("predicted_answer"),
                "answer_verdict": verdict,
                "metrics": row.get("metrics", {}),
                "retrieved_source_urls": row.get("retrieved_source_urls", []),
                "report": row.get("report", {}),
                "manual_review_status": "pending",
                "manual_review_rationale": "",
            })
    return [
        {"sample_group": name, **row}
        for name, group in groups.items()
        for row in group
    ]


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("metrics", {})
    answer = metrics.get("end_to_end_answer", {})
    judge = metrics.get("independent_judge", {})
    retrieval = metrics.get("retrieval", {})
    citation = metrics.get("citation_integrity", {})
    operational = metrics.get("operational_diagnostics", {})
    production_model = metrics.get("production_model") or {}
    production_usage = metrics.get("production_model_usage") or {}
    production_cost = metrics.get("production_model_cost") or {}
    answer_extraction = row.get("answer_extraction") or {}
    evaluator_usage = answer_extraction.get("judge_usage") or {}
    return {
        "task_id": row.get("task_id"),
        "status": row.get("status"),
        "failure_class": row.get("failure_class"),
        "evaluation_status": row.get("evaluation_status"),
        "reasoning_types": json.dumps(row.get("reasoning_types", []), ensure_ascii=False),
        "question": row.get("question"),
        "reference_answer": row.get("reference_answer"),
        "predicted_answer": row.get("predicted_answer"),
        "exact_match": answer.get("exact_match"),
        "token_f1": answer.get("token_f1"),
        "independent_answer_verdict": judge.get("answer_verdict"),
        "factual_correctness_score_0_to_4": judge.get("factual_correctness_score"),
        "faithfulness_score_0_to_4": judge.get("faithfulness_score"),
        "claim_to_evidence_support_rate": judge.get("claim_to_evidence_support_rate"),
        "unsupported_claim_rate": judge.get("unsupported_claim_rate"),
        "precision_at_10": retrieval.get("precision_at_k"),
        "recall_at_10": retrieval.get("recall_at_k"),
        "mrr_at_10": retrieval.get("mrr_at_k"),
        "ndcg_at_10": retrieval.get("ndcg_at_k"),
        "citation_id_precision": citation.get("citation_id_precision"),
        "citation_completeness": citation.get("claim_citation_completeness"),
        "wall_seconds": operational.get("total_wall_seconds_including_modal_queue"),
        "queue_seconds": operational.get("queue_to_worker_seconds"),
        "worker_seconds": operational.get("worker_execution_seconds"),
        "production_model_id": production_model.get("model_id"),
        "production_model_revision": production_model.get("resolved_hugging_face_revision"),
        "production_deployment_commit": production_model.get("deployment_commit"),
        "agent_input_tokens": production_usage.get("prompt_tokens"),
        "agent_output_tokens": production_usage.get("completion_tokens"),
        "agent_total_tokens": production_usage.get("total_tokens"),
        "agent_token_usage_status": production_usage.get("usage_status"),
        "estimated_compute_cost_usd": production_cost.get("estimated_total_compute_cost_usd"),
        "cost_status": production_cost.get("estimate_status"),
        "evaluator_model_id": evaluator_usage.get("model_id"),
        "evaluator_model_revision": evaluator_usage.get("model_revision"),
        "evaluator_input_tokens": evaluator_usage.get("prompt_tokens"),
        "evaluator_output_tokens": evaluator_usage.get("completion_tokens"),
        "evaluator_total_tokens": evaluator_usage.get("total_tokens"),
        "evaluator_usage_status": evaluator_usage.get("usage_status"),
        "retrieved_source_urls": json.dumps(row.get("retrieved_source_urls", []), ensure_ascii=False),
        "error": row.get("error"),
    }


def aggregate_frames_run(
    runs_root: str | Path,
    *,
    primary_run_prefix: str,
    expected_count: int = 824,
    repeat_run_tag: str | None = None,
) -> dict[str, Any]:
    """Combine isolated batch directories without dropping failed or missing IDs."""
    root = Path(runs_root)
    dataset_root = root / "frames"
    directories = sorted(
        path for path in dataset_root.iterdir()
        if path.is_dir() and path.name.startswith(primary_run_prefix)
    ) if dataset_root.is_dir() else []
    if not directories:
        raise FileNotFoundError(f"No primary FRAMES batch directories matched {primary_run_prefix!r}.")

    manifests: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rows_by_id: dict[str, dict[str, Any]] = {}
    batch_names: list[str] = []
    for directory in directories:
        manifest_path = directory / "run_manifest.json"
        prediction_path = directory / "predictions.jsonl"
        dataset_manifest_path = directory / "dataset_manifest.json"
        if not (manifest_path.is_file() and prediction_path.is_file() and dataset_manifest_path.is_file()):
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_id") != "frames" or dataset_manifest.get("dataset_id") != "frames":
            raise ValueError(f"Unexpected dataset in batch directory {directory}.")
        if int(dataset_manifest.get("record_count", 0)) != expected_count:
            raise ValueError(f"Batch {directory.name} does not carry the complete FRAMES dataset manifest.")
        manifests.append((manifest, dataset_manifest))
        batch_names.append(directory.name)
        for row in _read_jsonl(prediction_path):
            task_id = str(row.get("task_id") or "")
            if not task_id:
                raise ValueError(f"Prediction in {directory.name} has no task_id.")
            if task_id in rows_by_id:
                raise ValueError(f"Duplicate task_id across batches: {task_id}.")
            rows_by_id[task_id] = row

    if not manifests:
        raise FileNotFoundError("No complete batch output directories were found.")

    source_manifest = manifests[0][1]
    source_hash = source_manifest.get("source_sha256")
    expected_ids = [str(record["question_id"]) for record in source_manifest.get("records", [])]
    if len(expected_ids) != expected_count or len(set(expected_ids)) != expected_count:
        raise ValueError("The batch dataset manifest does not contain the complete unique FRAMES ID set.")
    for batch_manifest, dataset_manifest in manifests:
        if dataset_manifest.get("source_sha256") != source_hash:
            raise ValueError("Batch manifests refer to different FRAMES source files.")
        if batch_manifest.get("input_sha256") != source_hash:
            raise ValueError("A batch run manifest contains a different input checksum.")

    record_lookup = {str(record["question_id"]): record for record in source_manifest["records"]}
    for task_id in rows_by_id:
        if task_id not in record_lookup:
            raise ValueError(f"Unexpected task ID in predictions: {task_id}")

    ordered_rows: list[dict[str, Any]] = []
    for task_id in expected_ids:
        row = rows_by_id.get(task_id)
        if row is None:
            record = record_lookup[task_id]
            row = {
                "dataset_id": "frames",
                "task_id": task_id,
                "question": record.get("question"),
                "reference_answer": record.get("reference_answer"),
                "reasoning_types": record.get("reasoning_types", []),
                "status": "unevaluated",
                "failure_class": "infrastructure_or_missing_batch",
                "error": "No batch prediction was recorded for this original FRAMES question ID.",
            }
        ordered_rows.append(row)

    final_root = dataset_root / f"final-{primary_run_prefix}"
    final_root.mkdir(parents=True, exist_ok=True)
    predictions_path = final_root / "results.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in ordered_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = final_root / "results.csv"
    csv_rows = [_csv_row(row) for row in ordered_rows]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(csv_rows[0]) if csv_rows else ["task_id", "status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = summarize_production_frames_run(ordered_rows)
    dataset_reasoning_counts: Counter[str] = Counter()
    completed_reasoning_counts: Counter[str] = Counter()
    for record in source_manifest["records"]:
        dataset_reasoning_counts.update(record.get("reasoning_types") or [])
    for row in ordered_rows:
        if row.get("status") == "completed":
            completed_reasoning_counts.update(row.get("reasoning_types") or [])
    summary["reasoning_category_dataset_counts"] = dict(sorted(dataset_reasoning_counts.items()))
    summary["reasoning_category_completed_counts"] = dict(sorted(completed_reasoning_counts.items()))
    summary["batch_directory_count"] = len(batch_names)
    summary["batch_directories"] = batch_names
    summary["source_dataset_sha256"] = source_hash
    summary["complete_824_id_accounting"] = {
        "expected_count": expected_count,
        "rows_in_final_results": len(ordered_rows),
        "unique_question_ids": len({str(row.get("task_id")) for row in ordered_rows}),
        "completed_count": sum(1 for row in ordered_rows if row.get("status") == "completed"),
        "failed_count": sum(1 for row in ordered_rows if row.get("status") == "failed"),
        "unevaluated_count": sum(1 for row in ordered_rows if row.get("status") == "unevaluated"),
        "complete": len(ordered_rows) == expected_count
        and len({str(row.get("task_id")) for row in ordered_rows}) == expected_count
        and all(str(row.get("task_id")) in set(expected_ids) for row in ordered_rows),
    }
    summary["metric_denominators"] = {
        "dataset_questions": expected_count,
        "agent_completed": sum(1 for row in ordered_rows if row.get("status") == "completed"),
        "agent_failed": sum(1 for row in ordered_rows if row.get("status") == "failed"),
        "unevaluated": sum(1 for row in ordered_rows if row.get("status") == "unevaluated"),
        "exact_match_scored": sum(
            1 for row in ordered_rows
            if isinstance(row.get("metrics", {}).get("end_to_end_answer", {}).get("exact_match"), (int, float))
        ),
        "independent_judge_scored": sum(
            1 for row in ordered_rows
            if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
        ),
        "retrieval_scored": sum(
            1 for row in ordered_rows
            if isinstance(row.get("metrics", {}).get("retrieval", {}).get("recall_at_k"), (int, float))
        ),
    }
    failures_by_class = Counter(
        str(row.get("failure_class") or "not_classified")
        for row in ordered_rows if row.get("status") != "completed"
    )
    summary["failure_classes"] = dict(sorted(failures_by_class.items()))

    latencies = [
        float(row["metrics"]["operational_diagnostics"]["total_wall_seconds_including_modal_queue"])
        for row in ordered_rows
        if row.get("status") == "completed"
        and isinstance(row.get("metrics", {}).get("operational_diagnostics", {}).get("total_wall_seconds_including_modal_queue"), (int, float))
    ]
    summary["latency_distribution_seconds"] = {
        "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "median": _percentile(latencies, 0.5),
        "p95": _percentile(latencies, 0.95),
        "sample_count": len(latencies),
    }
    usage_rows = [
        row.get("production_model_usage")
        for row in ordered_rows
        if isinstance(row.get("production_model_usage"), dict)
    ]
    reported_usage_rows = [
        row for row in usage_rows if row.get("usage_status") in {"complete", "partial"}
    ]
    all_usage_complete = bool(usage_rows) and all(row.get("usage_status") == "complete" for row in usage_rows)
    summary["token_usage"] = {
        "input_tokens": (
            sum(int(row.get("prompt_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "output_tokens": (
            sum(int(row.get("completion_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "total_tokens": (
            sum(int(row.get("total_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "reported_request_count": sum(
            int(row.get("reported_usage_request_count") or 0) for row in usage_rows
        ),
        "missing_usage_request_count": sum(
            int(row.get("missing_usage_request_count") or 0) for row in usage_rows
        ),
        "status": "complete" if all_usage_complete else "partial" if reported_usage_rows else "unavailable",
        "source": "vLLM chat-completion usage returned by the deployed production worker",
    }
    evaluator_usage_rows = [
        row.get("metrics", {}).get("independent_evaluator_usage")
        for row in ordered_rows
        if isinstance(row.get("metrics", {}).get("independent_evaluator_usage"), dict)
    ]
    evaluator_reported_usage = [
        row for row in evaluator_usage_rows if row.get("usage_status") in {"complete", "partial"}
    ]
    summary["evaluator_token_usage"] = {
        "model_id": "axteam/Qwen3.5-4B-AWQ-4bit",
        "prompt_tokens_total": (
            sum(int(row.get("prompt_tokens") or 0) for row in evaluator_reported_usage)
            if evaluator_reported_usage else None
        ),
        "completion_tokens_total": (
            sum(int(row.get("completion_tokens") or 0) for row in evaluator_reported_usage)
            if evaluator_reported_usage else None
        ),
        "total_tokens": (
            sum(int(row.get("total_tokens") or 0) for row in evaluator_reported_usage)
            if evaluator_reported_usage else None
        ),
        "reported_request_count": sum(
            int(row.get("reported_usage_request_count") or 0) for row in evaluator_usage_rows
        ),
        "missing_usage_request_count": sum(
            int(row.get("missing_usage_request_count") or 0) for row in evaluator_usage_rows
        ),
        "usage_status": (
            "complete"
            if evaluator_usage_rows and all(row.get("usage_status") == "complete" for row in evaluator_usage_rows)
            else "partial" if evaluator_reported_usage else "unavailable"
        ),
    }
    cost_rows = [
        row.get("production_model_cost")
        for row in ordered_rows
        if isinstance(row.get("production_model_cost"), dict)
        and isinstance(row["production_model_cost"].get("estimated_total_compute_cost_usd"), (int, float))
    ]
    total_cost = (
        sum(float(row["estimated_total_compute_cost_usd"]) for row in cost_rows)
        if cost_rows else None
    )
    summary["cost"] = {
        "per_question": round(total_cost / len(cost_rows), 8) if cost_rows and total_cost is not None else None,
        "total": round(total_cost, 8) if total_cost is not None else None,
        "currency": "USD",
        "priced_request_count": len(cost_rows),
        "status": "estimated_lower_bound" if cost_rows else "unavailable",
        "basis": (
            "Lower-bound per-request Modal L4 GPU + requested CPU + requested memory estimate, allocated "
            "over snapshot-wake plus worker-execution seconds. Excludes container load, queue, post-request "
            "billing window, storage, egress, GCP and account-level credits/adjustments."
        ),
        "pricing_source": "https://modal.com/pricing",
    }

    repeat_comparison = None
    if repeat_run_tag:
        repeat_predictions = dataset_root / repeat_run_tag / "predictions.jsonl"
        if repeat_predictions.is_file():
            repeat_comparison = _repeat_comparison(
                {str(row["task_id"]): row for row in ordered_rows},
                _read_jsonl(repeat_predictions),
            )
        else:
            repeat_comparison = {
                "status": "not_available",
                "reason": "Repeat-run predictions file is missing.",
            }
    summary["repeat_run_comparison"] = repeat_comparison

    manual_sample = _manual_review_sample(ordered_rows)
    manual_sample_path = final_root / "manual_review_sample.jsonl"
    with manual_sample_path.open("w", encoding="utf-8") as handle:
        for row in manual_sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_path = final_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dataset_manifest_path = final_root / "dataset_manifest.json"
    dataset_manifest_path.write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    repeat_manifest = None
    if repeat_run_tag:
        repeat_manifest_path = dataset_root / repeat_run_tag / "run_manifest.json"
        if repeat_manifest_path.is_file():
            repeat_manifest = json.loads(repeat_manifest_path.read_text(encoding="utf-8"))
    combined_run_manifest = {
        "dataset_id": "frames",
        "dataset_split": "test",
        "dataset_record_count": expected_count,
        "source_dataset_sha256": source_hash,
        "evaluation_harness_commits": sorted({
            str(manifest.get("source_commit") or "unknown")
            for manifest, _ in manifests
        }),
        "primary_batch_manifests": [manifest for manifest, _ in manifests],
        "repeat_run_manifest": repeat_manifest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "production_agent_identity": (manifests[0][0].get("agent") if manifests else None),
        "automated_evaluator_identity": (manifests[0][0].get("evaluator") if manifests else None),
        "note": (
            "Per-batch manifests preserve selected IDs, the immutable Hugging Face revision reported by "
            "the deployed worker, the deployment commit/branch, and the evaluator checkpoint revision."
        ),
    }
    combined_manifest_path = final_root / "run_manifest.json"
    combined_manifest_path.write_text(
        json.dumps(combined_run_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    answer = summary.get("end_to_end_answer_metrics", {})
    retrieval = summary.get("retrieval_metrics_at_k", {})
    production_identity = combined_run_manifest.get("production_agent_identity") or {}
    evaluator_identity = combined_run_manifest.get("automated_evaluator_identity") or {}
    production_warmup = production_identity.get("production_worker_warmup") or {}
    production_model_id = production_identity.get("model_id") or production_warmup.get("model")
    production_model_revision = (
        production_identity.get("model_revision") or production_warmup.get("model_revision")
    )
    production_deployment_commit = (
        production_identity.get("production_deployment_commit") or production_warmup.get("deployment_commit")
    )
    production_deployment_branch = (
        production_identity.get("production_deployment_source_branch") or production_warmup.get("deployment_branch")
    )
    evaluator_model_id = evaluator_identity.get("model_id")
    evaluator_model_revision = evaluator_identity.get("resolved_revision")
    report_lines = [
        "# FRAMES production research-agent evaluation",
        "",
        f"- Dataset: FRAMES test split ({expected_count} original questions)",
        f"- Source SHA-256: {source_hash}",
        f"- Primary batches discovered: {len(batch_names)}",
        f"- Completed: {summary['complete_824_id_accounting']['completed_count']}",
        f"- Failed: {summary['complete_824_id_accounting']['failed_count']}",
        f"- Unevaluated: {summary['complete_824_id_accounting']['unevaluated_count']}",
        f"- Full ID accounting: {'complete' if summary['complete_824_id_accounting']['complete'] else 'incomplete'}",
        "",
        "## Model and deployment identity",
        "",
        f"- Production model: {production_model_id}",
        f"- Production Hugging Face revision: {production_model_revision}",
        f"- Production deployment commit: {production_deployment_commit}",
        f"- Production deployment branch: {production_deployment_branch}",
        f"- Automated evaluator: {evaluator_model_id}",
        f"- Evaluator Hugging Face revision: {evaluator_model_revision}",
        f"- Same checkpoint and revision as production: {evaluator_identity.get('same_checkpoint_as_agent') and evaluator_identity.get('same_resolved_revision_as_agent')}",
        "",
        "## End-to-end answer performance",
        "",
        f"- Exact Match: {answer.get('exact_match')}",
        f"- Token F1: {answer.get('token_f1')}",
        f"- Independent-judge semantic answer accuracy: {answer.get('semantic_answer_accuracy')}",
        f"- Mean factual correctness (0-4): {answer.get('mean_factual_correctness_score_0_to_4')}",
        f"- Mean faithfulness (0-4): {answer.get('mean_faithfulness_score_0_to_4')}",
        "",
        "## Retrieval performance",
        "",
        "JSON metrics at K=5 and K=10:",
        json.dumps(retrieval, indent=2, ensure_ascii=False),
        "",
        "## Reasoning categories",
        "",
        "| Reasoning type | Dataset questions | Completed questions |",
        "|---|---:|---:|",
    ]
    for category, count in sorted(dataset_reasoning_counts.items()):
        report_lines.append(
            f"| {category} | {count} | {completed_reasoning_counts.get(category, 0)} |"
        )
    phase_distributions = summary.get("component_phase_timing_distributions_seconds", {})
    report_lines.extend([
        "",
        "## Component phase timing diagnostics",
        "",
        "These are wall-time windows derived from production progress-event timestamps, not per-node CPU execution durations. Parallel search activity can overlap.",
        "",
        "| Phase window | Mean (s) | Median (s) | P95 (s) | Samples |",
        "|---|---:|---:|---:|---:|",
    ])
    for phase_name, values in phase_distributions.items():
        report_lines.append(
            f"| {phase_name.replace('_', ' ')} | {values.get('mean')} | {values.get('median')} | "
            f"{values.get('p95')} | {values.get('count')} |"
        )
    report_lines.extend([
        "",
        f"- Claim-verification event outcomes: {json.dumps(summary.get('claim_verification_event_status_counts', {}), ensure_ascii=False)}",
        "",
        "## Operational performance",
        "",
        f"- Mean end-to-end latency: {summary['latency_distribution_seconds']['mean']} seconds",
        f"- Median end-to-end latency: {summary['latency_distribution_seconds']['median']} seconds",
        f"- P95 end-to-end latency: {summary['latency_distribution_seconds']['p95']} seconds",
        f"- Production-model input tokens: {summary['token_usage']['input_tokens']}",
        f"- Production-model output tokens: {summary['token_usage']['output_tokens']}",
        f"- Production-model total tokens: {summary['token_usage']['total_tokens']}",
        f"- Token usage status: {summary['token_usage']['status']}",
        f"- Evaluator input tokens: {summary['evaluator_token_usage']['prompt_tokens_total']}",
        f"- Evaluator output tokens: {summary['evaluator_token_usage']['completion_tokens_total']}",
        f"- Evaluator total tokens: {summary['evaluator_token_usage']['total_tokens']}",
        f"- Evaluator usage status: {summary['evaluator_token_usage']['usage_status']}",
        f"- Estimated Modal compute cost per question: {summary['cost']['per_question']} USD",
        f"- Estimated Modal compute cost total: {summary['cost']['total']} USD",
        f"- Cost estimate status: {summary['cost']['status']}",
        "",
        "## Limitations and threats to validity",
        "",
        "- FRAMES provides reference answers, relevant article URLs and reasoning types, but no gold research plans, claim-verification labels, gold citation-to-claim links or user-constraint labels.",
        "- Planning, verifier, constraint and report-review statistics are graph diagnostics unless supported by an independently reviewed reference.",
        "- The independent automated evaluator uses a separate inference instance and evaluation stage with the same Qwen3.5-4B-AWQ-4bit checkpoint as the production agent. Its judgments are automated, not human-adjudicated ground truth; a stratified review sample is exported separately.",
        "- Retrieval matching uses URL matching against FRAMES supporting article URLs; it does not establish passage-level semantic sufficiency.",
        "- This benchmark invokes the deployed Modal production worker directly. It bypasses the GCP Cloud Run OAuth/Firestore API wrapper, so API authentication and persistence are not benchmarked here.",
        "- The production worker's immutable Hugging Face revision and deployment commit/branch are read from its warm-up response and retained in each batch manifest. The evaluator is pinned to the same Hugging Face revision.",
        "- Phase timings are derived from progress-event timestamps. They are wall-time windows, not Prometheus per-node histograms; parallel search activity can overlap.",
        "- Worker graph-node, Tavily and LLM observations are emitted by production telemetry, but the remote Modal worker and evaluation controller do not share one correlated Langfuse trace context.",
        "- Production-model token counts come from vLLM's per-call usage fields. The Modal cost is a per-request resource-allocation estimate based on the L4, requested CPU/memory and measured snapshot-wake plus worker-execution time; it is not invoice-exact and excludes startup/queue, idle, storage, egress, GCP and account credits.",
        "",
        "## Outputs",
        "",
        "results.jsonl: one row for every original FRAMES question ID, including failed and unevaluated cases",
        "results.csv: flattened per-question metrics",
        "summary.json: aggregate metrics, denominators, failures and reasoning categories",
        "dataset_manifest.json: exact test-record manifest and source checksum",
        "run_manifest.json: combined batch manifests, selected IDs, revisions and worker warm-up identity",
        "manual_review_sample.jsonl: stratified sample awaiting human inspection",
        "",
    ])
    report_path = final_root / "evaluation_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "status": (
            "complete"
            if summary["complete_824_id_accounting"]["complete"]
            and summary["complete_824_id_accounting"]["failed_count"] == 0
            and summary["complete_824_id_accounting"]["unevaluated_count"] == 0
            else "partial"
        ),
        "output_dir": str(final_root),
        "summary_path": str(summary_path),
        "report_path": str(report_path),
        "results_jsonl": str(predictions_path),
        "results_csv": str(csv_path),
        "manual_review_sample": str(manual_sample_path),
        "complete_824_id_accounting": summary["complete_824_id_accounting"],
        "repeat_run_comparison": repeat_comparison,
    }


def aggregate_frames_repeat_only(
    runs_root: str | Path,
    *,
    primary_run_prefix: str,
    repeat_run_tag: str,
) -> dict[str, Any]:
    """Validate that a separate repeated sample contains 50 distinct primary IDs."""
    root = Path(runs_root) / "frames"
    primary_dirs = sorted(
        path for path in root.iterdir()
        if path.is_dir() and path.name.startswith(primary_run_prefix)
    )
    primary: dict[str, dict[str, Any]] = {}
    for directory in primary_dirs:
        prediction_path = directory / "predictions.jsonl"
        if not prediction_path.is_file():
            continue
        for row in _read_jsonl(prediction_path):
            primary[str(row["task_id"])] = row
    repeat_path = root / repeat_run_tag / "predictions.jsonl"
    if not repeat_path.is_file():
        raise FileNotFoundError(f"Missing repeat sample output {repeat_path}.")
    repeat_rows = _read_jsonl(repeat_path)
    if len(repeat_rows) != 50 or len({str(row.get("task_id")) for row in repeat_rows}) != 50:
        raise ValueError("The repeated FRAMES sample must contain exactly 50 unique original question IDs.")
    return _repeat_comparison(primary, repeat_rows)
