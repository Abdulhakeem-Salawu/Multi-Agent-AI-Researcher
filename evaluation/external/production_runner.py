from __future__ import annotations

import random
import re
from collections import Counter
from statistics import mean
from typing import Any

from .models import ExternalBenchmarkItem
from .scoring import score_frames_answer, score_frames_retrieval

_CITATION_RE = re.compile(r"\\[(S\\d+)\\]")


def select_frames_sample(
    records: list[ExternalBenchmarkItem],
    *,
    limit: int,
    seed: int,
) -> list[ExternalBenchmarkItem]:
    """Select a reproducible random sample from the full FRAMES test split."""
    if limit < 1:
        raise ValueError("limit must be positive.")
    if limit > len(records):
        raise ValueError(f"Requested {limit} items, but FRAMES contains only {len(records)}.")
    selected = random.Random(seed).sample(records, k=limit)
    # Keep output ordering stable and easy to compare with upstream row IDs.
    return sorted(
        selected,
        key=lambda item: (int(item.task_id) if item.task_id.isdigit() else item.task_id),
    )


def _normalise_excerpt(value: str) -> str:
    return " ".join(value.casefold().split())


def _average(values: list[float]) -> float | None:
    return round(mean(values), 6) if values else None


def _average_metric(rows: list[dict[str, Any]], *path: str) -> dict[str, float | None]:
    values: dict[str, list[float]] = {}
    for row in rows:
        current: Any = row.get("metrics", {})
        for key in path:
            current = current.get(key, {}) if isinstance(current, dict) else {}
        if not isinstance(current, dict):
            continue
        for name, value in current.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.setdefault(str(name), []).append(float(value))
    return {name: _average(items) for name, items in sorted(values.items())}


def score_frames_production_report(
    item: ExternalBenchmarkItem,
    execution: dict[str, Any],
    *,
    k: int = 10,
) -> dict[str, Any]:
    """Score a production report and expose component diagnostics without inventing gold labels."""
    if item.dataset_id != "frames":
        raise ValueError("Production report scoring currently supports FRAMES only.")
    report = execution.get("report")
    if not isinstance(report, dict):
        raise TypeError("The production worker did not return a report object.")

    sources = report.get("sources") or []
    sources = [source for source in sources if isinstance(source, dict)]
    source_urls = [str(source.get("url") or "") for source in sources if source.get("url")]
    source_ids = {str(source.get("id")) for source in sources if source.get("id")}

    extraction = execution.get("answer_extraction") or {}
    predicted_answer = extraction.get("predicted_answer")
    if not isinstance(predicted_answer, str):
        predicted_answer = ""

    answer_metrics = score_frames_answer(
        predicted_answer,
        str(item.reference_answer or ""),
    )
    retrieval_metrics = score_frames_retrieval(item, source_urls, k=k)

    brief = report.get("research_brief") or {}
    facets = brief.get("facets") if isinstance(brief, dict) else []
    facets = facets if isinstance(facets, list) else []
    query_plan = report.get("query_plan") or []
    query_plan = query_plan if isinstance(query_plan, list) else []
    coverage = report.get("facet_coverage") or []
    coverage = [row for row in coverage if isinstance(row, dict)]
    covered_count = sum(1 for row in coverage if row.get("status") == "covered")
    planning = {
        "planned_facet_count": len(facets),
        "planned_query_count": len(query_plan),
        "facet_coverage_count": len(coverage),
        "covered_facet_count": covered_count,
        "reported_facet_coverage_rate": (
            round(covered_count / len(coverage), 6) if coverage else None
        ),
        "reasoning_types": (item.annotations or {}).get("reasoning_types", []),
        "interpretation": (
            "Graph diagnostics only: FRAMES does not provide gold plans or gold facet labels."
        ),
    }

    citations = _CITATION_RE.findall(str(report.get("answer") or ""))
    valid_citations = sum(1 for citation in citations if citation in source_ids)
    citation_integrity = {
        "citation_reference_count": len(citations),
        "valid_citation_reference_count": valid_citations,
        "invalid_citation_reference_count": len(citations) - valid_citations,
        "citation_id_precision": (
            round(valid_citations / len(citations), 6) if citations else None
        ),
        "source_count": len(sources),
    }

    verifications = report.get("claim_verifications") or []
    verifications = [row for row in verifications if isinstance(row, dict)]
    candidate_claims = report.get("claims") or []
    candidate_claims = [row for row in candidate_claims if isinstance(row, dict)]
    status_counts = Counter(str(row.get("status") or "unknown") for row in verifications)

    all_spans: list[dict[str, Any]] = []
    for verification in verifications:
        for key in ("supporting_evidence", "contradicting_evidence"):
            spans = verification.get(key) or []
            all_spans.extend(span for span in spans if isinstance(span, dict))

    excerpt_by_source = {
        str(source.get("id")): _normalise_excerpt(str(source.get("retrieved_excerpt") or ""))
        for source in sources
        if source.get("id")
    }
    span_source_matches = 0
    exact_quote_matches = 0
    checkable_quotes = 0
    for span in all_spans:
        source_id = str(span.get("source_id") or "")
        if source_id in source_ids:
            span_source_matches += 1
        quote = _normalise_excerpt(str(span.get("quote") or ""))
        excerpt = excerpt_by_source.get(source_id, "")
        if quote and excerpt:
            checkable_quotes += 1
            if quote in excerpt:
                exact_quote_matches += 1

    verification_diagnostics = {
        "candidate_claim_count": len(candidate_claims),
        "verified_claim_count": len(verifications),
        "verification_coverage_rate": (
            round(len(verifications) / len(candidate_claims), 6) if candidate_claims else None
        ),
        "status_counts": dict(sorted(status_counts.items())),
        "supported_claim_rate": (
            round(status_counts.get("supported", 0) / len(verifications), 6)
            if verifications else None
        ),
        "evidence_span_count": len(all_spans),
        "evidence_span_source_id_validity": (
            round(span_source_matches / len(all_spans), 6) if all_spans else None
        ),
        "exact_quote_match_rate_against_report_excerpts": (
            round(exact_quote_matches / checkable_quotes, 6) if checkable_quotes else None
        ),
        "exact_quote_match_checkable_span_count": checkable_quotes,
        "interpretation": (
            "Diagnostic/self-consistency checks only: FRAMES does not supply gold claim labels "
            "or adjudicated evidence spans, so these are not verifier precision or recall."
        ),
    }

    constraints = report.get("constraints") or []
    constraints = [row for row in constraints if isinstance(row, dict)]
    hard_constraints = [row for row in constraints if row.get("strength") == "hard"]
    constraint_audit = report.get("constraint_audit") or {}
    constraint_diagnostics = {
        "extracted_constraint_count": len(constraints),
        "hard_constraint_count": len(hard_constraints),
        "audit_status": constraint_audit.get("status") if isinstance(constraint_audit, dict) else None,
        "all_hard_constraints_satisfied": (
            constraint_audit.get("all_hard_constraints_satisfied")
            if isinstance(constraint_audit, dict) else None
        ),
        "interpretation": (
            "FRAMES has no gold constraint annotations. Only report-level diagnostics are available."
        ),
    }

    review = report.get("report_review") or {}
    review_fields = (
        "overall_score",
        "completeness_score",
        "analytical_depth_score",
        "citation_quality_score",
        "question_relevance_score",
        "facet_coverage_score",
    )
    report_review = {
        field: review.get(field) if isinstance(review, dict) else None
        for field in review_fields
    }
    report_review["ready_for_publication"] = (
        review.get("ready_for_publication") if isinstance(review, dict) else None
    )
    report_review["interpretation"] = (
        "Self-review by the production research graph, not an independent gold evaluation."
    )

    metrics = {
        "end_to_end_answer": answer_metrics,
        "retrieval": retrieval_metrics,
        "planning_diagnostics": planning,
        "citation_integrity": citation_integrity,
        "claim_verification_diagnostics": verification_diagnostics,
        "constraint_diagnostics": constraint_diagnostics,
        "report_review_diagnostics": report_review,
    }
    return {
        "metrics": metrics,
        "retrieved_source_urls": source_urls,
        "predicted_answer": predicted_answer,
        "answer_extraction": extraction,
    }


def summarize_production_frames_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the FRAMES sample while keeping gold metrics distinct from diagnostics."""
    if not rows:
        raise ValueError("No production FRAMES predictions were supplied.")
    completed = [row for row in rows if row.get("status") == "completed"]
    failed = [row for row in rows if row.get("status") != "completed"]

    def average_field(field: str, section: str = "end_to_end_answer") -> float | None:
        values = [
            float(row["metrics"][section][field])
            for row in completed
            if isinstance(row.get("metrics", {}).get(section), dict)
            and isinstance(row["metrics"][section].get(field), (int, float))
        ]
        return _average(values)

    def average_flat(section: str) -> dict[str, float | None]:
        return _average_metric(completed, section)

    status_counts: Counter[str] = Counter()
    reasoning_counts: Counter[str] = Counter()
    for row in completed:
        diagnostics = row.get("metrics", {}).get("claim_verification_diagnostics", {})
        for status, count in (diagnostics.get("status_counts") or {}).items():
            status_counts[str(status)] += int(count)
        for reasoning_type in row.get("reasoning_types") or []:
            reasoning_counts[str(reasoning_type)] += 1

    report_reviews: dict[str, float | None] = {}
    for field in (
        "overall_score",
        "completeness_score",
        "analytical_depth_score",
        "citation_quality_score",
        "question_relevance_score",
        "facet_coverage_score",
    ):
        values = [
            float(row["metrics"]["report_review_diagnostics"][field])
            for row in completed
            if isinstance(
                row.get("metrics", {}).get("report_review_diagnostics", {}).get(field),
                (int, float),
            )
        ]
        report_reviews[field] = _average(values)

    return {
        "dataset_id": "frames",
        "track": "multi-hop QA",
        "task_count": len(rows),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "success_rate": round(len(completed) / len(rows), 6),
        "failed_task_ids": [str(row.get("task_id")) for row in failed],
        "end_to_end_answer_metrics": {
            "exact_match": average_field("exact_match"),
            "token_f1": average_field("token_f1"),
            "answer_extractor": "same_model_answer_extraction",
            "evaluator_independence": "not_independent_same_model_as_agent",
        },
        "retrieval_metrics_vs_dataset_relevant_articles": average_flat("retrieval"),
        "planning_diagnostics_not_gold_scored": {
            "mean_planned_facet_count": _average([
                float(row["metrics"]["planning_diagnostics"]["planned_facet_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("planning_diagnostics", {}).get("planned_facet_count"), (int, float))
            ]),
            "mean_planned_query_count": _average([
                float(row["metrics"]["planning_diagnostics"]["planned_query_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("planning_diagnostics", {}).get("planned_query_count"), (int, float))
            ]),
            "mean_reported_facet_coverage_rate": _average([
                float(row["metrics"]["planning_diagnostics"]["reported_facet_coverage_rate"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("planning_diagnostics", {}).get("reported_facet_coverage_rate"), (int, float))
            ]),
        },
        "claim_verification_diagnostics_not_gold_scored": {
            "aggregate_status_counts": dict(sorted(status_counts.items())),
            "mean_verification_coverage_rate": _average([
                float(row["metrics"]["claim_verification_diagnostics"]["verification_coverage_rate"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("claim_verification_diagnostics", {}).get("verification_coverage_rate"), (int, float))
            ]),
            "mean_evidence_span_source_id_validity": _average([
                float(row["metrics"]["claim_verification_diagnostics"]["evidence_span_source_id_validity"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("claim_verification_diagnostics", {}).get("evidence_span_source_id_validity"), (int, float))
            ]),
            "mean_exact_quote_match_rate_against_report_excerpts": _average([
                float(row["metrics"]["claim_verification_diagnostics"]["exact_quote_match_rate_against_report_excerpts"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("claim_verification_diagnostics", {}).get("exact_quote_match_rate_against_report_excerpts"), (int, float))
            ]),
        },
        "citation_integrity_diagnostics": {
            "citation_id_precision": _average([
                float(row["metrics"]["citation_integrity"]["citation_id_precision"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("citation_integrity", {}).get("citation_id_precision"), (int, float))
            ]),
            "mean_invalid_citation_reference_count": _average([
                float(row["metrics"]["citation_integrity"]["invalid_citation_reference_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("citation_integrity", {}).get("invalid_citation_reference_count"), (int, float))
            ]),
        },
        "constraint_diagnostics_not_gold_scored": {
            "tasks_with_extracted_constraints": sum(
                1 for row in completed
                if row.get("metrics", {}).get("constraint_diagnostics", {}).get("extracted_constraint_count", 0)
            ),
            "hard_constraint_audit_pass_count": sum(
                1 for row in completed
                if row.get("metrics", {}).get("constraint_diagnostics", {}).get("all_hard_constraints_satisfied") is True
            ),
        },
        "report_self_review_scores_not_independent": report_reviews,
        "reasoning_type_counts": dict(sorted(reasoning_counts.items())),
    }
