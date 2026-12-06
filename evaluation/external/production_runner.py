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
        key=lambda item: (0, int(item.task_id)) if item.task_id.isdigit() else (1, item.task_id),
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
    progress_events: list[dict[str, Any]] | None = None,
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

    answer_metrics = (
        score_frames_answer(predicted_answer, str(item.reference_answer or ""))
        if predicted_answer.strip() and extraction.get("extractor_type") == "independent_model_answer_extraction"
        else {"exact_match": None, "token_f1": None}
    )
    retrieval_metrics = score_frames_retrieval(item, source_urls, k=k)
    from evaluation.metrics import retrieval_metrics as _retrieval_metrics

    relevant_urls = (item.annotations or {}).get("relevant_article_urls", [])
    raw_search_urls: list[str] = []
    search_started = 0
    search_warnings = 0
    search_queries: list[str] = []
    evidence_ranked_urls: list[str] = []
    for event in progress_events or []:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("type") or "")
        if event_type == "search_started":
            search_started += 1
            query = str(event.get("query") or "").strip()
            if query:
                search_queries.append(query)
        elif event_type == "sources_found":
            for source in event.get("sources") or []:
                if isinstance(source, dict) and source.get("url"):
                    raw_search_urls.append(str(source["url"]))
        elif event_type == "search_warning":
            search_warnings += int(event.get("count") or 1)
        elif event_type == "evidence_ranked":
            for source in event.get("sources") or []:
                if isinstance(source, dict) and source.get("url"):
                    evidence_ranked_urls.append(str(source["url"]))

    def unique_urls(values: list[str]) -> list[str]:
        return list(dict.fromkeys(value for value in values if value))

    raw_search_urls = unique_urls(raw_search_urls)
    evidence_ranked_urls = unique_urls(evidence_ranked_urls)
    retrieval_by_k = {
        f"final_selected_at_{cutoff}": _retrieval_metrics(source_urls, relevant_urls, k=cutoff)
        for cutoff in (5, 10)
    }
    retrieval_by_k.update({
        f"all_search_results_at_{cutoff}": _retrieval_metrics(raw_search_urls, relevant_urls, k=cutoff)
        for cutoff in (5, 10)
    })
    retrieval_by_k.update({
        f"ranked_evidence_at_{cutoff}": _retrieval_metrics(evidence_ranked_urls, relevant_urls, k=cutoff)
        for cutoff in (5, 10)
    })
    for key, metric_row in retrieval_by_k.items():
        metric_row["hit_rate_at_k"] = float(metric_row.get("recall_at_k", 0.0) > 0.0)
    search_diagnostics = {
        "search_started_count": search_started,
        "sources_found_event_count": sum(
            1 for event in (progress_events or [])
            if isinstance(event, dict) and event.get("type") == "sources_found"
        ),
        "search_warning_count": search_warnings,
        "unique_search_query_count": len(set(query.casefold() for query in search_queries)),
        "repeated_search_query_count": len(search_queries) - len(set(query.casefold() for query in search_queries)),
        "retrieved_unique_url_count": len(raw_search_urls),
        "final_ranked_evidence_count": len(evidence_ranked_urls),
        "interpretation": (
            "Search success is represented by progress events. Exact per-tool timings and provider "
            "HTTP statuses require trace-level records; these event counts are not a full tool success rate."
        ),
    }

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
    candidate_claims = [row for row in (report.get("claims") or []) if isinstance(row, dict)]
    claim_citation_rows = []
    for claim in candidate_claims:
        if not isinstance(claim, dict):
            continue
        claim_source_ids = [str(value) for value in (claim.get("cited_sources") or [])]
        claim_citation_rows.append({
            "claim": str(claim.get("claim") or ""),
            "has_citation": bool(claim_source_ids),
            "all_citations_valid": bool(claim_source_ids) and all(value in source_ids for value in claim_source_ids),
        })
    claim_citation_count = len(claim_citation_rows)
    citation_integrity = {
        "citation_reference_count": len(citations),
        "valid_citation_reference_count": valid_citations,
        "invalid_citation_reference_count": len(citations) - valid_citations,
        "citation_id_precision": (
            round(valid_citations / len(citations), 6) if citations else None
        ),
        "claim_count": claim_citation_count,
        "claims_with_at_least_one_citation": sum(1 for row in claim_citation_rows if row["has_citation"]),
        "claim_citation_completeness": (
            round(sum(1 for row in claim_citation_rows if row["has_citation"]) / claim_citation_count, 6)
            if claim_citation_count else None
        ),
        "claim_citations_all_valid_rate": (
            round(sum(1 for row in claim_citation_rows if row["all_citations_valid"]) / claim_citation_count, 6)
            if claim_citation_count else None
        ),
        "source_count": len(sources),
        "reference_article_source_count": sum(1 for url in source_urls if url in relevant_urls),
        "interpretation": (
            "Citation-ID integrity and claim citation coverage are structural checks. They do not establish "
            "that the cited source semantically supports the claim."
        ),
    }

    verifications = report.get("claim_verifications") or []
    verifications = [row for row in verifications if isinstance(row, dict)]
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

    judge_metrics = extraction.get("judgment") if isinstance(extraction.get("judgment"), dict) else {}
    citation_judgments = judge_metrics.get("citation_claim_reviews") or []
    judge_claims = [row for row in citation_judgments if isinstance(row, dict)]
    judged_supported = sum(1 for row in judge_claims if row.get("verdict") == "supported")
    judged_unsupported = sum(
        1 for row in judge_claims if row.get("verdict") in {"contradicted", "insufficient_evidence"}
    )
    judge_faithfulness = {
        "claim_count_judged": len(judge_claims),
        "supported_claim_count": judged_supported,
        "unsupported_or_unverified_claim_count": judged_unsupported,
        "claim_to_evidence_support_rate": (
            round(judged_supported / len(judge_claims), 6) if judge_claims else None
        ),
        "unsupported_claim_rate": (
            round(judged_unsupported / len(judge_claims), 6) if judge_claims else None
        ),
        "factual_correctness_score": judge_metrics.get("factual_correctness_score"),
        "faithfulness_score": judge_metrics.get("faithfulness_score"),
        "answer_verdict": judge_metrics.get("answer_verdict"),
        "judge_model": extraction.get("extractor_model"),
        "judge_type": extraction.get("judge_type"),
        "interpretation": (
            "Independent LLM-judge assessment, not human-adjudicated ground truth. "
            "Review sampled judgments manually before treating as definitive."
        ),
    }
    metrics = {
        "end_to_end_answer": answer_metrics,
        "independent_judge": judge_faithfulness,
        "retrieval": retrieval_metrics,
        "retrieval_by_k": retrieval_by_k,
        "search_diagnostics": search_diagnostics,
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
    """Aggregate FRAMES results while separating dataset scores from system diagnostics."""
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

    def average_nested(section: str, name: str) -> dict[str, float | None]:
        return _average_metric(completed, (section, name))

    status_counts: Counter[str] = Counter()
    reasoning_counts: Counter[str] = Counter()
    for row in completed:
        diagnostics = row.get("metrics", {}).get("claim_verification_diagnostics", {})
        for status, count in (diagnostics.get("status_counts") or {}).items():
            status_counts[str(status)] += int(count)
        for reasoning_type in row.get("reasoning_types") or []:
            reasoning_counts[str(reasoning_type)] += 1

    categories = sorted(reasoning_counts)
    category_metrics: dict[str, dict[str, Any]] = {}
    for category in categories:
        category_rows = [
            row for row in completed if category in (row.get("reasoning_types") or [])
        ]
        semantic_rows = [
            row for row in category_rows
            if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
            in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}
        ]
        exact = [
            float(row["metrics"]["end_to_end_answer"]["exact_match"])
            for row in category_rows
            if isinstance(row.get("metrics", {}).get("end_to_end_answer", {}).get("exact_match"), (int, float))
        ]
        token_f1 = [
            float(row["metrics"]["end_to_end_answer"]["token_f1"])
            for row in category_rows
            if isinstance(row.get("metrics", {}).get("end_to_end_answer", {}).get("token_f1"), (int, float))
        ]
        category_metrics[category] = {
            "completed_question_count": len(category_rows),
            "exact_match": _average(exact),
            "token_f1": _average(token_f1),
            "semantic_answer_accuracy": _average([
                1.0 if row["metrics"]["independent_judge"]["answer_verdict"] == "correct" else 0.0
                for row in semantic_rows
            ]),
            "semantic_judged_count": len(semantic_rows),
        }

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
            if isinstance(row.get("metrics", {}).get("report_review_diagnostics", {}).get(field), (int, float))
        ]
        report_reviews[field] = _average(values)

    judge_verdicts = Counter(
        str(row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict"))
        for row in completed
        if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
    )
    judge_failure_count = sum(
        1 for row in completed
        if row.get("answer_extraction", {}).get("judge_status") == "failed"
    )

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
            "semantic_answer_accuracy": _average([
                1.0 if row["metrics"]["independent_judge"]["answer_verdict"] == "correct" else 0.0
                for row in completed
                if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
                in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}
            ]),
            "partial_answer_rate": _average([
                1.0 if row["metrics"]["independent_judge"]["answer_verdict"] == "partial" else 0.0
                for row in completed
                if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
                in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}
            ]),
            "mean_factual_correctness_score_0_to_4": average_field(
                "factual_correctness_score", "independent_judge"
            ),
            "mean_faithfulness_score_0_to_4": average_field(
                "faithfulness_score", "independent_judge"
            ),
            "independent_judge_verdict_counts": dict(sorted(judge_verdicts.items())),
            "judge_model": "Qwen/Qwen3-1.7B",
            "judge_independence": "separate checkpoint from production Qwen3.5-4B agent",
            "judge_failure_count": judge_failure_count,
            "judge_caveat": (
                "LLM-judged and model-assisted, not human ground truth. Exact Match and token F1 "
                "remain deterministic dataset-reference metrics."
            ),
        },
        "retrieval_metrics_vs_dataset_relevant_articles": average_flat("retrieval"),
        "retrieval_metrics_at_k": {
            name: average_nested("retrieval_by_k", name)
            for name in (
                "final_selected_at_5",
                "final_selected_at_10",
                "ranked_evidence_at_5",
                "ranked_evidence_at_10",
                "all_search_results_at_5",
                "all_search_results_at_10",
            )
        },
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
            "mean_verification_coverage_rate": average_field("verification_coverage_rate", "claim_verification_diagnostics"),
            "mean_evidence_span_source_id_validity": average_field("evidence_span_source_id_validity", "claim_verification_diagnostics"),
            "mean_exact_quote_match_rate_against_report_excerpts": average_field("exact_quote_match_rate_against_report_excerpts", "claim_verification_diagnostics"),
        },
        "independent_citation_faithfulness_judgment": {
            "mean_claim_to_evidence_support_rate": average_field("claim_to_evidence_support_rate", "independent_judge"),
            "mean_unsupported_claim_rate": average_field("unsupported_claim_rate", "independent_judge"),
            "mean_citation_support_rate": average_field("citation_support_rate", "independent_judge"),
            "judge_model": "Qwen/Qwen3-1.7B",
            "caveat": "Automated evidence assessment; manually review a stratified sample.",
        },
        "citation_integrity_diagnostics": {
            "citation_id_precision": average_field("citation_id_precision", "citation_integrity"),
            "mean_invalid_citation_reference_count": average_field("invalid_citation_reference_count", "citation_integrity"),
            "mean_claim_citation_completeness": average_field("claim_citation_completeness", "citation_integrity"),
            "mean_claim_citations_all_valid_rate": average_field("claim_citations_all_valid_rate", "citation_integrity"),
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
        "reasoning_category_answer_metrics": category_metrics,
        "search_diagnostics": {
            "mean_search_started_count": _average([
                float(row["metrics"]["search_diagnostics"]["search_started_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("search_diagnostics", {}).get("search_started_count"), (int, float))
            ]),
            "total_search_warning_count": sum(
                int(row.get("metrics", {}).get("search_diagnostics", {}).get("search_warning_count", 0))
                for row in completed
            ),
        },
    }
