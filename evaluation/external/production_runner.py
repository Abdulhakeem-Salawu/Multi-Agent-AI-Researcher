from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import unquote, urlsplit

from .models import ExternalBenchmarkItem
from .scoring import score_frames_answer

_CITATION_RE = re.compile(r"\[(S\d+)\]")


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



def _canonical_article_url(value: str) -> str:
    """Canonicalize exact Wikipedia article URLs without fuzzy title matching."""
    parsed = urlsplit(value.strip())
    host = (parsed.hostname or "").lower()
    host = host.removeprefix("www.")
    if host.startswith("m.") and host.endswith(".wikipedia.org"):
        host = host[2:]
    path = unquote(parsed.path or "")
    if (host == "wikipedia.org" or host.endswith(".wikipedia.org")) and path.startswith("/wiki/"):
        # FRAMES gold URLs and search providers can use different Wikipedia host aliases.
        host = "wikipedia.org"
        article = " ".join(path[len("/wiki/"):].replace("_", " ").strip("/").casefold().split())
        return f"wikipedia:{host}:{article}"
    # Preserve non-Wikipedia URLs as strict host/path identifiers; they do not
    # receive a positive hit against a Wikipedia-only FRAMES gold set.
    normalized_path = "/".join(part for part in path.split("/") if part)
    return f"url:{host}:{normalized_path.casefold()}"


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

    # The evaluator copies report.answer verbatim; scoring must not depend on a
    # legacy extractor_type marker that is no longer part of the judge response.
    answer_metrics = (
        score_frames_answer(predicted_answer, str(item.reference_answer or ""))
        if predicted_answer.strip()
        else {"exact_match": None, "token_f1": None}
    )
    from evaluation.metrics import retrieval_metrics as _retrieval_metrics

    relevant_urls = (item.annotations or {}).get("relevant_article_urls", [])
    canonical_relevant_urls = [_canonical_article_url(value) for value in relevant_urls]
    canonical_source_urls = [_canonical_article_url(value) for value in source_urls]
    retrieval_metrics = _retrieval_metrics(canonical_source_urls, canonical_relevant_urls, k=k)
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
        f"final_selected_at_{cutoff}": _retrieval_metrics(canonical_source_urls, canonical_relevant_urls, k=cutoff)
        for cutoff in (5, 10)
    }
    retrieval_by_k.update({
        f"all_search_results_at_{cutoff}": _retrieval_metrics(
            [_canonical_article_url(value) for value in raw_search_urls],
            canonical_relevant_urls,
            k=cutoff,
        )
        for cutoff in (5, 10)
    })
    retrieval_by_k.update({
        f"ranked_evidence_at_{cutoff}": _retrieval_metrics(
            [_canonical_article_url(value) for value in evidence_ranked_urls],
            canonical_relevant_urls,
            k=cutoff,
        )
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
        "unique_search_query_count": len({query.casefold() for query in search_queries}),
        "repeated_search_query_count": len(search_queries) - len({query.casefold() for query in search_queries}),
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
        "reference_article_source_count": sum(
            1 for url in canonical_source_urls if url in set(canonical_relevant_urls)
        ),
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
        1 for row in judge_claims
        if row.get("verdict") in {"contradicted", "insufficient_evidence", "uncited"}
    )
    expected_judge_claims = int(judge_metrics.get("claims_expected_for_judgment", len(candidate_claims)))
    judge_faithfulness = {
        "claim_judgment_coverage_rate": (
            round(len(judge_claims) / expected_judge_claims, 6)
            if expected_judge_claims else None
        ),
        "claims_expected_for_judgment": expected_judge_claims,
        "unjudged_claim_ids": judge_metrics.get("unjudged_claim_ids", []),
        "claim_count_judged": len(judge_claims),
        "supported_claim_count": judged_supported,
        "unsupported_or_unverified_claim_count": judged_unsupported,
        "claim_to_evidence_support_rate": (
            round(judged_supported / len(judge_claims), 6) if judge_claims else None
        ),
        "unsupported_claim_rate": (
            round(judged_unsupported / len(judge_claims), 6) if judge_claims else None
        ),
        "citation_support_rate": judge_metrics.get("citation_support_rate"),
        "factual_correctness_score": judge_metrics.get("factual_correctness_score"),
        "faithfulness_score": judge_metrics.get("faithfulness_score"),
        "answer_verdict": judge_metrics.get("answer_verdict"),
        "judge_model": extraction.get("judge_model"),
        "judge_type": extraction.get("judge_type"),
        "answer_extraction_method": extraction.get("extractor_type", "verbatim_production_report_answer"),
        "interpretation": (
            "Independent LLM-judge assessment, not human-adjudicated ground truth. "
            "Review sampled judgments manually before treating as definitive."
        ),
    }
    metrics = {
        "end_to_end_answer": answer_metrics,
        "independent_judge": judge_faithfulness,
        "production_model": execution.get("production_model"),
        "production_model_usage": execution.get("production_model_usage"),
        "production_model_cost": execution.get("production_model_cost"),
        "independent_evaluator_usage": extraction.get("judge_usage"),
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
        return _average_metric(completed, section, name)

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
            "reference_scored_count": len(exact),
            "exact_match": _average(exact),
            "token_f1": _average(token_f1),
            "semantic_answer_accuracy": _average([
                1.0 if row["metrics"]["independent_judge"]["answer_verdict"] == "correct" else 0.0
                for row in semantic_rows
            ]),
            "semantic_judged_count": len(semantic_rows),
            "semantic_judge_coverage_rate": (
                round(len(semantic_rows) / len(category_rows), 6) if category_rows else None
            ),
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
        1 for row in rows
        if row.get("evaluation_status") == "judge_failed"
        or row.get("answer_extraction", {}).get("judge_status") == "failed"
    )
    evaluator_model_ids = sorted({str(row.get("evaluator_model_id")) for row in rows if row.get("evaluator_model_id")})
    evaluator_revisions = sorted({str(row.get("evaluator_model_revision")) for row in rows if row.get("evaluator_model_revision")})
    evaluator_identity_consistent = len(evaluator_model_ids) <= 1 and len(evaluator_revisions) <= 1
    evaluator_model_label = evaluator_model_ids[0] if len(evaluator_model_ids) == 1 else (", ".join(evaluator_model_ids) if evaluator_model_ids else None)

    phase_names = (
        "worker_start_to_research_brief",
        "research_brief_to_first_search",
        "search_activity_window",
        "first_evidence_ranking_to_draft",
        "claim_extraction_to_last_verification",
        "report_review_to_report_ready",
        "worker_total_from_progress_events",
    )
    component_phase_distributions: dict[str, dict[str, Any]] = {}
    for phase in phase_names:
        values = [
            float(row["metrics"]["operational_diagnostics"]["component_phase_timings_seconds"][phase])
            for row in completed
            if isinstance(
                row.get("metrics", {}).get("operational_diagnostics", {})
                .get("component_phase_timings_seconds", {}).get(phase),
                (int, float),
            )
        ]
        component_phase_distributions[phase] = {
            "mean": _average(values),
            "median": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "count": len(values),
        }

    verification_event_totals: Counter[str] = Counter()
    for row in completed:
        for status, count in (
            row.get("metrics", {}).get("operational_diagnostics", {})
            .get("claim_verification_event_status_counts", {}).items()
        ):
            verification_event_totals[str(status)] += int(count)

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
            "reference_scored_count": sum(
                1 for row in completed
                if isinstance(row.get("metrics", {}).get("end_to_end_answer", {}).get("exact_match"), (int, float))
            ),
            "semantic_judged_count": sum(
                1 for row in completed
                if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
                in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}
            ),
            "semantic_judge_coverage_rate": (
                round(
                    sum(
                        1 for row in completed
                        if row.get("metrics", {}).get("independent_judge", {}).get("answer_verdict")
                        in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}
                    ) / len(completed),
                    6,
                )
                if completed else None
            ),
            "factual_correctness_judged_count": sum(
                1 for row in completed
                if isinstance(row.get("metrics", {}).get("independent_judge", {}).get("factual_correctness_score"), (int, float))
            ),
            "faithfulness_judged_count": sum(
                1 for row in completed
                if isinstance(row.get("metrics", {}).get("independent_judge", {}).get("faithfulness_score"), (int, float))
            ),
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
            "judge_model": evaluator_model_label,
            "judge_model_ids_observed": evaluator_model_ids,
            "judge_revisions_observed": evaluator_revisions,
            "judge_identity_consistent": evaluator_identity_consistent,
            "judge_independence": "separate evaluator Modal container and vLLM process; same checkpoint/revision as production agent",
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
            "mean_claim_judgment_coverage_rate": average_field("claim_judgment_coverage_rate", "independent_judge"),
            "mean_claim_to_evidence_support_rate": average_field("claim_to_evidence_support_rate", "independent_judge"),
            "mean_unsupported_claim_rate": average_field("unsupported_claim_rate", "independent_judge"),
            "mean_citation_support_rate": average_field("citation_support_rate", "independent_judge"),
            "judge_model": evaluator_model_label,
            "judge_revisions_observed": evaluator_revisions,
            "judge_identity_consistent": evaluator_identity_consistent,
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
        "component_phase_timing_distributions_seconds": component_phase_distributions,
        "claim_verification_event_status_counts": dict(sorted(verification_event_totals.items())),
        "search_diagnostics": {
            "mean_search_started_count": _average([
                float(row["metrics"]["search_diagnostics"]["search_started_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("search_diagnostics", {}).get("search_started_count"), (int, float))
            ]),
            "mean_sources_found_event_count": _average([
                float(row["metrics"]["search_diagnostics"]["sources_found_event_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("search_diagnostics", {}).get("sources_found_event_count"), (int, float))
            ]),
            "mean_retrieved_unique_url_count": _average([
                float(row["metrics"]["search_diagnostics"]["retrieved_unique_url_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("search_diagnostics", {}).get("retrieved_unique_url_count"), (int, float))
            ]),
            "mean_final_ranked_evidence_count": _average([
                float(row["metrics"]["search_diagnostics"]["final_ranked_evidence_count"])
                for row in completed
                if isinstance(row.get("metrics", {}).get("search_diagnostics", {}).get("final_ranked_evidence_count"), (int, float))
            ]),
            "total_search_warning_count": sum(
                int(row.get("metrics", {}).get("search_diagnostics", {}).get("search_warning_count", 0))
                for row in completed
            ),
        },
    }


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)


def _event_counts(progress: dict[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in progress.get("events") or []:
        if isinstance(event, dict) and event.get("type"):
            counts[str(event["type"])] += 1
    return dict(sorted(counts.items()))


def _component_phase_timings(events: list[dict[str, Any]]) -> dict[str, float | None]:
    """Derive coarse phase wall-time windows from timestamped user-facing events."""
    by_type: dict[str, list[datetime]] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("type") or "")
        created_at = event.get("created_at")
        if not event_type or not created_at:
            continue
        try:
            timestamp = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        except ValueError:
            continue
        by_type.setdefault(event_type, []).append(timestamp)

    def first(name: str) -> datetime | None:
        values = by_type.get(name) or []
        return min(values) if values else None

    def last(name: str) -> datetime | None:
        values = by_type.get(name) or []
        return max(values) if values else None

    def elapsed(start: datetime | None, end: datetime | None) -> float | None:
        if start is None or end is None:
            return None
        return round(max(0.0, (end - start).total_seconds()), 3)

    return {
        "worker_start_to_research_brief": elapsed(first("worker_started"), first("research_brief")),
        "research_brief_to_first_search": elapsed(first("research_brief"), first("search_started")),
        "search_activity_window": elapsed(first("search_started"), last("sources_found")),
        "first_evidence_ranking_to_draft": elapsed(first("evidence_ranked"), first("interim_findings")),
        "claim_extraction_to_last_verification": elapsed(first("claims_extracted"), last("claim_verified")),
        "report_review_to_report_ready": elapsed(first("report_review"), first("report_ready")),
        "worker_total_from_progress_events": elapsed(first("worker_started"), last("worker_completed")),
    }


def _event_status_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for event in events:
        if isinstance(event, dict) and event.get("type") == "claim_verified":
            counts[str(event.get("status") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _worker_execution_seconds(progress: dict[str, Any]) -> float | None:
    events = [
        event for event in (progress.get("events") or [])
        if isinstance(event, dict) and event.get("type") in {"worker_started", "worker_completed"}
    ]
    start = next((event for event in events if event.get("type") == "worker_started"), None)
    end = next((event for event in events if event.get("type") == "worker_completed"), None)
    if not start or not end:
        return None
    try:
        started = datetime.fromisoformat(str(start["created_at"]).replace("Z", "+00:00"))
        finished = datetime.fromisoformat(str(end["created_at"]).replace("Z", "+00:00"))
        return round(max(0.0, (finished - started).total_seconds()), 3)
    except (KeyError, TypeError, ValueError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_production_frames_experiment(
    records: list[ExternalBenchmarkItem],
    input_path: str | Path,
    output_dir: str | Path,
    *,
    limit: int,
    offset: int = 0,
    seed: int = 42,
    sample_mode: str = "contiguous",
    k: int = 10,
    agent_model_id: str,
    agent_model_revision: str,
    agent_hub_main_sha_at_evaluation: str | None = None,
    agent_deployment_commit: str | None = None,
    agent_deployment_branch: str | None = None,
    evaluator_model_id: str,
    evaluator_model_revision: str,
    source_commit: str | None,
    call_research: Callable[[ExternalBenchmarkItem, str], tuple[dict[str, Any], dict[str, Any]]],
    extract_answer: Callable[[ExternalBenchmarkItem, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Run a reproducible FRAMES slice through the deployed production Modal worker."""
    if offset < 0:
        raise ValueError("offset must be non-negative.")
    if limit < 1 or k < 1:
        raise ValueError("limit and k must be positive.")
    if len(records) != 824:
        raise ValueError(f"Expected the complete 824-question FRAMES split; received {len(records)} records.")
    if sample_mode == "contiguous":
        selected = records[offset:offset + limit]
        sample_strategy = "contiguous_original_order"
    elif sample_mode == "seeded_random":
        if offset != 0:
            raise ValueError("seeded_random sampling requires offset=0.")
        selected = select_frames_sample(records, limit=limit, seed=seed)
        sample_strategy = "random_sample_sorted_by_original_id"
    else:
        raise ValueError("sample_mode must be contiguous or seeded_random.")
    if not selected:
        raise ValueError("The selected FRAMES batch is empty.")
    if len({item.task_id for item in records}) != 824:
        raise ValueError("FRAMES record IDs are not unique; refusing to run the benchmark.")

    source_path = Path(input_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    predictions_path = destination / "predictions.jsonl"
    summary_path = destination / "summary.json"
    manifest_path = destination / "run_manifest.json"
    if predictions_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Run output already exists at {destination}; choose a new batch directory.")

    input_manifest_path = source_path.with_name(source_path.name + ".manifest.json")
    upstream_manifest = (
        json.loads(input_manifest_path.read_text(encoding="utf-8"))
        if input_manifest_path.is_file() else None
    )
    dataset_manifest = {
        "manifest_version": "1.0",
        "dataset_id": "frames",
        "dataset_name": "FRAMES: Factuality, Retrieval, And reasoning MEasurement Set",
        "dataset_split": "test",
        "upstream_revision": (upstream_manifest or {}).get("upstream_revision"),
        "source_path": str(source_path),
        "source_sha256": _sha256(source_path),
        "record_count": len(records),
        "unique_question_id_count": len({item.task_id for item in records}),
        "records": [
            {
                "question_id": item.task_id,
                "question": item.question,
                "reference_answer": item.reference_answer,
                "relevant_article_urls": (item.annotations or {}).get("relevant_article_urls", []),
                "reasoning_types": (item.annotations or {}).get("reasoning_types", []),
            }
            for item in records
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file_modified": False,
    }
    (destination / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = {
        "dataset_id": "frames",
        "dataset_split": "test",
        "dataset_record_count": len(records),
        "dataset_manifest_path": str(destination / "dataset_manifest.json"),
        "selected_task_ids": [item.task_id for item in selected],
        "sample_strategy": sample_strategy,
        "sample_seed": seed,
        "offset": offset,
        "limit": limit,
        "retrieval_k": k,
        "input_path": str(source_path),
        "input_sha256": _sha256(source_path),
        "upstream_input_manifest": upstream_manifest,
        "evaluation_harness_commit": source_commit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "agent": {
            "runtime": "deployed_production_modal_worker",
            "application": "multi-agent-ai-researcher",
            "worker_class": "SnapshotEnabledResearchWorker",
            "model_id": agent_model_id,
            "resolved_revision": agent_model_revision,
            "production_resolved_revision_status": (
                "verified_from_deployed_worker_warmup"
                if agent_model_revision and agent_model_revision != "not_exposed_by_production_worker"
                else "not_exposed_by_deployed_worker_warmup"
            ),
            "hub_main_sha_at_evaluation": agent_hub_main_sha_at_evaluation,
            "hub_sha_note": "The loaded production revision is taken from the deployed worker warm-up response.",
            "production_deployment_source_commit": agent_deployment_commit,
            "production_deployment_source_branch": agent_deployment_branch,
            "production_deployment_source_commit_status": (
                "verified_from_deployed_worker_warmup"
                if agent_deployment_commit else "not_exposed_by_deployed_worker"
            ),
            "serving_engine": "vLLM",
            "quantization": "AWQ INT4",
            "activation_dtype": "BF16",
            "speculative_decoding": "Qwen3.5 MTP, one token",
            "gpu": "Modal L4",
            "context_length": 32768,
            "max_sequences_per_worker": 8,
        },
        "evaluator": {
            "model_id": evaluator_model_id,
            "resolved_revision": evaluator_model_revision,
            "role": "independent_answer_extraction_and_evidence_judgment",
            "independence": (
                "separate evaluator instance, prompt and scoring stage; same Qwen3.5-4B checkpoint "
                "and immutable revision as the production agent; automated not human-adjudicated"
            ),
            "same_checkpoint_as_agent": evaluator_model_id == agent_model_id,
            "same_resolved_revision_as_agent": evaluator_model_revision == agent_model_revision,
        },
        "scoring_notes": {
            "gold_scored": [
                "FRAMES normalized exact match",
                "FRAMES token F1",
                "retrieval precision/recall/MRR/nDCG and hit rate against FRAMES relevant Wikipedia article URLs",
                "category-level answer metrics using FRAMES multi-label reasoning types",
            ],
            "model_judged": [
                "semantic answer verdict",
                "factual correctness rubric score",
                "faithfulness rubric score",
                "claim-to-evidence and citation support judgments",
            ],
            "diagnostic_only": [
                "planning facets and query coverage",
                "citation ID integrity",
                "agent verifier statuses and evidence-span self-consistency",
                "constraint extraction and constraint audit",
                "production report self-review",
                "search progress and workflow timings",
            ],
            "limitations": (
                "FRAMES has no gold plans, claim labels, adjudicated citation-to-claim supports or gold constraints. "
                "Verifier precision/recall cannot be computed from FRAMES labels alone. The independent judge is "
                "model-assisted and not human-adjudicated."
            ),
        },
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with predictions_path.open("w", encoding="utf-8") as output:
        for item in selected:
            request_id = f"frames-{uuid.uuid4().hex}"
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            row: dict[str, Any] = {
                "dataset_id": "frames",
                "task_id": item.task_id,
                "question": item.question,
                "reference_answer": item.reference_answer,
                "reasoning_types": (item.annotations or {}).get("reasoning_types", []),
                "relevant_article_urls": (item.annotations or {}).get("relevant_article_urls", []),
                "request_id": request_id,
                "started_at": started_at,
                "agent_model_id": agent_model_id,
                "agent_model_revision": agent_model_revision,
                "agent_hub_main_sha_at_evaluation": agent_hub_main_sha_at_evaluation,
                "agent_deployment_commit": agent_deployment_commit,
                "agent_deployment_branch": agent_deployment_branch,
                "evaluator_model_id": evaluator_model_id,
                "evaluator_model_revision": evaluator_model_revision,
            }
            try:
                report, progress = call_research(item, request_id)
                if not isinstance(report, dict) or not isinstance(progress, dict):
                    raise TypeError("Production research callback must return report and progress objects.")
                try:
                    extraction = extract_answer(item, report)
                    if not isinstance(extraction, dict):
                        raise TypeError("Evaluator callback must return a dictionary.")
                except Exception as judge_error:  # noqa: BLE001 - preserve successful agent output when judge fails.
                    extraction = {
                        "predicted_answer": "",
                        "judge_status": "failed",
                        "judge_error": f"{type(judge_error).__name__}: {judge_error}",
                        "extractor_model": evaluator_model_id,
                        "extractor_revision": evaluator_model_revision,
                        "extractor_type": "independent_model_answer_extraction_failed",
                        "judge_type": "independent_model_llm_judge",
                    }

                events = list(progress.get("events") or [])
                scored = score_frames_production_report(
                    item,
                    {
                        "report": report,
                        "answer_extraction": extraction,
                        "production_model": progress.get("production_model"),
                        "production_model_usage": progress.get("production_model_usage"),
                        "production_model_cost": progress.get("production_model_cost"),
                    },
                    k=k,
                    progress_events=events,
                )
                timings = progress.get("timings") if isinstance(progress.get("timings"), dict) else {}
                total_wall_seconds = round(time.perf_counter() - started, 3)
                scored["metrics"]["operational_diagnostics"] = {
                    "total_wall_seconds_including_modal_queue": total_wall_seconds,
                    "queue_to_worker_seconds": timings.get("queue_to_worker_seconds"),
                    "worker_execution_seconds": _worker_execution_seconds(progress),
                    "worker_phase_timings_seconds": timings,
                    "component_phase_timings_seconds": _component_phase_timings(events),
                    "component_execution_event_counts": _event_counts(progress),
                    "claim_verification_event_status_counts": _event_status_counts(events),
                    "agent_prompt_tokens": (
                        progress.get("production_model_usage", {}).get("prompt_tokens")
                        if isinstance(progress.get("production_model_usage"), dict) else None
                    ),
                    "agent_completion_tokens": (
                        progress.get("production_model_usage", {}).get("completion_tokens")
                        if isinstance(progress.get("production_model_usage"), dict) else None
                    ),
                    "agent_token_usage": (
                        progress.get("production_model_usage", {}).get("total_tokens")
                        if isinstance(progress.get("production_model_usage"), dict) else None
                    ),
                    "agent_token_usage_status": (
                        progress.get("production_model_usage", {}).get("usage_status", "unavailable")
                        if isinstance(progress.get("production_model_usage"), dict) else "unavailable"
                    ),
                    "estimated_production_compute_cost_usd": (
                        progress.get("production_model_cost", {}).get("estimated_total_compute_cost_usd")
                        if isinstance(progress.get("production_model_cost"), dict) else None
                    ),
                    "cost_status": (
                        progress.get("production_model_cost", {}).get("estimate_status", "unavailable")
                        if isinstance(progress.get("production_model_cost"), dict) else "unavailable"
                    ),
                }
                row.update({
                    "status": "completed",
                    "evaluation_status": "judge_failed" if extraction.get("judge_status") == "failed" else "scored",
                    "report": report,
                    "answer_extraction": extraction,
                    "metrics": scored["metrics"],
                    "retrieved_source_urls": scored["retrieved_source_urls"],
                    "predicted_answer": scored["predicted_answer"],
                    "progress_status": progress.get("status"),
                    "progress_stage": progress.get("stage"),
                    "progress_events": events,
                    "worker_timings": timings,
                    "production_model": progress.get("production_model"),
                    "production_model_usage": progress.get("production_model_usage"),
                    "production_model_cost": progress.get("production_model_cost"),
                })
            except Exception as exc:  # noqa: BLE001 - record the failed case and continue the batch.
                error_type = type(exc).__name__
                message = str(exc)
                lowered = f"{error_type} {message}".lower()
                failure_class = (
                    "infrastructure"
                    if any(token in lowered for token in (
                        "timeout", "connection", "modal", "503", "429", "unavailable",
                        "network", "resourceexhausted", "deadline",
                    ))
                    else "agent_or_workflow"
                )
                row.update({
                    "status": "failed",
                    "failure_class": failure_class,
                    "error": f"{error_type}: {message}",
                    "total_wall_seconds_including_modal_queue": round(time.perf_counter() - started, 3),
                })
            row["finished_at"] = datetime.now(timezone.utc).isoformat()
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()

    with predictions_path.open("r", encoding="utf-8") as handle:
        all_rows = [json.loads(line) for line in handle if line.strip()]
    summary = summarize_production_frames_run(all_rows)
    latency_values = sorted(
        float(row["metrics"]["operational_diagnostics"]["total_wall_seconds_including_modal_queue"])
        for row in all_rows
        if row.get("status") == "completed"
        and isinstance(row.get("metrics", {}).get("operational_diagnostics", {}).get("total_wall_seconds_including_modal_queue"), (int, float))
    )

    def percentile(values: list[float], quantile: float) -> float | None:
        if not values:
            return None
        position = (len(values) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        fraction = position - lower
        return round(values[lower] * (1 - fraction) + values[upper] * fraction, 3)

    production_usage_rows = [
        row.get("production_model_usage")
        for row in all_rows
        if isinstance(row.get("production_model_usage"), dict)
    ]
    reported_usage_rows = [
        row for row in production_usage_rows if row.get("usage_status") in {"complete", "partial"}
    ]
    summary["production_model_usage"] = {
        "usage_status": (
            "complete"
            if production_usage_rows and all(row.get("usage_status") == "complete" for row in production_usage_rows)
            else "partial" if reported_usage_rows else "unavailable"
        ),
        "model_id": "axteam/Qwen3.5-4B-AWQ-4bit",
        "prompt_tokens_total": (
            sum(int(row.get("prompt_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "completion_tokens_total": (
            sum(int(row.get("completion_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "total_tokens": (
            sum(int(row.get("total_tokens") or 0) for row in reported_usage_rows)
            if reported_usage_rows else None
        ),
        "reported_request_count": sum(int(row.get("reported_usage_request_count") or 0) for row in production_usage_rows),
        "missing_usage_request_count": sum(int(row.get("missing_usage_request_count") or 0) for row in production_usage_rows),
    }
    production_cost_rows = [
        row.get("production_model_cost")
        for row in all_rows
        if isinstance(row.get("production_model_cost"), dict)
        and isinstance(row["production_model_cost"].get("estimated_total_compute_cost_usd"), (int, float))
    ]
    summary["production_compute_cost"] = {
        "estimate_status": "estimated_lower_bound" if production_cost_rows else "unavailable",
        "currency": "USD",
        "estimated_total_compute_cost_usd": (
            round(sum(float(row["estimated_total_compute_cost_usd"]) for row in production_cost_rows), 8)
            if production_cost_rows else None
        ),
        "estimated_mean_compute_cost_per_question_usd": (
            round(
                sum(float(row["estimated_total_compute_cost_usd"]) for row in production_cost_rows)
                / len(production_cost_rows),
                8,
            )
            if production_cost_rows else None
        ),
        "priced_request_count": len(production_cost_rows),
        "cost_basis": (
            "Per-request Modal L4 + requested CPU + requested memory allocation estimate; excludes queue/startup, "
            "post-request idle, storage, egress, GCP and account-level adjustments."
        ),
    }

    summary["latency_diagnostics"] = {
        "mean_total_wall_seconds_including_modal_queue": _average(latency_values),
        "median_total_wall_seconds": percentile(latency_values, 0.50),
        "p95_total_wall_seconds": percentile(latency_values, 0.95),
        "mean_queue_to_worker_seconds": _average([
            float(row["metrics"]["operational_diagnostics"]["queue_to_worker_seconds"])
            for row in all_rows
            if row.get("status") == "completed"
            and isinstance(row.get("metrics", {}).get("operational_diagnostics", {}).get("queue_to_worker_seconds"), (int, float))
        ]),
        "mean_worker_execution_seconds": _average([
            float(row["metrics"]["operational_diagnostics"]["worker_execution_seconds"])
            for row in all_rows
            if row.get("status") == "completed"
            and isinstance(row.get("metrics", {}).get("operational_diagnostics", {}).get("worker_execution_seconds"), (int, float))
        ]),
        "search_execution_time": None,
        "retrieval_execution_time": None,
        "model_inference_time": None,
        "agent_tokens": None,
        "cost_per_question": None,
        "limitations": (
            "End-to-end wall time and worker queue/phase timings are captured. Per-search, per-retrieval, "
            "per-LLM timing and token usage are not exposed through the current production worker API/progress payload."
        ),
    }
    phase_names = (
        "worker_start_to_research_brief",
        "research_brief_to_first_search",
        "search_activity_window",
        "first_evidence_ranking_to_draft",
        "claim_extraction_to_last_verification",
        "report_review_to_report_ready",
        "worker_total_from_progress_events",
    )
    def distribution(values: list[float]) -> dict[str, float | int | None]:
        ordered = sorted(values)
        if not ordered:
            return {"mean": None, "median": None, "p95": None, "count": 0}
        def quantile(q: float) -> float:
            position = (len(ordered) - 1) * q
            lower = int(position)
            upper = min(lower + 1, len(ordered) - 1)
            fraction = position - lower
            return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)
        return {
            "mean": round(sum(ordered) / len(ordered), 3),
            "median": quantile(0.50),
            "p95": quantile(0.95),
            "count": len(ordered),
        }
    summary["component_phase_timing_distributions_seconds"] = {
        phase: distribution([
            float(row["metrics"]["operational_diagnostics"]["component_phase_timings_seconds"][phase])
            for row in all_rows
            if row.get("status") == "completed"
            and isinstance(
                row.get("metrics", {}).get("operational_diagnostics", {})
                .get("component_phase_timings_seconds", {}).get(phase),
                (int, float),
            )
        ])
        for phase in phase_names
    }
    summary["claim_verification_event_status_counts"] = {
        status: sum(
            int(row.get("metrics", {}).get("operational_diagnostics", {})
                .get("claim_verification_event_status_counts", {}).get(status, 0))
            for row in all_rows if row.get("status") == "completed"
        )
        for status in sorted({
            key
            for row in all_rows if row.get("status") == "completed"
            for key in row.get("metrics", {}).get("operational_diagnostics", {})
                .get("claim_verification_event_status_counts", {})
        })
    }
    summary["component_execution_event_counts"] = {
        name: sum(
            int(row.get("metrics", {}).get("operational_diagnostics", {}).get("progress_event_counts", {}).get(name, 0))
            for row in all_rows if row.get("status") == "completed"
        )
        for name in sorted({
            key
            for row in all_rows if row.get("status") == "completed"
            for key in row.get("metrics", {}).get("operational_diagnostics", {}).get("progress_event_counts", {})
        })
    }
    summary["source_manifest_sha256"] = manifest["input_sha256"]
    summary["batch_question_ids"] = manifest["selected_task_ids"]
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest.update({
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if not summary["failed_count"] else "completed_with_failures",
        "completed_count": summary["completed_count"],
        "failed_count": summary["failed_count"],
        "predictions_path": str(predictions_path),
        "summary_path": str(summary_path),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "status": manifest["status"],
        "summary": summary,
        "run_manifest_path": str(manifest_path),
        "predictions_path": str(predictions_path),
        "summary_path": str(summary_path),
    }
