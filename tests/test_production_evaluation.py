from __future__ import annotations

from evaluation.external.models import ExternalBenchmarkItem
from evaluation.external.production_runner import (
    _canonical_article_url,
    _component_phase_timings,
    score_frames_production_report,
    select_frames_sample,
    summarize_production_frames_run,
)


def make_item(task_id: str = "1") -> ExternalBenchmarkItem:
    return ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi_hop_qa",
        task_id=task_id,
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset_provided_gold_answer_and_relevant_articles",
        annotations={
            "relevant_article_urls": ["https://en.wikipedia.org/wiki/Example_City"],
            "reasoning_types": ["multi-hop"],
        },
        metadata={"relevant_article_count": 1},
        license_id="Apache-2.0",
    )


def make_execution() -> dict:
    return {
        "model_id": "axteam/Qwen3.5-4B-AWQ-4bit",
        "model_revision": "resolved-sha",
        "answer_extraction": {
            "predicted_answer": "Example City",
            "extractor_model": "independent-judge",
            "answer_extraction_reason": "Copied verbatim from the production report answer field.",
            "judge_type": "independent_model_llm_judge",
            "judgment": {
                "answer_verdict": "correct",
                "factual_correctness_score": 4,
                "faithfulness_score": 4,
                "claims_expected_for_judgment": 1,
                "citation_support_rate": 1.0,
                "citation_claim_reviews": [
                    {
                        "claim_id": "claim-1",
                        "verdict": "supported",
                        "cited_source_ids": ["S1"],
                        "reason": "Direct quote support.",
                        "evidence_quote": "Example City is the capital of Exampleland.",
                    }
                ],
            },
        },
        "report": {
            "answer": "The capital is Example City [S1].",
            "sources": [
                {
                    "id": "S1",
                    "url": "https://en.wikipedia.org/wiki/Example_City",
                    "retrieved_excerpt": "Example City is the capital of Exampleland.",
                }
            ],
            "research_brief": {"facets": [{"facet_id": "f1"}]},
            "query_plan": ["Exampleland capital"],
            "facet_coverage": [{"status": "covered"}],
            "claims": [{"claim_id": "claim-1", "claim": "Example City is the capital.", "cited_sources": ["S1"]}],
            "claim_verifications": [
                {
                    "status": "supported",
                    "supporting_evidence": [
                        {
                            "source_id": "S1",
                            "quote": "Example City is the capital of Exampleland.",
                        }
                    ],
                    "contradicting_evidence": [],
                }
            ],
            "constraints": [],
            "constraint_audit": {
                "status": "not_run",
                "all_hard_constraints_satisfied": None,
            },
            "report_review": {
                "overall_score": 4.0,
                "completeness_score": 4.0,
                "analytical_depth_score": 3.0,
                "citation_quality_score": 4.0,
                "question_relevance_score": 5.0,
                "facet_coverage_score": 4.0,
                "ready_for_publication": True,
            },
        },
    }


def test_frames_sample_is_reproducible_and_respects_limit() -> None:
    records = [make_item(str(index)) for index in range(20)]
    first = select_frames_sample(records, limit=8, seed=42)
    second = select_frames_sample(records, limit=8, seed=42)
    assert [row.task_id for row in first] == [row.task_id for row in second]
    assert len(first) == 8
    assert len({row.task_id for row in first}) == 8


def test_production_report_scorecard_separates_gold_scores_from_diagnostics() -> None:
    scored = score_frames_production_report(make_item(), make_execution())
    metrics = scored["metrics"]

    assert metrics["end_to_end_answer"] == {"exact_match": 1.0, "token_f1": 1.0}
    assert metrics["retrieval"]["recall_at_k"] == 1.0
    assert metrics["planning_diagnostics"]["reported_facet_coverage_rate"] == 1.0
    assert metrics["citation_integrity"]["citation_id_precision"] == 1.0
    assert metrics["claim_verification_diagnostics"]["exact_quote_match_rate_against_report_excerpts"] == 1.0
    assert "does not supply gold" in metrics["claim_verification_diagnostics"]["interpretation"]
    assert metrics["independent_judge"]["answer_verdict"] == "correct"
    assert metrics["independent_judge"]["claim_to_evidence_support_rate"] == 1.0
    assert metrics["independent_judge"]["citation_support_rate"] == 1.0
    assert metrics["independent_judge"]["claim_judgment_coverage_rate"] == 1.0


def test_production_summary_keeps_judge_caveat_and_category_counts() -> None:
    scored = score_frames_production_report(make_item(), make_execution())
    scored["metrics"]["operational_diagnostics"] = {
        "component_phase_timings_seconds": {
            "worker_start_to_research_brief": 2.0,
            "search_activity_window": 6.0,
        },
        "claim_verification_event_status_counts": {"supported": 2, "unsupported": 1},
    }
    row = {
        "dataset_id": "frames",
        "task_id": "1",
        "status": "completed",
        "reasoning_types": ["multi-hop"],
        "metrics": scored["metrics"],
    }
    summary = summarize_production_frames_run([row])
    row["evaluator_model_id"] = "axteam/Qwen3.5-4B-AWQ-4bit"
    row["evaluator_model_revision"] = "immutable-evaluator-sha"
    summary = summarize_production_frames_run([row])
    assert summary["completed_count"] == 1
    assert summary["end_to_end_answer_metrics"]["judge_model"] == "axteam/Qwen3.5-4B-AWQ-4bit"
    assert summary["end_to_end_answer_metrics"]["judge_identity_consistent"] is True
    assert summary["end_to_end_answer_metrics"]["exact_match"] == 1.0
    assert summary["end_to_end_answer_metrics"]["judge_independence"] == "separate evaluator Modal container and vLLM process; same checkpoint/revision as production agent"
    assert summary["end_to_end_answer_metrics"]["semantic_answer_accuracy"] == 1.0
    assert summary["reasoning_type_counts"] == {"multi-hop": 1}
    assert summary["component_phase_timing_distributions_seconds"]["search_activity_window"]["mean"] == 6.0
    assert summary["retrieval_metrics_at_k"]["final_selected_at_10"]["recall_at_k"] == 1.0
    assert summary["claim_verification_event_status_counts"] == {"supported": 2, "unsupported": 1}



def test_canonical_wikipedia_url_matching_is_strict_but_normalizes_common_variants() -> None:
    desktop = "https://en.wikipedia.org/wiki/Example_City"
    mobile = "https://m.en.wikipedia.org/wiki/Example%20City?oldid=123#History"
    www = "http://www.en.wikipedia.org/wiki/Example_City/"
    unrelated = "https://en.wikipedia.org/wiki/Example_City_Park"

    assert _canonical_article_url(desktop) == _canonical_article_url(mobile)
    assert _canonical_article_url(desktop) == _canonical_article_url(www)
    assert _canonical_article_url(desktop) == _canonical_article_url("https://www.wikipedia.org/wiki/Example_City")
    assert _canonical_article_url(desktop) != _canonical_article_url(unrelated)
    assert _canonical_article_url("https://example.com/wiki/Example_City") != _canonical_article_url(desktop)



def test_component_phase_timings_are_derived_from_progress_event_timestamps() -> None:
    events = [
        {"type": "worker_started", "created_at": "2026-01-01T12:00:00+00:00"},
        {"type": "research_brief", "created_at": "2026-01-01T12:00:02+00:00"},
        {"type": "search_started", "created_at": "2026-01-01T12:00:03+00:00"},
        {"type": "sources_found", "created_at": "2026-01-01T12:00:09+00:00"},
        {"type": "evidence_ranked", "created_at": "2026-01-01T12:00:10+00:00"},
        {"type": "interim_findings", "created_at": "2026-01-01T12:00:15+00:00"},
        {"type": "claims_extracted", "created_at": "2026-01-01T12:00:16+00:00"},
        {"type": "claim_verified", "created_at": "2026-01-01T12:00:20+00:00", "status": "supported"},
        {"type": "claim_verified", "created_at": "2026-01-01T12:00:21+00:00", "status": "unsupported"},
        {"type": "report_review", "created_at": "2026-01-01T12:00:22+00:00"},
        {"type": "report_ready", "created_at": "2026-01-01T12:00:23+00:00"},
        {"type": "worker_completed", "created_at": "2026-01-01T12:00:24+00:00"},
    ]
    timings = _component_phase_timings(events)

    assert timings["worker_start_to_research_brief"] == 2.0
    assert timings["research_brief_to_first_search"] == 1.0
    assert timings["search_activity_window"] == 6.0
    assert timings["first_evidence_ranking_to_draft"] == 5.0
    assert timings["claim_extraction_to_last_verification"] == 5.0
    assert timings["report_review_to_report_ready"] == 1.0
    assert timings["worker_total_from_progress_events"] == 24.0


def test_component_phase_timings_return_none_when_events_are_missing() -> None:
    assert _component_phase_timings([])["search_activity_window"] is None



def test_summary_reports_denominators_when_one_judge_fails() -> None:
    scored = score_frames_production_report(make_item(), make_execution())
    good_row = {
        "dataset_id": "frames",
        "task_id": "1",
        "status": "completed",
        "evaluation_status": "scored",
        "reasoning_types": ["multi-hop"],
        "evaluator_model_id": "axteam/Qwen3.5-4B-AWQ-4bit",
        "evaluator_model_revision": "immutable-evaluator-sha",
        "metrics": scored["metrics"],
    }
    unjudged_row = {
        **good_row,
        "task_id": "2",
        "evaluation_status": "judge_failed",
        "metrics": {
            **scored["metrics"],
            "end_to_end_answer": {"exact_match": None, "token_f1": None},
            "independent_judge": {
                **scored["metrics"]["independent_judge"],
                "answer_verdict": None,
                "factual_correctness_score": None,
                "faithfulness_score": None,
            },
        },
    }
    summary = summarize_production_frames_run([good_row, good_row, unjudged_row])
    answer = summary["end_to_end_answer_metrics"]

    assert answer["reference_scored_count"] == 2
    assert answer["semantic_judged_count"] == 2
    assert answer["semantic_judge_coverage_rate"] == round(2 / 3, 6)
    assert answer["factual_correctness_judged_count"] == 2
    assert answer["faithfulness_judged_count"] == 2
    assert answer["judge_failure_count"] == 1
