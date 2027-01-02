from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_verification_results(
    existing: dict[str, dict[str, Any]],
    updates: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge parallel verifier outputs; newer verification for a claim replaces older output."""
    return {**existing, **updates}


class ResearchState(TypedDict, total=False):
    question: str
    research_question: str
    source_urls: list[str]
    source_url_metadata: list[str]
    source_url_errors: list[str]
    follow_up_requests: list[str]
    user_url_results: list[dict[str, Any]]
    constraints: list[dict[str, Any]]
    constraint_errors: list[str]
    constraint_audit: dict[str, Any]
    constraint_filter_events: Annotated[list[str], operator.add]
    research_brief: dict[str, Any]
    facet_coverage: list[dict[str, Any]]
    max_queries: int
    max_results_per_query: int
    max_research_rounds: int
    research_round: int
    total_research_tasks: int
    query_plan: Annotated[list[str], operator.add]
    tasks: list[dict[str, Any]]
    search_results: Annotated[list[dict[str, Any]], operator.add]
    search_errors: Annotated[list[str], operator.add]
    planning_errors: Annotated[list[str], operator.add]
    ranked_results: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    source_map: dict[str, str]
    draft_answer: str
    claims: list[dict[str, Any]]
    claim_candidates: list[dict[str, Any]]
    verification_results: Annotated[
        dict[str, dict[str, Any]],
        merge_verification_results,
    ]
    verification_errors: Annotated[list[str], operator.add]
    report_review: dict[str, Any]
    limitations: list[str]
    report: dict[str, Any]
