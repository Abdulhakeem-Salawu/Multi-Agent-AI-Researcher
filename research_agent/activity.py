from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _excerpt(value: Any, limit: int = 480) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit] + ("…" if len(text) > limit else "")


def _event(event_type: str, title: str, message: str, **fields: Any) -> dict[str, Any]:
    return {
        "type": event_type,
        "title": title,
        "message": message,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **fields,
    }


def graph_activity_events(node_name: str, update: Any) -> list[dict[str, Any]]:
    """Convert public LangGraph node outputs into concise, user-facing activity events.

    Events contain search queries, retrieved source metadata/excerpts and structured
    findings. They intentionally do not contain prompts, model chain-of-thought or
    internal dependency/configuration data.
    """
    if not isinstance(update, dict):
        return []

    events: list[dict[str, Any]] = []

    if node_name in {"planner", "gap_planner"}:
        brief = update.get("research_brief") or {}
        if isinstance(brief, dict) and brief.get("facets"):
            events.append(
                _event(
                    "research_brief",
                    "Research brief prepared",
                    _excerpt(brief.get("objective") or "The research objectives have been structured.", 420),
                    required_dimensions=(brief.get("required_dimensions") or [])[:8],
                    facets=[
                        {
                            "facet_id": facet.get("facet_id"),
                            "label": facet.get("label"),
                            "objective": _excerpt(facet.get("objective"), 240),
                        }
                        for facet in (brief.get("facets") or [])[:8]
                        if isinstance(facet, dict)
                    ],
                )
            )
        tasks = update.get("tasks") or []
        for task in tasks:
            if not isinstance(task, dict):
                continue
            query = str(task.get("query") or "").strip()
            if query:
                events.append(
                    _event(
                        "search_started",
                        "Searching for evidence",
                        f'Looking up sources for: "{query}"',
                        query=query,
                        query_index=task.get("query_index"),
                    )
                )

    elif node_name == "constraint_extractor":
        constraints = update.get("constraints") or []
        if constraints:
            hard_count = sum(1 for item in constraints if item.get("strength") == "hard")
            events.append(
                _event(
                    "constraints_extracted",
                    "User constraints captured",
                    f"Captured {len(constraints)} explicit constraints ({hard_count} hard requirements).",
                    constraints=[
                        {
                            "category": item.get("category"),
                            "strength": item.get("strength"),
                            "instruction": _excerpt(item.get("instruction"), 240),
                        }
                        for item in constraints[:12]
                    ],
                )
            )

    elif node_name == "constraint_enforcer":
        audit = update.get("constraint_audit") or {}
        events.append(
            _event(
                "constraints_checked",
                "User constraints checked",
                _excerpt(
                    f"Constraint audit: {audit.get('status', 'not run')}. "
                    f"Hard requirements satisfied: {audit.get('all_hard_constraints_satisfied')}.",
                    360,
                ),
                audit_status=audit.get("status"),
                all_hard_constraints_satisfied=audit.get("all_hard_constraints_satisfied"),
                repair_attempts=audit.get("repair_attempts", 0),
            )
        )

    elif node_name == "researcher":
        results = update.get("search_results") or []
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            query = str(item.get("query") or "Research sources")
            grouped.setdefault(query, []).append(
                {
                    "title": _excerpt(item.get("title") or "Untitled source", 180),
                    "url": str(item.get("url") or ""),
                    "published_date": item.get("published_date"),
                    "excerpt": _excerpt(item.get("raw_content") or item.get("content")),
                }
            )
        for query, sources in grouped.items():
            events.append(
                _event(
                    "sources_found",
                    f"Found {len(sources)} source{'s' if len(sources) != 1 else ''}",
                    f'Retrieved {len(sources)} source{"s" if len(sources) != 1 else ""} for: "{query}"',
                    query=query,
                    sources=sources[:8],
                )
            )
        errors = update.get("search_errors") or []
        if errors:
            events.append(
                _event(
                    "search_warning",
                    "A search needs attention",
                    f"{len(errors)} search operation(s) could not return results.",
                    count=len(errors),
                )
            )

    elif node_name == "rank_evidence":
        sources = []
        for item in (update.get("ranked_results") or [])[:10]:
            if isinstance(item, dict):
                sources.append(
                    {
                        "source_id": item.get("source_id"),
                        "title": _excerpt(item.get("title"), 180),
                        "url": str(item.get("url") or ""),
                        "excerpt": _excerpt(item.get("evidence_text") or item.get("content")),
                        "relevance_score": item.get("relevance_score"),
                        "facet_ids": item.get("facet_ids") or [],
                        "retrieval_components": item.get("retrieval_components") or {},
                    }
                )
        events.append(
            _event(
                "evidence_ranked",
                "Evidence selected",
                f"The agent ranked {len(sources)} source(s) for the report.",
                sources=sources,
                facet_coverage=update.get("facet_coverage") or [],
            )
        )

    elif node_name == "writer" and update.get("draft_answer"):
        draft = str(update["draft_answer"])
        events.append(
            _event(
                "interim_findings",
                "Interim findings are ready",
                "The research writer has produced an evidence-linked draft for verification.",
                preview=_excerpt(draft, 1800),
            )
        )

    elif node_name == "claim_extraction":
        claims = []
        for item in (update.get("claim_candidates") or [])[:12]:
            if isinstance(item, dict):
                claims.append(
                    {
                        "claim_id": item.get("claim_id"),
                        "claim": _excerpt(item.get("claim"), 320),
                        "source_ids": item.get("cited_source_ids") or [],
                    }
                )
        if claims:
            events.append(
                _event(
                    "claims_extracted",
                    "Claims identified for verification",
                    f"The agent extracted {len(claims)} candidate claim(s) for evidence checks.",
                    claims=claims,
                )
            )

    elif node_name == "claim_verifier":
        for claim_id, item in (update.get("verification_results") or {}).items():
            if not isinstance(item, dict):
                continue
            events.append(
                _event(
                    "claim_verified",
                    "Claim verification completed",
                    f"Verification result: {str(item.get('status') or 'unknown').replace('_', ' ')}.",
                    claim_id=claim_id,
                    claim=_excerpt(item.get("claim"), 320),
                    status=item.get("status"),
                    confidence=item.get("confidence"),
                    supporting_evidence=[
                        _excerpt(span.get("quote"), 240)
                        for span in (item.get("supporting_evidence") or [])[:2]
                        if isinstance(span, dict)
                    ],
                    contradicting_evidence=[
                        _excerpt(span.get("quote"), 240)
                        for span in (item.get("contradicting_evidence") or [])[:2]
                        if isinstance(span, dict)
                    ],
                )
            )

    elif node_name == "report_reviewer" and isinstance(update.get("report_review"), dict):
        review = update["report_review"]
        events.append(
            _event(
                "report_review",
                "Report quality review completed",
                _excerpt(review.get("rationale") or "The report reviewer returned its assessment.", 520),
                status=review.get("status"),
                overall_score=review.get("overall_score"),
                ready_for_publication=review.get("ready_for_publication"),
                issues=[_excerpt(value, 200) for value in (review.get("issues") or [])[:4]],
            )
        )

    elif node_name == "finalize" and isinstance(update.get("report"), dict):
        report = update["report"]
        events.append(
            _event(
                "report_ready",
                "Research report assembled",
                "The final report has been assembled from the retrieved evidence and verification results.",
                source_count=len(report.get("sources") or []),
                claim_count=len(report.get("claim_verifications") or []),
                research_rounds=report.get("research_rounds", 0),
            )
        )

    return events
