from __future__ import annotations

from research_agent.activity import graph_activity_events


def test_planner_activity_exposes_search_queries():
    events = graph_activity_events(
        "planner",
        {
            "tasks": [
                {"query": "robotics foundation models 2026", "query_index": 0},
                {"query": "autonomous agents industrial deployment", "query_index": 1},
            ]
        },
    )

    assert len(events) == 2
    assert events[0]["type"] == "search_started"
    assert "robotics foundation models" in events[0]["query"]


def test_researcher_activity_exposes_retrieved_sources_without_internal_reasoning():
    events = graph_activity_events(
        "researcher",
        {
            "search_results": [
                {
                    "query": "robotics foundation models",
                    "title": "Research paper",
                    "url": "https://example.org/paper",
                    "published_date": "2026-10-01",
                    "content": "A retrieved summary of the source.",
                }
            ]
        },
    )

    assert len(events) == 1
    assert events[0]["type"] == "sources_found"
    assert events[0]["sources"][0]["title"] == "Research paper"
    assert events[0]["sources"][0]["excerpt"] == "A retrieved summary of the source."


def test_claim_verification_activity_only_includes_status_and_evidence():
    events = graph_activity_events(
        "claim_verifier",
        {
            "verification_results": {
                "C123": {
                    "claim": "The system was evaluated in a field trial.",
                    "status": "supported",
                    "confidence": 0.91,
                    "reasoning": "Internal model reasoning that should not be shown.",
                    "supporting_evidence": [
                        {"quote": "The field trial included 120 participants."}
                    ],
                    "contradicting_evidence": [],
                }
            }
        },
    )

    assert events[0]["type"] == "claim_verified"
    assert events[0]["status"] == "supported"
    assert events[0]["supporting_evidence"] == [
        "The field trial included 120 participants."
    ]
    assert "reasoning" not in events[0]
