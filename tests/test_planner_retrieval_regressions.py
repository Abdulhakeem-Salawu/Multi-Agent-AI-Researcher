from __future__ import annotations

from datetime import datetime, timezone

import pytest

from research_agent.graph import _coerce_research_brief, _fallback_research_brief
from research_core.retrieval import rank_hits_detailed
from research_core.schemas import RetrievedHit


def _hit(url: str, title: str, content: str) -> RetrievedHit:
    return RetrievedHit(
        title=title,
        url=url,
        content=content,
        score=0.9,
        query="primary query",
        query_index=0,
        result_index=0,
        retrieved_at=datetime.now(timezone.utc),
    )


class FixedScorer:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def score(self, query: str, documents: list[str]) -> list[float]:
        return self.values


def test_weak_relative_neural_scores_do_not_mark_facet_as_covered():
    hit = _hit(
        "https://example.org/unrelated",
        "General energy overview",
        "This document discusses broad energy policy and electricity markets.",
    )

    ranked = rank_hits_detailed(
        "Research solid-state batteries for electric vehicles",
        [hit],
        top_k=1,
        semantic_scorer=FixedScorer([0.51]),
        reranker=FixedScorer([0.48]),
        facet_queries={"battery-performance": "solid-state battery cycle life energy density"},
    )

    assert len(ranked) == 1
    assert ranked[0].components["semantic"] == pytest.approx(0.51)
    assert ranked[0].components["reranker"] == pytest.approx(0.48)
    assert "battery-performance" not in ranked[0].facet_ids


def test_strong_absolute_neural_scores_can_mark_facet_as_covered():
    hit = _hit(
        "https://example.org/battery",
        "Solid-state battery cycle life",
        "Solid-state battery tests report cycle life and energy density improvements.",
    )

    ranked = rank_hits_detailed(
        "Research solid-state batteries for electric vehicles",
        [hit],
        top_k=1,
        semantic_scorer=FixedScorer([0.78]),
        reranker=FixedScorer([0.72]),
        facet_queries={"battery-performance": "solid-state battery cycle life energy density"},
    )

    assert "battery-performance" in ranked[0].facet_ids


def test_neural_scorers_must_return_one_finite_score_per_candidate():
    hit = _hit(
        "https://example.org/one",
        "A document",
        "Some evidence text.",
    )

    with pytest.raises(ValueError, match="returned 0 scores for 1 documents"):
        rank_hits_detailed(
            "A research question with enough detail",
            [hit],
            semantic_scorer=FixedScorer([]),
        )

    with pytest.raises(ValueError, match="non-finite"):
        rank_hits_detailed(
            "A research question with enough detail",
            [hit],
            reranker=FixedScorer([float("nan")]),
        )


def test_planner_preserves_required_dimensions_that_have_no_explicit_facet():
    brief = _coerce_research_brief(
        {
            "objective": "Assess emerging robotics opportunities in logistics.",
            "scope": "Focus on demonstrated technical and industrial evidence.",
            "required_dimensions": [
                "Technical novelty",
                "Experimental validation",
                "Commercial adoption",
                "Implementation feasibility",
            ],
            "facets": [
                {
                    "facet_id": "novelty",
                    "label": "Technical novelty",
                    "objective": "Identify the specific technical advances.",
                    "search_queries": ["robotics technical novelty research"],
                },
                {
                    "facet_id": "validation",
                    "label": "Experimental validation",
                    "objective": "Find controlled evaluations and reproducible results.",
                    "search_queries": ["robotics experimental validation studies"],
                },
            ],
        },
        "Find emerging robotics opportunities in logistics.",
        max_queries=2,
    )

    labels = {facet.label for facet in brief.facets}
    assert "Commercial adoption" in labels
    assert "Implementation feasibility" in labels
    assert len([query for facet in brief.facets for query in facet.search_queries]) == 2
    assert all(dimension in brief.required_dimensions for dimension in labels)


def test_planner_keeps_unqueried_fallback_facets_for_follow_up_research():
    brief = _fallback_research_brief(
        "Find recent robotics breakthroughs that are feasible but not yet widely adopted in industry.",
        max_queries=2,
    )

    assert len(brief.facets) > 2
    assert sum(bool(facet.search_queries) for facet in brief.facets) == 2
    assert any(not facet.search_queries for facet in brief.facets)
    assert len(brief.required_dimensions) == len(brief.facets)
