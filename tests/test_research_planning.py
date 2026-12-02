from __future__ import annotations

from research_agent.dependencies import ResearchDependencies
from research_agent.graph import _coerce_research_brief, _fallback_research_brief, build_research_graph
from research_core.schemas import SearchHit
from research_core.search import StaticSearchProvider


def test_structured_planner_brief_preserves_facets_and_respects_query_budget():
    brief = _coerce_research_brief(
        {
            "objective": "Identify emerging robotics systems suitable for logistics.",
            "scope": "Focus on demonstrated systems and industrial feasibility.",
            "timeframe": "2024-2026",
            "required_dimensions": [
                "Technical novelty",
                "Evidence",
                "Feasibility",
                "Industry adoption",
            ],
            "constraints": ["Use peer-reviewed or primary sources where possible."],
            "exclusions": ["Exclude speculative concepts without demonstrations."],
            "facets": [
                {
                    "facet_id": "novelty",
                    "label": "Technical novelty",
                    "objective": "Identify the novel technical capabilities.",
                    "search_queries": ["robotics foundation models technical novelty", "robotics new capabilities 2025"],
                },
                {
                    "facet_id": "evidence",
                    "label": "Experimental evidence",
                    "objective": "Find controlled experiments and field evaluations.",
                    "search_queries": ["robotics field evaluation logistics"],
                },
                {
                    "facet_id": "adoption",
                    "label": "Industrial adoption",
                    "objective": "Check real industrial deployments and barriers.",
                    "search_queries": ["robotics logistics industrial deployments"],
                },
            ],
        },
        "Find recent robotics developments for logistics.",
        max_queries=3,
    )

    assert brief.objective.startswith("Identify emerging robotics")
    assert brief.timeframe == "2024-2026"
    assert len(brief.facets) == 4
    assert sum(len(facet.search_queries) for facet in brief.facets) == 3
    assert {"novelty", "evidence", "adoption"}.issubset(
        {facet.facet_id for facet in brief.facets}
    )
    assert any(facet.label == "Feasibility" for facet in brief.facets)


def test_legacy_query_array_is_migrated_to_facet_brief():
    brief = _coerce_research_brief(
        ["BM25 ranking method", "Dense retrieval semantic search"],
        "Compare lexical and semantic retrieval.",
        max_queries=4,
    )

    assert len(brief.facets) == 2
    assert brief.facets[0].search_queries == ["BM25 ranking method"]
    assert brief.facets[1].search_queries == ["Dense retrieval semantic search"]


def test_fallback_brief_splits_research_dimensions_for_industry_opportunity_question():
    brief = _fallback_research_brief(
        "Find recent robotics breakthroughs that are feasible but not yet widely adopted in industry.",
        max_queries=5,
    )

    labels = {facet.label for facet in brief.facets}
    assert "Direct answer and core evidence" in labels
    assert "Recent developments" in labels
    assert "Implementation and real-world adoption" in labels
    assert len(brief.facets) <= 5


def test_graph_persists_structured_brief_and_reports_facet_coverage():
    provider = StaticSearchProvider(
        [
            SearchHit(
                title="Robotics field evaluation",
                url="https://example.org/robotics",
                content=(
                    "A field evaluation tested autonomous mobile robots in warehouse operations. "
                    "The study measured inventory accuracy and deployment reliability."
                ),
                score=0.95,
            )
        ]
    )
    graph = build_research_graph(
        ResearchDependencies(
            search_provider=provider,
            llm=None,
            max_queries=3,
            max_results_per_query=5,
            max_evidence_sources=5,
        )
    )

    result = graph.invoke(
        {"question": "What evidence supports autonomous warehouse robots improving inventory accuracy?"}
    )
    report = result["report"]

    assert report["research_brief"]["objective"]
    assert report["research_brief"]["facets"]
    assert report["facet_coverage"]
    assert report["sources"]
    assert all("retrieval_components" in source for source in report["sources"])
