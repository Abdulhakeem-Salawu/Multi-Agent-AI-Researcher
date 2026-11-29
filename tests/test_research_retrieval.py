from __future__ import annotations

from datetime import datetime, timezone

from research_core.retrieval import rank_hits_detailed
from research_core.schemas import RetrievedHit


def _hit(
    url: str,
    title: str,
    content: str,
    *,
    query: str = "primary search",
    query_index: int = 0,
    result_index: int = 0,
    score: float = 0.5,
    facet_ids: list[str] | None = None,
) -> RetrievedHit:
    return RetrievedHit(
        title=title,
        url=url,
        content=content,
        score=score,
        query=query,
        query_index=query_index,
        result_index=result_index,
        facet_ids=facet_ids or [],
        retrieved_at=datetime.now(timezone.utc),
    )


class FakeSemanticScorer:
    def score(self, query: str, documents: list[str]) -> list[float]:
        if "warehouse operations" in query.lower():
            return [0.95 if "inventory accuracy" in doc.lower() else 0.1 for doc in documents]
        if "commercial adoption" in query.lower():
            return [0.95 if "commercial deployment" in doc.lower() else 0.1 for doc in documents]
        return [0.9 if "inventory accuracy" in doc.lower() else 0.2 for doc in documents]


class FakeCrossEncoder:
    def score(self, query: str, documents: list[str]) -> list[float]:
        return [0.95 if "inventory accuracy" in doc.lower() else 0.1 for doc in documents]


def test_cross_encoder_can_overturn_provider_order_when_passage_is_more_relevant():
    broad = _hit(
        "https://example.org/automation",
        "Warehouse automation",
        "General warehouse automation and conveyor systems.",
        score=0.95,
    )
    relevant = _hit(
        "https://example.org/inventory",
        "Autonomous inventory counting",
        "Autonomous robots improve inventory accuracy through frequent shelf scans.",
        query="secondary search",
        query_index=1,
        score=0.45,
    )

    ranked = rank_hits_detailed(
        "How do autonomous robots improve inventory accuracy?",
        [broad, relevant],
        top_k=2,
        semantic_scorer=FakeSemanticScorer(),
        reranker=FakeCrossEncoder(),
    )

    assert ranked[0].hit.url == relevant.url
    assert ranked[0].components["semantic"] > ranked[1].components["semantic"]
    assert ranked[0].components["reranker"] > ranked[1].components["reranker"]


def test_rrf_combines_repeat_appearances_across_independent_searches():
    repeated = _hit(
        "https://example.org/repeated",
        "Document Alpha",
        "Unrelated corpus text.",
        query="first query",
        query_index=0,
        result_index=0,
    )
    repeated_again = _hit(
        "https://example.org/repeated",
        "Document Alpha",
        "Unrelated corpus text with more detail.",
        query="second query",
        query_index=1,
        result_index=0,
        facet_ids=["facet-two"],
    )
    first_only = _hit(
        "https://example.org/first",
        "Document Beta",
        "Unrelated corpus text.",
        query="first query",
        query_index=0,
        result_index=1,
    )
    second_only = _hit(
        "https://example.org/second",
        "Document Gamma",
        "Unrelated corpus text.",
        query="second query",
        query_index=1,
        result_index=1,
    )

    ranked = rank_hits_detailed(
        "A topic with no lexical overlap",
        [repeated, first_only, repeated_again, second_only],
        top_k=3,
    )

    assert ranked[0].hit.url == repeated.url
    assert "facet-two" in ranked[0].hit.facet_ids
    assert ranked[0].components["rrf"] > ranked[1].components["rrf"]


def test_facet_aware_selection_keeps_relevant_sources_for_distinct_dimensions():
    warehouse = _hit(
        "https://example.org/inventory",
        "Warehouse robot inventory accuracy",
        "Autonomous robots scan shelf inventory to improve inventory accuracy.",
        query="warehouse operations",
        facet_ids=["warehouse"],
    )
    commercial = _hit(
        "https://example.org/commercial",
        "Commercial deployment",
        "Commercial deployment evidence and commercial adoption barriers.",
        query="commercial adoption",
        query_index=1,
        facet_ids=["adoption"],
    )

    ranked = rank_hits_detailed(
        "Assess autonomous warehouse robots.",
        [warehouse, commercial],
        top_k=2,
        semantic_scorer=FakeSemanticScorer(),
        facet_queries={
            "warehouse": "warehouse operations inventory accuracy",
            "adoption": "commercial adoption deployment",
        },
    )

    assert len(ranked) == 2
    assert {facet for item in ranked for facet in item.facet_ids} == {"warehouse", "adoption"}
