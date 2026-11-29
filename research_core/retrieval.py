from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .schemas import RetrievedHit, SearchHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'-]*")
_RRF_K = 60


class SemanticScorer(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


class CrossEncoderScorer(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class RankedEvidence:
    hit: RetrievedHit
    score: float
    components: dict[str, float]
    facet_ids: list[str]


class SentenceTransformerSemanticScorer:
    """Bi-encoder cosine scorer for semantic relevance among retrieved candidates."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        import numpy as np

        embeddings = self.model.encode(
            [query, *documents],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        query_vector = embeddings[0]
        values = np.matmul(embeddings[1:], query_vector)
        return [max(0.0, min(1.0, (float(value) + 1.0) / 2.0)) for value in values]


class SentenceTransformerCrossEncoder:
    """Pairwise question-passage relevance scorer used after candidate retrieval."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        *,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(
            model_name,
            device=device,
            activation_fn=torch.nn.Sigmoid(),
        )
        self.batch_size = batch_size

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        values = self.model.predict(
            [(query, document) for document in documents],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [max(0.0, min(1.0, float(value))) for value in values]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _bm25_scores(query: str, hits: Sequence[SearchHit]) -> list[float]:
    query_terms = set(tokenize(query))
    tokenized = [tokenize(f"{hit.title} {hit.raw_content or hit.content}") for hit in hits]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / max(1, len(lengths))
    document_frequencies: Counter[str] = Counter()
    term_frequencies: list[Counter[str]] = []

    for tokens in tokenized:
        frequencies = Counter(tokens)
        term_frequencies.append(frequencies)
        document_frequencies.update(frequencies.keys())

    scores: list[float] = []
    total_docs = len(hits)
    for frequencies, length in zip(term_frequencies, lengths):
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            document_frequency = document_frequencies[term]
            inverse_frequency = math.log(
                1.0 + (total_docs - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + 1.5 * (
                1.0 - 0.75 + 0.75 * length / max(average_length, 1.0)
            )
            score += inverse_frequency * (frequency * 2.5 / denominator)
        scores.append(score)
    return scores


def _normalise(values: list[float]) -> list[float]:
    if not values:
        return []
    minimum, maximum = min(values), max(values)
    if maximum - minimum <= 1e-12:
        # Provider scores are already calibrated to [0, 1]. Preserve their level
        # when all are identical rather than fabricating a ranking difference.
        return [max(0.0, min(1.0, value)) for value in values]
    return [(value - minimum) / (maximum - minimum) for value in values]


def _rrf_scores(hits: list[RetrievedHit]) -> list[float]:
    """Reciprocal Rank Fusion over each independent search-query result list."""
    positions: dict[str, float] = defaultdict(float)
    groups: dict[int, list[RetrievedHit]] = defaultdict(list)
    for hit in hits:
        groups[int(hit.query_index)].append(hit)

    for group in groups.values():
        group.sort(key=lambda item: (int(item.result_index), str(item.url)))
        for rank, hit in enumerate(group, start=1):
            key = f"{hit.url}#docid:{hit.docid}" if hit.docid else str(hit.url)
            positions[key] += 1.0 / (_RRF_K + rank)

    if not positions:
        return [0.0] * len(hits)
    maximum = max(positions.values())
    return [
        positions.get(f"{hit.url}#docid:{hit.docid}" if hit.docid else str(hit.url), 0.0)
        / maximum
        for hit in hits
    ]


def _candidate_key(hit: RetrievedHit) -> str:
    url = str(hit.url)
    return f"{url}#docid:{hit.docid}" if hit.docid else url


def rank_hits_detailed(
    question: str,
    hits: list[RetrievedHit],
    top_k: int = 8,
    mode: str = "hybrid",
    *,
    semantic_scorer: SemanticScorer | None = None,
    reranker: CrossEncoderScorer | None = None,
    facet_queries: dict[str, str] | None = None,
) -> list[RankedEvidence]:
    """Fuse lexical/provider/query-rank signals, optionally rerank, and diversify by facet.

    The input is the candidate set returned by web search. Semantic and cross-encoder
    models rank these candidates; they do not search the entire public web.
    """
    if mode not in {"hybrid", "bm25"}:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    if top_k < 1:
        return []

    rrf_by_key: dict[str, float] = defaultdict(float)
    for hit, contribution in zip(hits, _rrf_scores(hits)):
        rrf_by_key[_candidate_key(hit)] += contribution

    unique: dict[str, RetrievedHit] = {}
    for hit in sorted(hits, key=lambda item: (item.query_index, item.result_index, str(item.url))):
        key = _candidate_key(hit)
        existing = unique.get(key)
        if existing is None:
            unique[key] = hit
            continue
        merged_facets = list(dict.fromkeys([*existing.facet_ids, *hit.facet_ids]))
        preferred = hit if (
            hit.score > existing.score
            or len(hit.raw_content or hit.content) > len(existing.raw_content or existing.content)
        ) else existing
        unique[key] = preferred.model_copy(update={"facet_ids": merged_facets})
    candidates = list(unique.values())
    if not candidates:
        return []

    documents = [
        f"{hit.title}\n{(hit.raw_content or hit.content)[:4000]}"
        for hit in candidates
    ]
    lexical = _normalise(_bm25_scores(question, candidates))
    provider = [max(0.0, min(1.0, float(hit.score))) for hit in candidates]
    maximum_rrf = max(rrf_by_key.values(), default=0.0)
    rrf = [
        rrf_by_key.get(_candidate_key(hit), 0.0) / maximum_rrf if maximum_rrf else 0.0
        for hit in candidates
    ]

    semantic: list[float] = []
    rerank: list[float] = []
    if semantic_scorer is not None:
        semantic = _normalise(semantic_scorer.score(question, documents))
    if reranker is not None:
        rerank = _normalise(reranker.score(question, documents))

    if mode == "bm25":
        weights = {"lexical": 0.85, "provider": 0.15}
    elif rerank and semantic:
        weights = {
            "lexical": 0.20,
            "provider": 0.10,
            "rrf": 0.10,
            "semantic": 0.20,
            "reranker": 0.40,
        }
    elif rerank:
        weights = {"lexical": 0.25, "provider": 0.15, "rrf": 0.15, "reranker": 0.45}
    elif semantic:
        weights = {"lexical": 0.35, "provider": 0.15, "rrf": 0.15, "semantic": 0.35}
    else:
        weights = {"lexical": 0.50, "provider": 0.25, "rrf": 0.25}

    facet_scores: dict[str, list[float]] = {}
    for facet_id, facet_query in (facet_queries or {}).items():
        if not facet_query.strip():
            continue
        if semantic_scorer is not None:
            facet_scores[facet_id] = _normalise(semantic_scorer.score(facet_query, documents))
        else:
            facet_scores[facet_id] = _normalise(_bm25_scores(facet_query, candidates))

    # Search provenance is not itself proof of facet relevance. Coverage is
    # assigned only when lexical/semantic facet scoring supports the match.
    facet_membership: list[set[str]] = [set() for _hit in candidates]
    for facet_id, scores in facet_scores.items():
        ranked_indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        threshold = max(0.20, (scores[ranked_indices[0]] * 0.65)) if ranked_indices else 1.0
        for index, value in enumerate(scores):
            if value >= threshold:
                facet_membership[index].add(facet_id)
        # Always retain the strongest two candidates for each planned facet.
        if ranked_indices and scores[ranked_indices[0]] > 0.10:
            for index in ranked_indices[: min(2, len(ranked_indices))]:
                if scores[index] > 0.10:
                    facet_membership[index].add(facet_id)

    base_scores: list[float] = []
    components_list: list[dict[str, float]] = []
    for index in range(len(candidates)):
        components = {
            "lexical": lexical[index],
            "provider": provider[index],
            "rrf": rrf[index],
        }
        if semantic:
            components["semantic"] = semantic[index]
        if rerank:
            components["reranker"] = rerank[index]
        base_score = sum(weights[name] * components[name] for name in weights)
        components_list.append(components)
        base_scores.append(max(0.0, min(1.0, base_score)))

    # Greedy marginal coverage: once a facet has evidence, additional sources
    # from that same facet do not receive the same diversity bonus.
    selected: list[int] = []
    remaining = set(range(len(candidates)))
    covered: set[str] = set()
    while remaining and len(selected) < min(top_k, len(candidates)):
        best_index = max(
            remaining,
            key=lambda index: (
                base_scores[index]
                + 0.08 * len(facet_membership[index] - covered),
                base_scores[index],
                str(candidates[index].url),
            ),
        )
        selected.append(best_index)
        covered.update(facet_membership[best_index])
        remaining.remove(best_index)

    results: list[RankedEvidence] = []
    for index in selected:
        memberships = sorted(facet_membership[index])
        components = dict(components_list[index])
        if facet_scores:
            components["facet_coverage"] = (
                sum(facet_scores[facet_id][index] for facet_id in facet_scores) / len(facet_scores)
            )
        results.append(
            RankedEvidence(
                hit=candidates[index],
                score=base_scores[index],
                components=components,
                facet_ids=memberships,
            )
        )
    return results


def rank_hits(
    question: str,
    hits: list[RetrievedHit],
    top_k: int = 8,
    mode: str = "hybrid",
) -> list[tuple[RetrievedHit, float]]:
    """Backward-compatible ranker; use rank_hits_detailed for component diagnostics."""
    return [
        (item.hit, item.score)
        for item in rank_hits_detailed(question, hits, top_k=top_k, mode=mode)
    ]
