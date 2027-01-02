from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from research_core.llm import ChatModel, OpenAICompatibleChatModel
from research_core.search import SearchProvider, TavilySearchProvider
from research_core.storage import ResearchRunStorage, build_run_store


@dataclass(frozen=True)
class ResearchSettings:
    tavily_api_key: str | None = None
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str | None = None
    llm_model: str = "gemma3:1b"
    request_timeout_seconds: float = 45.0
    max_queries: int = 4
    max_results_per_query: int = 8
    max_evidence_sources: int = 8
    max_research_rounds: int = 1
    retrieval_mode: str = "hybrid"
    database_path: str = "data/research_runs.sqlite3"
    reranker_enabled: bool = True
    semantic_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    @classmethod
    def from_environment(cls) -> ResearchSettings:
        load_dotenv()
        return cls(
            tavily_api_key=os.getenv("TAVILY_API_KEY") or os.getenv("TAVILY_KEY"),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_api_key=os.getenv("LLM_API_KEY"),
            llm_model=os.getenv("LLM_MODEL", "gemma3:1b"),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "45")),
            max_queries=max(1, min(8, int(os.getenv("MAX_RESEARCH_QUERIES", "4")))),
            max_results_per_query=max(1, min(20, int(os.getenv("MAX_RESULTS_PER_QUERY", "8")))),
            max_evidence_sources=max(1, min(20, int(os.getenv("MAX_EVIDENCE_SOURCES", "8")))),
            max_research_rounds=max(0, min(3, int(os.getenv("MAX_RESEARCH_ROUNDS", "1")))),
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
            database_path=os.getenv("RESEARCH_DB_PATH", "data/research_runs.sqlite3"),
            reranker_enabled=os.getenv("RETRIEVAL_RERANKER_ENABLED", "true").strip().lower()
            in {"1", "true", "yes", "on"},
            semantic_model_name=os.getenv(
                "RETRIEVAL_SEMANTIC_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            reranker_model_name=os.getenv(
                "RETRIEVAL_RERANKER_MODEL",
                "cross-encoder/ms-marco-MiniLM-L6-v2",
            ),
        )


@dataclass
class ResearchDependencies:
    search_provider: SearchProvider
    llm: ChatModel | None = None
    url_fetcher: object | None = None
    llm_model: str = "unknown"
    max_queries: int = 4
    max_results_per_query: int = 8
    max_evidence_sources: int = 8
    max_research_rounds: int = 1
    retrieval_mode: str = "hybrid"
    search_provider_name: str = "custom"
    max_question_chars: int = 2000
    store: ResearchRunStorage | None = None
    semantic_scorer: object | None = None
    reranker: object | None = None
    reranker_enabled: bool = True
    semantic_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"


def build_default_dependencies(
    search_provider: SearchProvider | None = None,
    *,
    search_provider_name: str = "tavily",
    llm: ChatModel | None = None,
    llm_model: str | None = None,
    semantic_scorer: object | None = None,
    reranker: object | None = None,
    store_results: bool = True,
) -> ResearchDependencies:
    settings = ResearchSettings.from_environment()
    if search_provider is None:
        if not settings.tavily_api_key:
            raise RuntimeError("Set TAVILY_API_KEY in .env to enable live web research.")
        search_provider = TavilySearchProvider(
            settings.tavily_api_key,
            timeout=settings.request_timeout_seconds,
        )

    resolved_llm = llm or OpenAICompatibleChatModel(
        settings.llm_base_url,
        settings.llm_model,
        api_key=settings.llm_api_key,
        timeout=settings.request_timeout_seconds,
    )
    resolved_model_name = (
        llm_model
        or getattr(resolved_llm, "model_id", None)
        or getattr(resolved_llm, "model", None)
        or settings.llm_model
    )

    return ResearchDependencies(
        search_provider=search_provider,
        llm=resolved_llm,
        llm_model=resolved_model_name,
        max_queries=settings.max_queries,
        max_results_per_query=settings.max_results_per_query,
        max_evidence_sources=settings.max_evidence_sources,
        max_research_rounds=settings.max_research_rounds,
        retrieval_mode=settings.retrieval_mode,
        search_provider_name=search_provider_name,
        max_question_chars=2000,
        store=build_run_store(settings.database_path) if store_results else None,
        semantic_scorer=semantic_scorer,
        reranker=reranker,
        reranker_enabled=settings.reranker_enabled,
        semantic_model_name=settings.semantic_model_name,
        reranker_model_name=settings.reranker_model_name,
    )
