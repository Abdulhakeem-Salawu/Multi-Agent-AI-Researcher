from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    url: HttpUrl
    content: str = ""
    raw_content: str | None = None
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    published_date: str | None = None
    docid: str | None = None
    source_type: Literal["search", "user_url"] = "search"


class RetrievedHit(SearchHit):
    query: str
    query_index: int = Field(ge=0)
    result_index: int = Field(ge=0)
    facet_ids: list[str] = Field(default_factory=list)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResearchFacet(BaseModel):
    facet_id: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=2, max_length=120)
    objective: str = Field(min_length=8, max_length=500)
    search_queries: list[str] = Field(default_factory=list, max_length=4)


class ResearchBrief(BaseModel):
    objective: str = Field(min_length=8, max_length=4000)
    scope: str = Field(default="", max_length=1200)
    timeframe: str | None = Field(default=None, max_length=120)
    required_dimensions: list[str] = Field(default_factory=list, max_length=12)
    constraints: list[str] = Field(default_factory=list, max_length=12)
    methodological_guidance: list[str] = Field(default_factory=list, max_length=12)
    exclusions: list[str] = Field(default_factory=list, max_length=12)
    facets: list[ResearchFacet] = Field(default_factory=list, max_length=8)


class ResearchFacetCoverage(BaseModel):
    facet_id: str
    label: str
    status: Literal["covered", "missing"] = "missing"
    source_count: int = Field(default=0, ge=0)



class ResearchConstraint(BaseModel):
    constraint_id: str = Field(min_length=3, max_length=64)
    category: Literal[
        "required_content",
        "exclusion",
        "format",
        "length",
        "source",
        "timeframe",
        "scope",
        "audience",
        "language",
        "style",
        "other",
    ] = "other"
    strength: Literal["hard", "preference"] = "preference"
    instruction: str = Field(min_length=3, max_length=600)
    source_text: str = Field(min_length=3, max_length=400)
    target: str | None = Field(default=None, max_length=200)


class ResearchConstraintAuditItem(BaseModel):
    constraint_id: str
    status: Literal["satisfied", "violated", "partially_satisfied", "not_assessable"]
    explanation: str = Field(default="", max_length=1000)
    evidence_excerpt: str = Field(default="", max_length=600)


class ResearchConstraintAudit(BaseModel):
    status: Literal[
        "not_run",
        "passed",
        "violations",
        "partially_satisfied",
        "not_assessable",
    ] = "not_run"
    all_hard_constraints_satisfied: bool | None = None
    repair_attempts: int = Field(default=0, ge=0, le=2)
    items: list[ResearchConstraintAuditItem] = Field(default_factory=list)


class EvidenceSource(BaseModel):
    id: str
    title: str
    url: HttpUrl
    published_date: str | None = None
    docid: str | None = None
    retrieved_at: datetime
    search_score: float = Field(ge=0.0, le=1.0)
    relevance_score: float = Field(ge=0.0, le=1.0)
    retrieved_excerpt: str = ""
    facet_ids: list[str] = Field(default_factory=list)
    retrieval_components: dict[str, float] = Field(default_factory=dict)
    source_type: Literal["search", "user_url"] = "search"


class ClaimAssessment(BaseModel):
    claim: str
    cited_sources: list[str] = Field(default_factory=list)
    lexical_support_score: float = Field(ge=0.0, le=1.0)
    status: Literal[
        "uncited",
        "invalid_citation",
        "needs_review",
        "candidate_supported",
    ]
    reason: str


class CandidateClaim(BaseModel):
    claim_id: str
    claim: str = Field(min_length=5)
    cited_source_ids: list[str] = Field(default_factory=list)


class EvidenceSpan(BaseModel):
    source_id: str
    quote: str = Field(min_length=1, max_length=2000)
    explanation: str = ""


class ClaimVerification(BaseModel):
    claim_id: str
    claim: str
    status: Literal[
        "supported",
        "contradicted",
        "insufficient_evidence",
        "uncertain",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: list[EvidenceSpan] = Field(default_factory=list)
    contradicting_evidence: list[EvidenceSpan] = Field(default_factory=list)
    reasoning: str
    research_needed: bool = False
    span_warnings: list[str] = Field(default_factory=list)


class ReportReview(BaseModel):
    status: Literal["reviewed", "not_run", "failed"] = "not_run"
    overall_score: float | None = Field(default=None, ge=0.0, le=5.0)
    completeness_score: float | None = Field(default=None, ge=0.0, le=5.0)
    analytical_depth_score: float | None = Field(default=None, ge=0.0, le=5.0)
    citation_quality_score: float | None = Field(default=None, ge=0.0, le=5.0)
    ready_for_publication: bool | None = None
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    rationale: str = ""
    question_relevance_score: float | None = Field(default=None, ge=0.0, le=5.0)
    facet_coverage_score: float | None = Field(default=None, ge=0.0, le=5.0)


class ResearchReport(BaseModel):
    question: str
    answer: str
    sources: list[EvidenceSource] = Field(default_factory=list)
    claims: list[ClaimAssessment] = Field(default_factory=list)
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    report_review: ReportReview = Field(default_factory=ReportReview)
    limitations: list[str] = Field(default_factory=list)
    query_plan: list[str] = Field(default_factory=list)
    research_brief: ResearchBrief | None = None
    constraints: list[ResearchConstraint] = Field(default_factory=list)
    constraint_audit: ResearchConstraintAudit = Field(default_factory=ResearchConstraintAudit)
    facet_coverage: list[ResearchFacetCoverage] = Field(default_factory=list)
    research_rounds: int = Field(default=0, ge=0)
    follow_up_requests: list[str] = Field(default_factory=list)
    source_url_errors: list[str] = Field(default_factory=list)
    run_id: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
