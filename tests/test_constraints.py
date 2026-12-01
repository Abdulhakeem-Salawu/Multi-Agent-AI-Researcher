from __future__ import annotations

import json

from research_agent.constraints import (
    apply_deterministic_constraint_overrides,
    coerce_constraint_audit,
    coerce_constraint_payload,
    extract_deterministic_constraints,
    is_excluded_by_constraints,
    max_sources_from_constraints,
    needs_hard_constraint_repair,
)
from research_agent.dependencies import ResearchDependencies
from research_agent.graph import build_research_graph
from research_core.schemas import SearchHit
from research_core.search import StaticSearchProvider


def test_deterministic_extraction_captures_hard_constraints_and_preferences():
    question = (
        "Use only peer-reviewed sources, exclude vendor blogs, keep the answer under 500 words, "
        "present as a Markdown table, and ideally include recent studies."
    )

    constraints = extract_deterministic_constraints(question)

    assert {item.category for item in constraints} >= {
        "source",
        "exclusion",
        "length",
        "format",
        "other",
    }
    assert all(item.source_text.casefold() in question.casefold() for item in constraints)
    assert all(item.strength == "hard" for item in constraints if item.category != "other")
    assert any(item.strength == "preference" for item in constraints)
    assert next(item for item in constraints if item.category == "length").target == "500 words"


def test_model_extraction_rejects_constraints_not_grounded_in_user_wording():
    question = "Use only peer-reviewed sources and exclude vendor blogs."
    payload = [
        {
            "category": "source",
            "strength": "hard",
            "instruction": "Use peer-reviewed sources only.",
            "source_text": "Use only peer-reviewed sources",
            "target": "peer-reviewed sources",
        },
        {
            "category": "length",
            "strength": "hard",
            "instruction": "Keep the answer under 200 words.",
            "source_text": "Keep the answer under 200 words",
            "target": "200 words",
        },
    ]

    constraints = coerce_constraint_payload(payload, question)

    assert len(constraints) == 1
    assert constraints[0].category == "source"


def test_source_count_limit_is_extracted_as_a_hard_upper_bound():
    constraints = extract_deterministic_constraints(
        "Use no more than 3 sources."
    )

    assert max_sources_from_constraints(constraints) == 3


def test_deterministic_source_audit_uses_actual_report_source_count():
    constraints = extract_deterministic_constraints(
        "Use no more than 3 sources."
    )
    source_constraint = next(item for item in constraints if item.category == "length")
    optimistic_audit = coerce_constraint_audit(
        {
            "items": [
                {
                    "constraint_id": source_constraint.constraint_id,
                    "status": "satisfied",
                    "explanation": "The model claims the source limit was met.",
                }
            ]
        },
        constraints,
    )

    audited = apply_deterministic_constraint_overrides(
        optimistic_audit,
        "This answer cites [S1], [S2], and [S3].",
        constraints,
        source_count=8,
    )

    assert audited.items[0].status == "violated"
    assert "Detected 8 sources" in audited.items[0].explanation
    assert audited.all_hard_constraints_satisfied is False
    assert needs_hard_constraint_repair(audited)


def test_source_citation_count_regex_counts_distinct_source_ids():
    constraints = extract_deterministic_constraints(
        "Use no more than 2 sources."
    )
    source_constraint = next(item for item in constraints if item.category == "length")
    audit = coerce_constraint_audit(
        {"items": [{"constraint_id": source_constraint.constraint_id, "status": "satisfied"}]},
        constraints,
    )

    audited = apply_deterministic_constraint_overrides(
        audit,
        "Claim [S1]. Another claim [S2]. Repeated [S1].",
        constraints,
    )

    assert audited.items[0].status == "satisfied"
    assert "Detected 2 sources" in audited.items[0].explanation


def test_hard_exclusions_are_applied_to_retrieved_source_metadata_and_text():
    question = "Exclude vendor blogs from the research."
    constraints = [
        item.model_dump(mode="json")
        for item in extract_deterministic_constraints(question)
    ]

    assert is_excluded_by_constraints(
        {
            "title": "Vendor blogs about retrieval",
            "url": "https://example.org/vendor",
            "content": "A product overview.",
        },
        constraints,
    )
    assert not is_excluded_by_constraints(
        {
            "title": "Peer-reviewed retrieval study",
            "url": "https://example.org/paper",
            "content": "An academic evaluation.",
        },
        constraints,
    )


def test_deterministic_format_check_overrides_an_incorrect_model_pass():
    constraints = extract_deterministic_constraints("Present as a Markdown table.")
    optimistic_audit = coerce_constraint_audit(
        {
            "items": [
                {
                    "constraint_id": constraints[0].constraint_id,
                    "status": "satisfied",
                    "explanation": "The model incorrectly approves this plain text.",
                }
            ]
        },
        constraints,
    )

    audited = apply_deterministic_constraint_overrides(
        optimistic_audit,
        "This is a plain paragraph, not a table.",
        constraints,
    )

    assert audited.items[0].status == "violated"
    assert audited.all_hard_constraints_satisfied is False
    assert needs_hard_constraint_repair(audited)


def test_missing_audit_result_for_hard_constraint_fails_closed_and_requests_repair():
    constraints = extract_deterministic_constraints("Present as a Markdown table.")
    audit = coerce_constraint_audit({"items": []}, constraints)

    assert audit.all_hard_constraints_satisfied is False
    assert audit.items[0].status == "not_assessable"
    assert needs_hard_constraint_repair(audit)


class ConstraintAwareLLM:
    def __init__(self):
        self.constraint_id = ""
        self.audit_calls = 0
        self.verification_calls = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        prompt = system_prompt.casefold()

        if "constraint extractor" in prompt:
            question = json.loads(user_prompt)["original_user_question"]
            constraint = extract_deterministic_constraints(question)[0]
            self.constraint_id = constraint.constraint_id
            return json.dumps(
                [
                    {
                        "category": "format",
                        "strength": "hard",
                        "instruction": "Present the answer as a Markdown table.",
                        "source_text": "Present as a Markdown table",
                        "target": "Markdown table",
                    }
                ]
            )

        if "research architect" in prompt:
            return json.dumps(["BM25 and dense retrieval comparison"])

        if "evidence-grounded research analyst" in prompt:
            return "BM25 ranks documents using term frequency. [S1]"

        if "user-constraint compliance auditor" in prompt:
            self.audit_calls += 1
            # Deliberately over-optimistic: the deterministic format check must catch
            # this false positive before the repair decision is made.
            status = "satisfied"
            return json.dumps(
                {
                    "items": [
                        {
                            "constraint_id": self.constraint_id,
                            "status": status,
                            "explanation": (
                                "The initial answer is not a table."
                                if status == "violated"
                                else "The answer is formatted as a Markdown table."
                            ),
                            "evidence_excerpt": " | Method | Description | ",
                        }
                    ]
                }
            )

        if "research-report repair agent" in prompt:
            return (
                "| Method | Description |\n"
                "| --- | --- |\n"
                "| BM25 | Ranks documents using term frequency. [S1] |\n"
                "| Dense retrieval | Retrieves semantically similar passages. [S1] |"
            )

        if "atomic claim extractor" in prompt:
            return json.dumps(
                [
                    {
                        "claim": "BM25 ranks documents using term frequency.",
                        "source_ids": ["S1"],
                    }
                ]
            )

        if "independent claim verifier" in prompt:
            self.verification_calls += 1
            return json.dumps(
                {
                    "status": "supported",
                    "confidence": 0.95,
                    "supporting_evidence": [
                        {
                            "source_id": "S1",
                            "quote": "BM25 ranks documents using term frequency.",
                            "explanation": "The source states the same proposition.",
                        }
                    ],
                    "contradicting_evidence": [],
                    "reasoning": "The cited passage directly supports the claim.",
                    "research_needed": False,
                }
            )

        if "independent research-report quality reviewer" in prompt:
            return json.dumps(
                {
                    "overall_score": 4.8,
                    "completeness_score": 4.8,
                    "analytical_depth_score": 4.5,
                    "citation_quality_score": 5.0,
                    "question_relevance_score": 5.0,
                    "facet_coverage_score": 5.0,
                    "ready_for_publication": True,
                    "strengths": ["The answer follows the requested format and cites evidence."],
                    "issues": [],
                    "rationale": "The answer meets the brief and its explicit format constraint.",
                }
            )

        raise AssertionError(f"Unexpected model call: {system_prompt}")


def test_graph_repairs_hard_format_constraint_before_claim_verification():
    evidence = (
        "BM25 ranks documents using term frequency. "
        "Dense retrieval encodes queries and documents as vectors."
    )
    provider = StaticSearchProvider(
        [
            SearchHit(
                title="Retrieval methods overview",
                url="https://example.org/retrieval",
                content=evidence,
                score=0.95,
                published_date="2025-02-01",
            )
        ]
    )
    llm = ConstraintAwareLLM()
    graph = build_research_graph(
        ResearchDependencies(
            search_provider=provider,
            llm=llm,
            max_queries=1,
            max_results_per_query=5,
            max_evidence_sources=5,
            max_research_rounds=0,
        )
    )

    report = graph.invoke(
        {
            "question": (
                "How do BM25 and dense retrieval differ? Present as a Markdown table."
            )
        }
    )["report"]

    assert "| Method | Description |" in report["answer"]
    assert report["constraint_audit"]["status"] == "passed"
    assert report["constraint_audit"]["all_hard_constraints_satisfied"] is True
    assert report["constraint_audit"]["repair_attempts"] == 1
    assert report["report_review"]["ready_for_publication"] is True
    assert report["constraints"][0]["category"] == "format"
    assert llm.audit_calls == 2
    assert llm.verification_calls >= 1
