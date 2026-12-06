from __future__ import annotations

import json

from evaluation.external.models import ExternalBenchmarkItem
from evaluation.external.production_judge import judge_frames_report


class FakeJudge:
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        payload = json.loads(user_prompt)
        assert payload["reference_answer"] == "Example City"
        assert "Example City" not in payload["question"]
        return json.dumps({
            "predicted_answer": "Example City",
            "answer_verdict": "correct",
            "answer_reason": "The report's direct answer matches the reference.",
            "factual_correctness_score": 4,
            "faithfulness_score": 4,
            "faithfulness_reason": "The material claim is directly supported by the supplied excerpt.",
            "citation_claim_reviews": [{
                "claim_id": "claim-1",
                "verdict": "supported",
                "cited_source_ids": ["S1"],
                "reason": "The excerpt directly supports the claim.",
                "evidence_quote": "Example City is the capital of Exampleland.",
            }],
        })


def test_independent_frames_judge_uses_completed_report_and_returns_validated_labels() -> None:
    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="12",
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset-provided labels",
        annotations={"relevant_article_urls": ["https://en.wikipedia.org/wiki/Example_City"]},
    )
    report = {
        "answer": "The capital is Example City [S1].",
        "claims": [{
            "claim_id": "claim-1",
            "claim": "Example City is the capital of Exampleland.",
            "cited_sources": ["S1"],
        }],
        "sources": [{
            "id": "S1",
            "title": "Example City",
            "url": "https://en.wikipedia.org/wiki/Example_City",
            "retrieved_excerpt": "Example City is the capital of Exampleland.",
        }],
        "claim_verifications": [],
    }
    result = judge_frames_report(
        item,
        report,
        FakeJudge(),
        judge_model_id="Qwen/Qwen3-1.7B",
        judge_revision="test-revision",
    )
    assert result["predicted_answer"] == "Example City"
    assert result["judgment"]["answer_verdict"] == "correct"
    assert result["judgment"]["factual_correctness_score"] == 4
    assert result["judgment"]["citation_claim_reviews"][0]["verdict"] == "supported"
    assert result["judge_type"] == "independent_model_llm_judge"
