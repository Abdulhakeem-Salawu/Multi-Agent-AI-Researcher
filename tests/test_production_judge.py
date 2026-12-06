from __future__ import annotations

import json

from evaluation.external.models import ExternalBenchmarkItem
from evaluation.external.production_judge import _parse_json, judge_frames_report


class FakeJudge:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        payload = json.loads(user_prompt)
        self.calls.append(payload)
        assert "Example City" not in payload["question"]
        if payload.get("task") == "extract_answer_span":
            assert "reference_answer" not in payload
            return json.dumps({
                "predicted_answer": "Example City",
                "extraction_reason": "Copied from the final answer statement.",
            })
        assert payload["reference_answer"] == "Example City"
        assert payload["predicted_answer_extracted_verbatim"] == "Example City"
        assert payload["production_report_answer_verbatim"] == "The capital is Example City [S1]."
        return json.dumps({
            "answer_verdict": "correct",
            "answer_reason": "The verbatim production answer matches the reference.",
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


def test_independent_frames_judge_freezes_report_answer_before_gold_scoring() -> None:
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
    fake_judge = FakeJudge()
    result = judge_frames_report(
        item,
        report,
        fake_judge,
        judge_model_id="Qwen/Qwen3-1.7B",
        judge_revision="test-revision",
    )
    assert len(fake_judge.calls) == 2
    assert fake_judge.calls[0]["task"] == "extract_answer_span"
    assert "reference_answer" not in fake_judge.calls[0]
    assert fake_judge.calls[0]["production_report_answer_verbatim"] == report["answer"]
    assert fake_judge.calls[1]["predicted_answer_extracted_verbatim"] == "Example City"
    assert fake_judge.calls[1]["reference_answer"] == "Example City"
    assert result["predicted_answer"] == "Example City"
    assert result["extractor_type"] == "independent_model_answer_extraction"
    assert result["extractor_model"] == "Qwen/Qwen3-1.7B"
    assert result["judgment"]["answer_verdict"] == "correct"
    assert result["judgment"]["factual_correctness_score"] == 4
    assert result["judgment"]["citation_claim_reviews"][0]["verdict"] == "supported"
    assert result["judgment"]["citation_support_rate"] == 1.0
    assert result["judge_type"] == "independent_model_llm_judge"


def test_independent_frames_judge_downgrades_unsupported_exact_quote() -> None:
    class InvalidQuoteJudge(FakeJudge):
        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            if payload.get("task") == "extract_answer_span":
                return json.dumps({"predicted_answer": "Example City", "extraction_reason": "Extracted."})
            return json.dumps({
                "answer_verdict": "correct",
                "answer_reason": "Matches.",
                "factual_correctness_score": 4,
                "faithfulness_score": 4,
                "faithfulness_reason": "Claims grounded.",
                "citation_claim_reviews": [{
                    "claim_id": "claim-1",
                    "verdict": "supported",
                    "cited_source_ids": ["S1"],
                    "reason": "Claims support.",
                    "evidence_quote": "This exact quote is not in the retrieved excerpt.",
                }],
            })

    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="12",
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset-provided labels",
        annotations={},
    )
    report = {
        "answer": "Example City",
        "claims": [{"claim_id": "claim-1", "claim": "The city is Example City.", "cited_sources": ["S1"]}],
        "sources": [{
            "id": "S1",
            "title": "Example",
            "url": "https://example.org",
            "retrieved_excerpt": "The city is Example City.",
        }],
        "claim_verifications": [],
    }
    result = judge_frames_report(
        item,
        report,
        InvalidQuoteJudge(),
        judge_model_id="Qwen/Qwen3-1.7B",
        judge_revision="test-revision",
    )
    assert result["judgment"]["citation_claim_reviews"][0]["verdict"] == "insufficient_evidence"
    assert result["judgment"]["citation_support_rate"] == 0.0



def test_parse_json_repairs_malformed_or_truncated_judge_output() -> None:
    repaired = _parse_json('''```json
{"answer_verdict": "correct", "score": }
```''')
    assert isinstance(repaired, dict)
    assert repaired["answer_verdict"] == "correct"



def test_invalid_claim_verdict_is_conservatively_downgraded_without_failing_question() -> None:
    class InvalidVerdictJudge(FakeJudge):
        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            if payload.get("task") == "extract_answer_span":
                return json.dumps({"predicted_answer": "Example City", "extraction_reason": "Extracted."})
            return json.dumps({
                "answer_verdict": "correct",
                "answer_reason": "The extracted answer matches.",
                "factual_correctness_score": 4,
                "faithfulness_score": 3,
                "faithfulness_reason": "Mostly supported.",
                "citation_claim_reviews": [{
                    "claim_id": "claim-1",
                    "verdict": "unsupported_by_any_source",
                    "cited_source_ids": ["S1"],
                    "reason": "Unexpected label.",
                    "evidence_quote": "Example City is the capital of Exampleland.",
                }],
            })

    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="13",
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset-provided labels",
        annotations={},
    )
    report = {
        "answer": "The capital is Example City.",
        "claims": [{
            "claim_id": "claim-1",
            "claim": "Example City is the capital of Exampleland.",
            "cited_sources": ["S1"],
        }],
        "sources": [{
            "id": "S1",
            "title": "Example",
            "url": "https://example.org",
            "retrieved_excerpt": "Example City is the capital of Exampleland.",
        }],
        "claim_verifications": [],
    }
    result = judge_frames_report(
        item,
        report,
        InvalidVerdictJudge(),
        judge_model_id="Qwen/Qwen3-1.7B",
        judge_revision="test-revision",
    )
    assert result["judgment"]["answer_verdict"] == "correct"
    assert result["judgment"]["citation_claim_reviews"][0]["verdict"] == "insufficient_evidence"
    assert result["judgment"]["citation_support_rate"] == 0.0


def test_answer_extractor_rejects_non_verbatim_span() -> None:
    class RewritingExtractor(FakeJudge):
        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            return json.dumps({
                "predicted_answer": "A city called Example City",
                "extraction_reason": "Rephrased answer.",
            })

    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="14",
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset-provided labels",
        annotations={},
    )
    report = {"answer": "The capital is Example City."}
    try:
        judge_frames_report(
            item,
            report,
            RewritingExtractor(),
            judge_model_id="Qwen/Qwen3-1.7B",
            judge_revision="test-revision",
        )
    except ValueError as exc:
        assert "verbatim contiguous substring" in str(exc)
    else:
        raise AssertionError("Non-verbatim extracted answer should be rejected.")




def test_final_answer_fallback_preserves_deterministic_score_after_extractor_output_failure() -> None:
    class FallbackJudge:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            if payload.get("task") == "extract_answer_span":
                return "I could not produce the requested structured response."
            assert payload["predicted_answer_extracted_verbatim"] == "111 years"
            assert payload["reference_answer"] == "87"
            return json.dumps({
                "answer_verdict": "incorrect",
                "answer_reason": "111 years does not match 87.",
                "factual_correctness_score": 0,
                "faithfulness_score": 1,
                "faithfulness_reason": "The calculation is unsupported.",
                "citation_claim_reviews": [],
            })

    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="15",
        question="How many years earlier?",
        reference_answer="87",
        annotation_type="dataset-provided labels",
        annotations={},
    )
    report = {
        "answer": (
            "An earlier calculation suggested **101 years**.\n"
            "**Final Answer Formulation:**\n"
            "The final answer is **111 years** based on the calculation."
        ),
        "claims": [],
        "sources": [],
        "claim_verifications": [],
    }
    judge = FallbackJudge()
    result = judge_frames_report(
        item,
        report,
        judge,
        judge_model_id="axteam/Qwen3.5-4B-AWQ-4bit",
        judge_revision="immutable-test-revision",
    )

    assert len(judge.calls) == 2
    assert result["predicted_answer"] == "111 years"
    assert result["extractor_type"] == "deterministic_explicit_final_answer_fallback"
    assert "no JSON object" in result["extraction_fallback_error"]
    assert result["judgment"]["answer_verdict"] == "incorrect"
    assert result["judge_status"] == "completed"


def test_answer_span_survives_when_second_stage_semantic_judge_fails() -> None:
    class StageTwoFailureJudge(FakeJudge):
        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            if payload.get("task") == "extract_answer_span":
                return json.dumps({
                    "predicted_answer": "Example City",
                    "extraction_reason": "Copied verbatim.",
                })
            return "Structured evaluation unavailable."

    item = ExternalBenchmarkItem(
        dataset_id="frames",
        track="multi-hop QA",
        task_id="16",
        question="Which city is the capital of Exampleland?",
        reference_answer="Example City",
        annotation_type="dataset-provided labels",
        annotations={},
    )
    report = {"answer": "The capital is Example City.", "claims": [], "sources": []}
    result = judge_frames_report(
        item,
        report,
        StageTwoFailureJudge(),
        judge_model_id="axteam/Qwen3.5-4B-AWQ-4bit",
        judge_revision="immutable-test-revision",
    )

    assert result["predicted_answer"] == "Example City"
    assert result["judge_status"] == "failed"
    assert result["judgment"]["answer_verdict"] is None
    assert "no JSON object" in result["judge_error"]


def test_explicit_unanswerable_conclusions_are_extracted_as_verbatim_answers() -> None:
    class EmptyAnswerExtractor:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
            payload = json.loads(user_prompt)
            self.calls.append(payload)
            if payload.get("task") == "extract_answer_span":
                assert "reference_answer" not in payload
                return json.dumps({
                    "predicted_answer": "",
                    "extraction_reason": "The report states the requested value is not determinable.",
                })
            assert payload["predicted_answer_extracted_verbatim"] in payload["production_report_answer_verbatim"]
            return json.dumps({
                "answer_verdict": "incorrect",
                "answer_reason": "The production report does not provide the requested gold value.",
                "factual_correctness_score": 0,
                "faithfulness_score": 1,
                "faithfulness_reason": "The report accurately exposes a limitation but does not answer the benchmark question.",
                "citation_claim_reviews": [],
            })

    examples = [
        {
            "question": "Where would this building rank among tallest buildings in New York City?",
            "reference": "37th",
            "sentence": "The exact numerical rank cannot be determined from the provided evidence due to missing data for ranks 8–29.",
        },
        {
            "question": "How many years earlier would Punxsutawney Phil have to be canonically alive?",
            "reference": "87",
            "sentence": "Therefore, the number of years earlier Phil would need to be canonically alive to make a prediction in Maryland cannot be determined from the supplied text.",
        },
    ]

    for index, example in enumerate(examples, start=1):
        item = ExternalBenchmarkItem(
            dataset_id="frames",
            track="multi-hop QA",
            task_id=str(20 + index),
            question=example["question"],
            reference_answer=example["reference"],
            annotation_type="dataset-provided labels",
            annotations={},
        )
        report = {
            "answer": "### Conclusion\n" + ("*   " if index == 2 else "") + example["sentence"],
            "claims": [],
            "sources": [],
            "claim_verifications": [],
        }
        judge = EmptyAnswerExtractor()
        result = judge_frames_report(
            item,
            report,
            judge,
            judge_model_id="axteam/Qwen3.5-4B-AWQ-4bit",
            judge_revision="immutable-test-revision",
        )

        assert len(judge.calls) == 2
        assert result["predicted_answer"] == example["sentence"]
        assert result["extractor_type"] == "deterministic_question_relevant_unanswerable_conclusion_fallback"
        assert result["judge_status"] == "completed"
        assert result["judgment"]["answer_verdict"] == "incorrect"
