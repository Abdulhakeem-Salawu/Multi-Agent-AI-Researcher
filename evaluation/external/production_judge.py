from __future__ import annotations

import json
import re
from typing import Any, Protocol

from .models import ExternalBenchmarkItem


class JudgeModel(Protocol):
    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str: ...


def _normalise_excerpt(value: str) -> str:
    return " ".join(value.casefold().split())


def _parse_json(raw: str) -> dict[str, Any]:
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    if start < 0:
        raise ValueError("Independent evaluator returned no JSON object.")
    candidate = value[start:]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as original_error:
        try:
            from json_repair import repair_json

            parsed = repair_json(candidate, return_objects=True)
        except Exception as repair_error:
            raise ValueError(
                "Independent evaluator returned malformed JSON and automatic repair failed."
            ) from repair_error
        if not isinstance(parsed, dict):
            raise TypeError(
                "Independent evaluator JSON repair did not produce an object."
            ) from original_error
    if not isinstance(parsed, dict):
        raise TypeError("Independent evaluator output must be a JSON object.")
    return parsed


def _fallback_report_answer_span(raw_answer: str, question: str) -> tuple[str, str] | None:
    """Extract only explicit answer/conclusion text already present in the production report.

    The fallback never sees benchmark labels or external knowledge. It first accepts a
    short bold span after an explicit Final Answer marker. When the report itself says
    the requested value cannot be determined, it preserves that question-relevant
    limitation sentence as the answer instead of treating it as an empty output.
    """
    markers = list(re.finditer(r"(?i)final\s+answer(?:\s+formulation)?", raw_answer))
    if markers:
        tail = raw_answer[markers[-1].end():markers[-1].end() + 1600]
        match = re.search(r"\*\*([^*\n]{1,160})\*\*", tail)
        if match:
            candidate = match.group(1).strip()
            if candidate and candidate in raw_answer:
                return candidate, "deterministic_explicit_final_answer_fallback"

    question_lower = question.casefold()
    if re.search(r"\brank(?:ing)?\b", question_lower):
        anchor_patterns = (r"\brank(?:ing)?\b",)
    elif re.search(r"\byears?\b|\bearlier\b|\blater\b|\bhow many\b", question_lower):
        # Prefer a sentence that actually addresses the number of years; use
        # generic calculation/difference language only as a last resort.
        anchor_patterns = (r"\byears\b", r"\bdifference\b|\bcalculation\b")
    else:
        anchor_patterns = ()

    unavailable_pattern = (
        r"(?:cannot be determined|cannot be calculated|cannot be performed|"
        r"could not be determined|is not provided|are not provided|remains unknown|"
        r"insufficient evidence)"
    )
    candidates = list(re.finditer(
        r"(?i)[^.!?\n]*(?:" + unavailable_pattern + r")[^.!?\n]*[.!?]?",
        raw_answer,
    ))
    for anchor_pattern in anchor_patterns:
        for match in reversed(candidates):
            sentence = re.sub(r"^(?:[-*]\\s+)+", "", match.group(0).strip())
            if not sentence or not re.search(anchor_pattern, sentence, flags=re.IGNORECASE):
                continue
            if sentence in raw_answer:
                return sentence, "deterministic_question_relevant_unanswerable_conclusion_fallback"
    return None


def judge_frames_report(
    item: ExternalBenchmarkItem,
    report: dict[str, Any],
    judge: JudgeModel,
    *,
    judge_model_id: str,
    judge_revision: str,
) -> dict[str, Any]:
    """Extract and independently assess an already-generated report; never feed labels to the agent."""
    if item.dataset_id != "frames":
        raise ValueError("The independent FRAMES evaluator only accepts FRAMES records.")

    sources = []
    for source in report.get("sources") or []:
        if not isinstance(source, dict):
            continue
        sources.append({
            "source_id": str(source.get("id") or ""),
            "title": str(source.get("title") or "")[:300],
            "url": str(source.get("url") or ""),
            "published_date": source.get("published_date"),
            "retrieved_excerpt": str(source.get("retrieved_excerpt") or "")[:3500],
        })

    excerpt_by_source = {
        source["source_id"]: source["retrieved_excerpt"]
        for source in sources if source.get("source_id")
    }

    claims = []
    for index, claim in enumerate(report.get("claims") or [], start=1):
        if not isinstance(claim, dict):
            continue
        claims.append({
            "claim_id": str(claim.get("claim_id") or f"claim-{index}"),
            "claim": str(claim.get("claim") or "")[:1600],
            "cited_source_ids": claim.get("cited_sources") or [],
            "agent_lexical_status": claim.get("status"),
        })

    raw_report_answer = report.get("answer")
    if not isinstance(raw_report_answer, str) or not raw_report_answer.strip():
        raise ValueError(
            "The production report has an empty answer field; this question cannot receive an answer score."
        )

    # Stage 1: extract an answer-only span without exposing the reference answer
    # or any dataset annotations. The extracted text must be a literal substring
    # of the production report, so the evaluator cannot silently rewrite it.
    extraction_payload = {
        "task": "extract_answer_span",
        "question": item.question,
        "production_report_answer_verbatim": raw_report_answer,
    }
    extraction_prompt = (
        "You are extracting the answer from a completed research report for benchmark scoring. "
        "The question and production report answer are the only inputs. You must not use outside "
        "knowledge or infer facts that are not explicitly stated in the report. Return the shortest "
        "complete answer-only span that directly answers the question, preserving names, numbers, "
        "dates, units and material qualifiers. The predicted_answer MUST be copied character-for-character "
        "as one contiguous substring of production_report_answer_verbatim. Do not add explanations, "
        "Markdown, labels, citations or surrounding prose. If the report explicitly concludes that the "
        "requested value cannot be determined, calculated or verified from its evidence, extract the shortest "
        "question-relevant sentence that states this limitation; do not return an empty answer for that case. "
        "Use an empty predicted_answer only when the report contains no answer or relevant conclusion at all. "
        "predicted_answer must always be a string, never null. Return one JSON object only with predicted_answer "
        "and extraction_reason."
    )
    extractor_type = "independent_model_answer_extraction"
    extraction_error = None
    try:
        extraction_result = _parse_json(
            judge.complete(
                extraction_prompt,
                json.dumps(extraction_payload, ensure_ascii=False),
                temperature=0.0,
            )
        )
        predicted_answer = extraction_result.get("predicted_answer")
        if not isinstance(predicted_answer, str):
            raise TypeError("Independent answer extractor must return predicted_answer as a string.")
        predicted_answer = predicted_answer.strip()
        if not predicted_answer:
            raise ValueError("Independent answer extractor could not find an answer span in the production report.")
        if predicted_answer not in raw_report_answer:
            raise ValueError(
                "Independent answer extractor returned text that is not a verbatim contiguous substring of the production report."
            )
    except Exception as exc:  # Use only a visibly labelled report answer as a deterministic fallback.
        extraction_error = f"{type(exc).__name__}: {exc}"
        fallback = _fallback_report_answer_span(raw_report_answer, item.question)
        if not fallback:
            raise
        predicted_answer, extractor_type = fallback
        extraction_result = {
            "predicted_answer": predicted_answer,
            "extraction_reason": (
                "The evaluator extraction response was unusable. The answer span was copied verbatim "
                "from an explicit final answer or a question-relevant conclusion in the production report."
            ),
        }

    # Stage 2: only after the answer span has been frozen do we reveal the
    # reference answer and ask the evaluator to score the answer and citations.
    evaluation_payload = {
        "question": item.question,
        "reference_answer": item.reference_answer,
        "predicted_answer_extracted_verbatim": predicted_answer,
        "production_report_answer_verbatim": raw_report_answer[:18000],
        "generated_report": str(report.get("answer") or "")[:18000],
        "generated_claims": claims[:30],
        "sources_and_retrieved_excerpts": sources[:12],
        "agent_claim_verifications": [
            {
                "claim": str(row.get("claim") or "")[:800],
                "status": row.get("status"),
                "supporting_evidence": row.get("supporting_evidence") or [],
                "contradicting_evidence": row.get("contradicting_evidence") or [],
            }
            for row in (report.get("claim_verifications") or [])[:30]
            if isinstance(row, dict)
        ],
    }
    scoring_prompt = (
        "You are an independent evaluator of a completed research report. The predicted answer was "
        "already extracted and frozen as a verbatim substring before you saw the reference answer. Do not "
        "rewrite predicted_answer_extracted_verbatim. Compare it with the reference answer, accepting "
        "equivalent wording but preserving material "
        "qualifiers, dates, names and units. Do not solve the question from outside knowledge. "
        "Also assess every report claim using only the supplied retrieved-source excerpts. Do not "
        "assume the agent's verification labels are correct. Return JSON only with: "
        "answer_verdict (correct|partial|incorrect|unanswerable|ambiguous), answer_reason, "
        "factual_correctness_score (integer 0-4), faithfulness_score (integer 0-4), "
        "faithfulness_reason, citation_claim_reviews (array). Each claim review must contain "
        "claim_id, verdict (supported|contradicted|insufficient_evidence|uncited), "
        "cited_source_ids (array), reason, and evidence_quote (exact substring from supplied excerpt "
        "or empty string). Only use supported if an excerpt from a cited source directly supports "
        "the claim with its material qualifiers. Use uncited when no source is cited; use "
        "insufficient_evidence when supplied excerpts do not establish the claim. Do not award "
        "support for topical similarity. Factual score: 4 fully correct, 3 mostly correct/minor "
        "omission, 2 materially incomplete or mixed, 1 mostly incorrect, 0 incorrect/unanswerable. "
        "Faithfulness score: 4 all material claims grounded, 3 mostly grounded, 2 mixed, "
        "1 mostly unsupported, 0 fundamentally ungrounded. Include every generated claim ID once."
    )
    try:
        result = _parse_json(
            judge.complete(
                scoring_prompt,
                json.dumps(evaluation_payload, ensure_ascii=False),
                temperature=0.0,
            )
        )
    except Exception as exc:  # noqa: BLE001 - preserve answer scoring when the semantic judge fails.
        expected_claim_ids = sorted(row["claim_id"] for row in claims)
        failed_judgment = {
            "answer_verdict": None,
            "answer_reason": "",
            "factual_correctness_score": None,
            "faithfulness_score": None,
            "faithfulness_reason": "",
            "citation_claim_reviews": [],
            "claims_expected_for_judgment": len(claims),
            "claims_judged": 0,
            "unjudged_claim_ids": expected_claim_ids,
            "cited_claim_count": 0,
            "supported_cited_claim_count": 0,
            "citation_support_rate": None,
            "judge_model": judge_model_id,
            "judge_revision": judge_revision,
            "judge_type": "independent_model_llm_judge",
            "judge_status": "failed",
            "judge_error": f"{type(exc).__name__}: {exc}",
        }
        return {
            "predicted_answer": predicted_answer,
            "production_report_answer_verbatim": raw_report_answer,
            "answer_extraction_reason": str(
                extraction_result.get("extraction_reason")
                or "Extracted from the production report."
            ),
            "extraction_fallback_error": extraction_error,
            "judgment": failed_judgment,
            "extractor_model": judge_model_id,
            "extractor_revision": judge_revision,
            "extractor_type": extractor_type,
            "judge_model": judge_model_id,
            "judge_revision": judge_revision,
            "judge_status": "failed",
            "judge_error": failed_judgment["judge_error"],
            "judge_type": "independent_model_llm_judge",
        }

    verdict = result.get("answer_verdict")
    if verdict not in {"correct", "partial", "incorrect", "unanswerable", "ambiguous"}:
        raise ValueError("Independent evaluator returned an unknown answer_verdict.")

    scores: dict[str, int] = {}
    for field in ("factual_correctness_score", "faithfulness_score"):
        value = result.get(field)
        if type(value) is not int or value < 0 or value > 4:
            raise ValueError(f"Independent evaluator {field} must be an integer from 0 to 4.")
        scores[field] = value

    expected_claims = {row["claim_id"]: row for row in claims}
    expected_claim_ids = set(expected_claims)
    reviews = result.get("citation_claim_reviews")
    if not isinstance(reviews, list):
        raise TypeError("Independent evaluator citation_claim_reviews must be a list.")
    cleaned_reviews = []
    seen: set[str] = set()
    for review in reviews:
        if not isinstance(review, dict):
            raise TypeError("Each citation claim review must be a JSON object.")
        claim_id = str(review.get("claim_id") or "")
        review_verdict = review.get("verdict")
        # Keep malformed individual claim labels local to that claim. The question-level
        # answer verdict remains scoreable, while invalid claims receive no support credit.
        if claim_id not in expected_claim_ids or claim_id in seen:
            continue
        if review_verdict not in {"supported", "contradicted", "insufficient_evidence", "uncited"}:
            review_verdict = "insufficient_evidence"
            reason_suffix = " The judge emitted an invalid claim verdict; this claim was conservatively marked insufficient_evidence."
        else:
            reason_suffix = ""
        cited_ids = review.get("cited_source_ids") or []
        if not isinstance(cited_ids, list) or not all(isinstance(value, str) for value in cited_ids):
            cited_ids = []
            if not reason_suffix:
                reason_suffix = " The judge emitted malformed cited source IDs; no citation support was credited."
        evidence_quote = review.get("evidence_quote") or ""
        if not isinstance(evidence_quote, str):
            evidence_quote = ""
            if not reason_suffix:
                reason_suffix = " The judge emitted a non-text evidence quote; no citation support was credited."
        reason = str(review.get("reason") or "") + reason_suffix
        allowed_cited_ids = {
            str(value)
            for value in expected_claims[claim_id].get("cited_source_ids", [])
        }
        valid_cited_ids = [
            source_id for source_id in cited_ids
            if source_id in excerpt_by_source and source_id in allowed_cited_ids
        ]
        if review_verdict == "supported":
            normalized_quote = _normalise_excerpt(evidence_quote)
            exact_quote_found = bool(normalized_quote) and any(
                normalized_quote in _normalise_excerpt(excerpt_by_source[source_id])
                for source_id in valid_cited_ids
            )
            if not valid_cited_ids or not exact_quote_found:
                review_verdict = "insufficient_evidence"
                reason = (
                    reason + " Independent validation downgraded support because the cited source "
                    "was not an original claim citation or no exact quote from that cited retrieved-source "
                    "excerpt could be verified."
                ).strip()
        cleaned_reviews.append({
            "claim_id": claim_id,
            "verdict": review_verdict,
            "cited_source_ids": cited_ids,
            "reason": reason,
            "evidence_quote": evidence_quote,
        })
        seen.add(claim_id)

    cited_claims = [row for row in cleaned_reviews if row["cited_source_ids"]]
    supported_cited_claims = [row for row in cited_claims if row["verdict"] == "supported"]
    citation_support_rate = (
        len(supported_cited_claims) / len(cited_claims) if cited_claims else None
    )

    return {
        "predicted_answer": predicted_answer,
        "production_report_answer_verbatim": raw_report_answer,
        "answer_extraction_reason": str(extraction_result.get("extraction_reason") or "Extracted as a verbatim substring of the production report answer."),
        "extraction_fallback_error": extraction_error,

        "judgment": {
            "answer_verdict": verdict,
            "answer_reason": str(result.get("answer_reason") or ""),
            "factual_correctness_score": scores["factual_correctness_score"],
            "faithfulness_score": scores["faithfulness_score"],
            "faithfulness_reason": str(result.get("faithfulness_reason") or ""),
            "citation_claim_reviews": cleaned_reviews,
            "claims_expected_for_judgment": len(claims),
            "claims_judged": len(cleaned_reviews),
            "unjudged_claim_ids": sorted(expected_claim_ids - seen),
            "cited_claim_count": len(cited_claims),
            "supported_cited_claim_count": len(supported_cited_claims),
            "citation_support_rate": (
                round(citation_support_rate, 6) if citation_support_rate is not None else None
            ),
            "judge_model": judge_model_id,
            "judge_revision": judge_revision,
            "judge_type": "independent_model_llm_judge",
            "judge_status": "completed",
            "judge_limitations": (
                f"Automated assessment by {judge_model_id} at immutable revision {judge_revision}. "
                "It is not human-adjudicated ground truth and may make evaluator errors."
            ),
        },
        "extractor_model": judge_model_id,
        "extractor_revision": judge_revision,
        "extractor_type": extractor_type,
        "judge_model": judge_model_id,
        "judge_revision": judge_revision,
        "judge_status": "completed",
        "judge_type": "independent_model_llm_judge",
    }
