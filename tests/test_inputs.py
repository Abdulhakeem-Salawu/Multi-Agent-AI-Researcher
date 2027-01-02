from __future__ import annotations

from research_agent.inputs import (
    extract_follow_up_requests,
    extract_urls,
    redact_url,
    strip_urls_and_follow_ups,
)


def test_extract_urls_keeps_query_strings_and_recovers_malformed_markdown_target():
    message = (
        "Use these: https://andela.example/prep?lookup_token=secret "
        "and [RAG guide](https://prompting.example/research/rag). "
        "Malformed: https://[www.promptingguide.ai/research/rag\\]"
        "(http://www.promptingguide.ai/research/rag\\)"
    )

    urls = extract_urls(message)

    assert "https://andela.example/prep?lookup_token=secret" in urls
    assert "https://prompting.example/research/rag" in urls
    assert "http://www.promptingguide.ai/research/rag" in urls
    assert len(urls) == 3


def test_extract_follow_up_requests_and_strip_them_from_research_prompt():
    message = (
        "Research thoroughly what the technical assessment might look like.\n"
        "These links should help you further:\n"
        "https://example.org/guide?lookup_token=private\n"
        "Yes, let's do the mock interview."
    )
    urls = extract_urls(message)
    follow_ups = extract_follow_up_requests(message)
    research_question = strip_urls_and_follow_ups(message, urls, follow_ups)

    assert follow_ups == ["Yes, let's do the mock interview."]
    assert "technical assessment" in research_question
    assert "lookup_token" not in research_question
    assert "mock interview" not in research_question


def test_redact_url_masks_access_tokens_but_preserves_non_secret_query_parameters():
    safe = redact_url(
        "https://example.org/guide?lookup_token=private&language=en&access_token=other"
    )

    assert "private" not in safe
    assert "other" not in safe
    assert "lookup_token" in safe
    assert "access_token" in safe
    assert "language=en" in safe
