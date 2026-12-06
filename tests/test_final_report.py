from __future__ import annotations

import json

from evaluation.external.final_report import aggregate_frames_run


def test_final_aggregator_accounts_for_completed_failed_and_missing_ids(tmp_path) -> None:
    root = tmp_path / "runs"
    batch = root / "frames" / "primary-test-0"
    batch.mkdir(parents=True)

    records = [
        {
            "question_id": "0",
            "question": "Question zero?",
            "reference_answer": "Zero",
            "relevant_article_urls": ["https://en.wikipedia.org/wiki/Zero"],
            "reasoning_types": ["numerical"],
        },
        {
            "question_id": "1",
            "question": "Question one?",
            "reference_answer": "One",
            "relevant_article_urls": ["https://en.wikipedia.org/wiki/One"],
            "reasoning_types": ["temporal"],
        },
        {
            "question_id": "2",
            "question": "Question two?",
            "reference_answer": "Two",
            "relevant_article_urls": ["https://en.wikipedia.org/wiki/Two"],
            "reasoning_types": ["tabular"],
        },
    ]
    dataset_manifest = {
        "dataset_id": "frames",
        "record_count": 3,
        "source_sha256": "dataset-hash",
        "records": records,
    }
    run_manifest = {
        "dataset_id": "frames",
        "input_sha256": "dataset-hash",
        "selected_task_ids": ["0", "1"],
    }
    (batch / "dataset_manifest.json").write_text(json.dumps(dataset_manifest), encoding="utf-8")
    (batch / "run_manifest.json").write_text(json.dumps(run_manifest), encoding="utf-8")
    predictions = [
        {
            "dataset_id": "frames",
            "task_id": "0",
            "status": "completed",
            "question": "Question zero?",
            "reference_answer": "Zero",
            "reasoning_types": ["numerical"],
            "predicted_answer": "Zero",
            "retrieved_source_urls": ["https://en.wikipedia.org/wiki/Zero"],
            "metrics": {"end_to_end_answer": {"exact_match": 1.0, "token_f1": 1.0}},
        },
        {
            "dataset_id": "frames",
            "task_id": "1",
            "status": "failed",
            "failure_class": "infrastructure",
            "question": "Question one?",
            "reference_answer": "One",
            "reasoning_types": ["temporal"],
            "error": "Modal request timed out",
        },
    ]
    (batch / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions),
        encoding="utf-8",
    )

    result = aggregate_frames_run(
        root,
        primary_run_prefix="primary-test-",
        expected_count=3,
    )

    output = root / "frames" / "final-primary-test-" / "results.jsonl"
    assert output.is_file()
    with output.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    assert [row["task_id"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["status"] == "completed"
    assert rows[1]["status"] == "failed"
    assert rows[2]["status"] == "unevaluated"
    assert result["complete_824_id_accounting"]["rows_in_final_results"] == 3
    assert result["complete_824_id_accounting"]["failed_count"] == 1
    assert result["complete_824_id_accounting"]["unevaluated_count"] == 1
    assert result["complete_824_id_accounting"]["complete"] is True
    assert result["status"] == "partial"
