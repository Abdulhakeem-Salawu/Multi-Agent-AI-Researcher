from __future__ import annotations

from research_core.schemas import ResearchReport
from research_core.storage import ResearchRunStore


def _report(question: str) -> ResearchReport:
    return ResearchReport(question=question, answer=f"Findings for: {question}")


def test_run_history_is_newest_first_and_scoped_to_owner(tmp_path):
    store = ResearchRunStore(tmp_path / "runs.sqlite3")
    first_id = store.save(
        _report("Research question belonging to user one"),
        owner_uid="user-one",
        activity_events=[{"event_id": 1, "type": "worker_started", "title": "Started", "message": "Started", "created_at": "2026-11-29T10:00:00Z"}],
    )
    other_id = store.save(
        _report("Research question belonging to another user"),
        owner_uid="user-two",
    )
    latest_id = store.save(
        _report("A newer question belonging to user one"),
        owner_uid="user-one",
    )

    history = store.list_runs(owner_uid="user-one", limit=20)

    assert [item["run_id"] for item in history] == [latest_id, first_id]
    assert all("another user" not in item["question"] for item in history)
    assert history[1]["activity_events"][0]["type"] == "worker_started"
    assert store.get(first_id, owner_uid="user-two") is None
    assert store.get(other_id, owner_uid="user-two")["run_id"] == other_id


def test_job_activity_events_round_trip_through_sqlite(tmp_path):
    store = ResearchRunStore(tmp_path / "runs.sqlite3")
    store.create_job("job-123", "How do research agents find sources?", owner_uid="user-one")
    events = [
        {
            "event_id": 1,
            "type": "search_started",
            "title": "Searching",
            "message": "Searching for sources",
            "created_at": "2026-11-29T10:00:00Z",
        }
    ]

    store.update_job("job-123", status="running", events=events)
    job = store.get_job("job-123", owner_uid="user-one")

    assert job is not None
    assert job["status"] == "running"
    assert job["events"] == events
    assert store.get_job("job-123", owner_uid="user-two") is None
