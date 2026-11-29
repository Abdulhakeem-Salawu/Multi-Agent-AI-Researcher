from research_core.schemas import ResearchReport
from research_core.storage import ResearchRunStore


def test_sqlite_runs_are_scoped_to_the_owner(tmp_path):
    store = ResearchRunStore(tmp_path / "runs.sqlite")
    report = ResearchReport(question="How does retrieval work?", answer="Retrieval fetches evidence.")

    run_id = store.save(report, owner_uid="user-a")
    assert store.get(run_id, owner_uid="user-a") is not None
    assert store.get(run_id, owner_uid="user-b") is None
    assert store.get(run_id) is not None


def test_sqlite_research_jobs_are_scoped_and_can_be_updated(tmp_path):
    store = ResearchRunStore(tmp_path / "runs.sqlite")

    store.create_job("job-a", "How does retrieval work?", owner_uid="user-a")
    starting = store.get_job("job-a", owner_uid="user-a")

    assert starting is not None
    assert starting["status"] == "starting"
    assert store.get_job("job-a", owner_uid="user-b") is None

    store.update_job(
        "job-a",
        modal_call_id="fc-123456",
        status="running",
        stage="Verifying claims",
    )
    running = store.get_job("job-a", owner_uid="user-a")

    assert running["modal_call_id"] == "fc-123456"
    assert running["status"] == "running"
    assert running["stage"] == "Verifying claims"
