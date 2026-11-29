from research_core.schemas import ResearchReport
from research_core.storage import ResearchRunStore


def test_sqlite_runs_are_scoped_to_the_owner(tmp_path):
    store = ResearchRunStore(tmp_path / "runs.sqlite")
    report = ResearchReport(question="How does retrieval work?", answer="Retrieval fetches evidence.")

    run_id = store.save(report, owner_uid="user-a")
    assert store.get(run_id, owner_uid="user-a") is not None
    assert store.get(run_id, owner_uid="user-b") is None
    assert store.get(run_id) is not None
