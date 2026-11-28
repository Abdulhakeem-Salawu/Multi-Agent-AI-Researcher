from __future__ import annotations

import pytest

from research_core.storage import FirestoreResearchRunStore, ResearchRunStore, build_run_store


def test_build_run_store_defaults_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.delenv("RESEARCH_STORAGE_BACKEND", raising=False)

    store = build_run_store(tmp_path / "runs.sqlite3")

    assert isinstance(store, ResearchRunStore)


def test_build_run_store_selects_firestore(monkeypatch):
    from google.cloud import firestore

    class FakeClient:
        def collection(self, name):
            return name

    monkeypatch.setattr(firestore, "Client", lambda **kwargs: FakeClient())
    monkeypatch.setenv("RESEARCH_STORAGE_BACKEND", "firestore")

    store = build_run_store()

    assert isinstance(store, FirestoreResearchRunStore)
    assert store._runs == "research_runs"
    assert store._counter == "_system"


def test_build_run_store_rejects_unknown_backend():
    with pytest.raises(ValueError, match="RESEARCH_STORAGE_BACKEND"):
        build_run_store(backend="unknown")
