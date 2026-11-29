from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol

from .schemas import ResearchReport


class ResearchRunStorage(Protocol):
    """Persistence contract shared by local SQLite and managed cloud storage."""

    def save(self, report: ResearchReport, owner_uid: str | None = None) -> int: ...

    def get(self, run_id: int, owner_uid: str | None = None) -> dict | None: ...


class ResearchRunStore:
    """SQLite store for local development; do not use on ephemeral Cloud Run disk."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    owner_uid TEXT
                )
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(research_runs)")}
            if "owner_uid" not in columns:
                connection.execute("ALTER TABLE research_runs ADD COLUMN owner_uid TEXT")
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def save(self, report: ResearchReport, owner_uid: str | None = None) -> int:
        payload = report.model_dump(mode="json")
        payload["run_id"] = None
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "INSERT INTO research_runs(created_at, question, report_json, owner_uid) VALUES (?, ?, ?, ?)",
                (
                    report.created_at.isoformat(),
                    report.question,
                    json.dumps(payload, ensure_ascii=False),
                    owner_uid,
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def get(self, run_id: int, owner_uid: str | None = None) -> dict | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT report_json, owner_uid FROM research_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None or (owner_uid is not None and row[1] != owner_uid):
            return None
        payload = json.loads(row[0])
        payload["run_id"] = run_id
        return payload


class FirestoreResearchRunStore:
    """Firestore-backed run storage with a transactionally allocated integer run ID."""

    def __init__(self, project_id: str | None = None, client=None) -> None:
        try:
            from google.cloud import firestore
        except ImportError as exc:
            raise RuntimeError(
                "Firestore storage requires google-cloud-firestore. Install the 'firestore' extra."
            ) from exc

        self._firestore = firestore
        self._client = client or firestore.Client(
            project=project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        )
        self._runs = self._client.collection("research_runs")
        self._counter = self._client.collection("_system").document("research_run_counter")

    def save(self, report: ResearchReport, owner_uid: str | None = None) -> int: 
        payload = report.model_dump(mode="json")
        payload["run_id"] = None
        report_json = json.dumps(payload, ensure_ascii=False)
        run_data = {
            "created_at": report.created_at.isoformat(),
            "question": report.question,
            "report_json": report_json,
            "owner_uid": owner_uid,
        }

        @self._firestore.transactional
        def save_transaction(transaction):
            snapshot = self._counter.get(transaction=transaction)
            current_id = int(snapshot.get("last_id") or 0) if snapshot.exists else 0
            run_id = current_id + 1
            transaction.set(self._counter, {"last_id": run_id}, merge=True)
            transaction.set(self._runs.document(str(run_id)), run_data)
            return run_id

        return int(save_transaction(self._client.transaction()))

    def get(self, run_id: int, owner_uid: str | None = None) -> dict | None:
        if run_id < 1:
            return None
        snapshot = self._runs.document(str(run_id)).get()
        if not snapshot.exists:
            return None
        data = snapshot.to_dict() or {}
        if owner_uid is not None and data.get("owner_uid") != owner_uid:
            return None
        try:
            payload = json.loads(data["report_json"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Stored Firestore report {run_id} is malformed.") from exc
        payload["run_id"] = run_id
        return payload


def build_run_store(
    database_path: str | Path = "data/research_runs.sqlite3",
    *,
    backend: str | None = None,
    project_id: str | None = None,
) -> ResearchRunStorage:
    """Select a durable storage backend for the active runtime."""
    selected_backend = (backend or os.getenv("RESEARCH_STORAGE_BACKEND", "sqlite")).strip().lower()
    if selected_backend == "sqlite":
        return ResearchRunStore(database_path)
    if selected_backend == "firestore":
        return FirestoreResearchRunStore(project_id=project_id)
    raise ValueError("RESEARCH_STORAGE_BACKEND must be either 'sqlite' or 'firestore'.")
