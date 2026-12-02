from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .schemas import ResearchReport


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchRunStorage(Protocol):
    """Persistence contract shared by local SQLite and managed cloud storage."""

    def save(
        self,
        report: ResearchReport,
        owner_uid: str | None = None,
        activity_events: list[dict] | None = None,
    ) -> int: ...

    def get(self, run_id: int, owner_uid: str | None = None) -> dict | None: ...

    def list_runs(self, owner_uid: str | None = None, limit: int = 50) -> list[dict]: ...

    def create_job(self, job_id: str, question: str, owner_uid: str | None = None) -> None: ...

    def get_job(self, job_id: str, owner_uid: str | None = None) -> dict | None: ...

    def update_job(self, job_id: str, **updates) -> None: ...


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
                    owner_uid TEXT,
                    activity_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(research_runs)")}
            if "owner_uid" not in columns:
                connection.execute("ALTER TABLE research_runs ADD COLUMN owner_uid TEXT")
            if "activity_json" not in columns:
                connection.execute(
                    "ALTER TABLE research_runs ADD COLUMN activity_json TEXT NOT NULL DEFAULT '[]'"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_jobs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    owner_uid TEXT,
                    modal_call_id TEXT,
                    status TEXT NOT NULL,
                    stage TEXT,
                    run_id INTEGER,
                    error TEXT,
                    events_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            job_columns = {row[1] for row in connection.execute("PRAGMA table_info(research_jobs)")}
            if "events_json" not in job_columns:
                connection.execute(
                    "ALTER TABLE research_jobs ADD COLUMN events_json TEXT NOT NULL DEFAULT '[]'"
                )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def save(
        self,
        report: ResearchReport,
        owner_uid: str | None = None,
        activity_events: list[dict] | None = None,
    ) -> int:
        payload = report.model_dump(mode="json")
        payload["run_id"] = None
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                INSERT INTO research_runs(
                    created_at, question, report_json, owner_uid, activity_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report.created_at.isoformat(),
                    report.question,
                    json.dumps(payload, ensure_ascii=False),
                    owner_uid,
                    json.dumps(activity_events or [], ensure_ascii=False),
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def get(self, run_id: int, owner_uid: str | None = None) -> dict | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT report_json, owner_uid, activity_json FROM research_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None or (owner_uid is not None and row[1] != owner_uid):
            return None
        payload = json.loads(row[0])
        payload["run_id"] = run_id
        try:
            payload["activity_events"] = json.loads(row[2] or "[]")
        except (TypeError, json.JSONDecodeError):
            payload["activity_events"] = []
        return payload

    def list_runs(self, owner_uid: str | None = None, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        with closing(self._connect()) as connection:
            if owner_uid is None:
                rows = connection.execute(
                    """
                    SELECT id, created_at, question, report_json, activity_json
                    FROM research_runs ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT id, created_at, question, report_json, activity_json
                    FROM research_runs WHERE owner_uid = ? ORDER BY id DESC LIMIT ?
                    """,
                    (owner_uid, limit),
                ).fetchall()
        items = []
        for run_id, created_at, question, report_json, activity_json in rows:
            try:
                report = json.loads(report_json)
                events = json.loads(activity_json or "[]")
            except (TypeError, json.JSONDecodeError):
                report, events = {}, []
            items.append(
                {
                    "run_id": int(run_id),
                    "created_at": created_at,
                    "question": question,
                    "source_count": len(report.get("sources") or []),
                    "claim_count": len(report.get("claim_verifications") or []),
                    "research_rounds": int(report.get("research_rounds") or 0),
                    "activity_events": events if isinstance(events, list) else [],
                }
            )
        return items

    def create_job(self, job_id: str, question: str, owner_uid: str | None = None) -> None:
        now = _utc_now()
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO research_jobs(
                    id, created_at, updated_at, question, owner_uid,
                    modal_call_id, status, stage, run_id, error
                ) VALUES (?, ?, ?, ?, ?, NULL, 'starting', 'Submitting research request', NULL, NULL)
                """,
                (job_id, now, now, question, owner_uid),
            )
            connection.commit()

    def get_job(self, job_id: str, owner_uid: str | None = None) -> dict | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT id, created_at, updated_at, question, owner_uid,
                       modal_call_id, status, stage, run_id, error, events_json
                FROM research_jobs WHERE id = ?
                """,
                (job_id,),
            ).fetchone()
        if row is None or (owner_uid is not None and row[4] != owner_uid):
            return None
        keys = (
            "job_id", "created_at", "updated_at", "question", "owner_uid",
            "modal_call_id", "status", "stage", "run_id", "error", "events_json",
        )
        result = dict(zip(keys, row))
        try:
            result["events"] = json.loads(result.pop("events_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            result["events"] = []
        return result

    def update_job(self, job_id: str, **updates) -> None:
        allowed = {"modal_call_id", "status", "stage", "run_id", "error", "events"}
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"Unsupported research-job fields: {', '.join(sorted(unknown))}")
        if not updates:
            return
        if "events" in updates:
            updates["events_json"] = json.dumps(updates.pop("events"), ensure_ascii=False)
        updates["updated_at"] = _utc_now()
        assignments = ", ".join(f"{field} = ?" for field in updates)
        values = [*updates.values(), job_id]
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                f"UPDATE research_jobs SET {assignments} WHERE id = ?",
                values,
            )
            connection.commit()
        if cursor.rowcount == 0:
            raise KeyError(f"Research job {job_id} was not found.")


class FirestoreResearchRunStore:
    """Firestore-backed run and job storage with a transactionally allocated run ID."""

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
        self._jobs = self._client.collection("research_jobs")
        self._counter = self._client.collection("_system").document("research_run_counter")

    def save(
        self,
        report: ResearchReport,
        owner_uid: str | None = None,
        activity_events: list[dict] | None = None,
    ) -> int:
        payload = report.model_dump(mode="json")
        payload["run_id"] = None
        report_json = json.dumps(payload, ensure_ascii=False)
        run_data = {
            "created_at": report.created_at.isoformat(),
            "question": report.question,
            "report_json": report_json,
            "owner_uid": owner_uid,
            "activity_events": activity_events or [],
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
        events = data.get("activity_events") or []
        payload["activity_events"] = events if isinstance(events, list) else []
        return payload

    def list_runs(self, owner_uid: str | None = None, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        query = self._runs
        if owner_uid is not None:
            query = query.where("owner_uid", "==", owner_uid)
        snapshots = query.stream()
        items = []
        for snapshot in snapshots:
            data = snapshot.to_dict() or {}
            try:
                report = json.loads(data.get("report_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                report = {}
            events = data.get("activity_events") or []
            run_id = int(snapshot.id)
            items.append(
                {
                    "run_id": run_id,
                    "created_at": data.get("created_at") or report.get("created_at") or "",
                    "question": data.get("question") or report.get("question") or "",
                    "source_count": len(report.get("sources") or []),
                    "claim_count": len(report.get("claim_verifications") or []),
                    "research_rounds": int(report.get("research_rounds") or 0),
                    "activity_events": events if isinstance(events, list) else [],
                }
            )
        items.sort(key=lambda item: (str(item["created_at"]), item["run_id"]), reverse=True)
        return items[:limit]

    def create_job(self, job_id: str, question: str, owner_uid: str | None = None) -> None:
        now = _utc_now()
        self._jobs.document(job_id).set(
            {
                "created_at": now,
                "updated_at": now,
                "question": question,
                "owner_uid": owner_uid,
                "modal_call_id": None,
                "status": "starting",
                "stage": "Submitting research request",
                "run_id": None,
                "error": None,
                "events": [],
            }
        )

    def get_job(self, job_id: str, owner_uid: str | None = None) -> dict | None:
        snapshot = self._jobs.document(job_id).get()
        if not snapshot.exists:
            return None
        data = snapshot.to_dict() or {}
        if owner_uid is not None and data.get("owner_uid") != owner_uid:
            return None
        return {"job_id": job_id, **data}

    def update_job(self, job_id: str, **updates) -> None:
        allowed = {"modal_call_id", "status", "stage", "run_id", "error", "events"}
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"Unsupported research-job fields: {', '.join(sorted(unknown))}")
        if not updates:
            return
        updates["updated_at"] = _utc_now()
        self._jobs.document(job_id).update(updates)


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
