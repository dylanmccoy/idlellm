"""SQLite-backed persistent FIFO/priority job queue for local LLM requests."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any


@dataclass
class QueueJob:
    """Represents a single queued or processed LLM request."""

    id: str
    created_at: float
    updated_at: float
    status: str
    priority: int
    model_requested: str
    endpoint: str
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    attempts: int


class QueueDB:
    """Thread-safe persistent SQLite queue with crash recovery."""

    def __init__(self, db_path: str) -> None:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    model_requested TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON jobs (status, priority DESC, created_at ASC)"
            )
            # Recover any jobs that were mid-flight when the server last stopped
            now = time.time()
            self._conn.execute(
                "UPDATE jobs SET status = 'queued', updated_at = ? WHERE status = 'running'",
                (now,),
            )
            self._conn.commit()

    def enqueue(
        self,
        endpoint: str,
        payload: dict[str, Any],
        model_requested: str = "auto",
        priority: int = 0,
    ) -> QueueJob:
        """Insert a new job into the persistent queue."""
        now = time.time()
        job_id = str(uuid.uuid4())
        payload_json = json.dumps(payload)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, created_at, updated_at, status, priority,
                    model_requested, endpoint, payload_json, attempts
                ) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, 0)
                """,
                (job_id, now, now, priority, model_requested, endpoint, payload_json),
            )
            self._conn.commit()
        return QueueJob(
            id=job_id,
            created_at=now,
            updated_at=now,
            status="queued",
            priority=priority,
            model_requested=model_requested,
            endpoint=endpoint,
            payload=payload,
            result=None,
            error=None,
            attempts=0,
        )

    def dequeue_next(self) -> QueueJob | None:
        """Atomically claim the highest-priority oldest queued job."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued'
                ORDER BY priority DESC, created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'running', updated_at = ?, attempts = attempts + 1
                WHERE id = ? AND status = 'queued'
                """,
                (now, row["id"]),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
            return self._row_to_job(updated) if updated else None

    def requeue(self, job_id: str, error: str | None = None) -> None:
        """Return a running job back to queued (e.g. preempted by gaming)."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', updated_at = ?, error = ?
                WHERE id = ? AND status = 'running'
                """,
                (now, error, job_id),
            )
            self._conn.commit()

    def mark_completed(self, job_id: str, result: dict[str, Any]) -> None:
        """Mark a job completed and persist its JSON result."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'completed', updated_at = ?, result_json = ?, error = NULL
                WHERE id = ?
                """,
                (now, json.dumps(result), job_id),
            )
            self._conn.commit()

    def mark_failed(self, job_id: str, error: str) -> None:
        """Mark a job failed with an error string."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', updated_at = ?, error = ?
                WHERE id = ?
                """,
                (now, error, job_id),
            )
            self._conn.commit()

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued job. Returns True if cancelled."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled', updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (now, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_job(self, job_id: str) -> QueueJob | None:
        """Fetch a single job by ID."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        """List recent jobs as summary dictionaries."""
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._job_summary(self._row_to_job(r)) for r in rows]

    def stats(self) -> dict[str, int]:
        """Return counts per status."""
        counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS c FROM jobs GROUP BY status"
            ).fetchall()
        for row in rows:
            counts[row["status"]] = row["c"]
        return counts

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> QueueJob:
        return QueueJob(
            id=row["id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            status=row["status"],
            priority=row["priority"],
            model_requested=row["model_requested"],
            endpoint=row["endpoint"],
            payload=json.loads(row["payload_json"]),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=row["error"],
            attempts=row["attempts"],
        )

    @staticmethod
    def _job_summary(job: QueueJob) -> dict[str, Any]:
        return {
            "id": job.id,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "status": job.status,
            "priority": job.priority,
            "model_requested": job.model_requested,
            "endpoint": job.endpoint,
            "attempts": job.attempts,
            "error": job.error,
        }
