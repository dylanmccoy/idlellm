"""SQLite-backed persistent FIFO/priority job queue for local LLM requests."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

TERMINAL_STATUSES = ("completed", "failed", "cancelled")
NON_TERMINAL_SQL = "('queued', 'running', 'cancel_requested')"

# Additive columns added to legacy `jobs` tables (column_name, sql_definition).
_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("client", "TEXT NOT NULL DEFAULT 'legacy'"),
    ("task", "TEXT"),
    ("group_id", "TEXT"),
    ("idempotency_key", "TEXT"),
    ("request_hash", "TEXT"),
    ("model_policy_json", "TEXT"),
    ("resolved_model", "TEXT"),
    ("model_revision", "TEXT"),
    ("wait_reason", "TEXT"),
    ("started_at", "REAL"),
    ("finished_at", "REAL"),
    ("error_code", "TEXT"),
    ("error_retryable", "INTEGER"),
    ("cancel_requested", "INTEGER NOT NULL DEFAULT 0"),
    ("provenance_json", "TEXT"),
)


class IdempotencyConflictError(Exception):
    """Raised when an idempotency key is reused with a different request payload."""

    def __init__(self, job_id: str, client: str, idempotency_key: str) -> None:
        self.job_id = job_id
        self.client = client
        self.idempotency_key = idempotency_key
        super().__init__(
            f"Idempotency key conflict for client={client!r}, key={idempotency_key!r} (existing job={job_id})"
        )


def compute_request_hash(
    *,
    endpoint: str,
    payload: dict[str, Any],
    model_requested: str,
    priority: int,
    task: str | None = None,
    group_id: str | None = None,
    model_policy: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash over canonical request parameters."""
    canonical = {
        "endpoint": endpoint,
        "payload": payload,
        "model_requested": model_requested,
        "priority": priority,
        "task": task,
        "group_id": group_id,
        "model_policy": model_policy,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
    client: str = "legacy"
    task: str | None = None
    group_id: str | None = None
    idempotency_key: str | None = None
    request_hash: str | None = None
    model_policy: dict[str, Any] | None = None
    resolved_model: str | None = None
    model_revision: str | None = None
    wait_reason: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    error_code: str | None = None
    error_retryable: bool | None = None
    cancel_requested: bool = False
    provenance: dict[str, Any] | None = None


class QueueDB:
    """Thread-safe persistent SQLite queue with additive migrations and crash recovery."""

    def __init__(self, db_path: str) -> None:
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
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
            self._apply_additive_migrations()
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON jobs (status, priority DESC, created_at ASC)"
            )
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_client_idempotency
                ON jobs (client, idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_client_group ON jobs (client, group_id) WHERE group_id IS NOT NULL"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    outcome TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    model_revision TEXT,
                    artifact_fingerprint TEXT,
                    runtime_build TEXT,
                    timings_json TEXT,
                    token_counts_json TEXT,
                    FOREIGN KEY (job_id) REFERENCES jobs(id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_job_attempts_job_id ON job_attempts (job_id, attempt_number)"
            )
            # Recover any jobs that were mid-flight when the server last stopped.
            # If cancel was already requested before restart, finalize as cancelled.
            now = time.time()
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled', updated_at = ?, finished_at = COALESCE(finished_at, ?),
                    wait_reason = NULL
                WHERE status IN ('queued', 'running', 'cancel_requested') AND cancel_requested = 1
                """,
                (now, now),
            )
            self._conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', updated_at = ?, wait_reason = COALESCE(wait_reason, 'server_restart')
                WHERE status = 'running' AND cancel_requested = 0
                """,
                (now,),
            )
            self._conn.commit()

    def _apply_additive_migrations(self) -> None:
        existing_cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                self._conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")

    def enqueue_with_status(
        self,
        endpoint: str,
        payload: dict[str, Any],
        model_requested: str = "auto",
        priority: int = 0,
        *,
        client: str = "legacy",
        task: str | None = None,
        group_id: str | None = None,
        idempotency_key: str | None = None,
        model_policy: dict[str, Any] | None = None,
        resolved_model: str | None = None,
        model_revision: str | None = None,
        wait_reason: str | None = None,
    ) -> tuple[QueueJob, bool]:
        """Insert a new job or return existing job on idempotent retry.

        Returns `(job, created)` where `created` is False if an existing job was returned.
        Raises `IdempotencyConflictError` if `(client, idempotency_key)` exists with a different payload.
        """
        now = time.time()
        job_id = str(uuid.uuid4())
        norm_client = client or "legacy"
        norm_key = idempotency_key if idempotency_key not in (None, "") else None
        payload_json = json.dumps(payload)
        policy_json = json.dumps(model_policy) if model_policy is not None else None
        req_hash = compute_request_hash(
            endpoint=endpoint,
            payload=payload,
            model_requested=model_requested,
            priority=priority,
            task=task,
            group_id=group_id,
            model_policy=model_policy,
        )

        with self._lock:
            if norm_key is not None:
                existing = self._conn.execute(
                    "SELECT * FROM jobs WHERE client = ? AND idempotency_key = ?",
                    (norm_client, norm_key),
                ).fetchone()
                if existing is not None:
                    if existing["request_hash"] != req_hash:
                        raise IdempotencyConflictError(existing["id"], norm_client, norm_key)
                    return self._row_to_job(existing), False

            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs (
                        id, created_at, updated_at, status, priority,
                        model_requested, endpoint, payload_json, attempts,
                        client, task, group_id, idempotency_key, request_hash,
                        model_policy_json, resolved_model, model_revision, wait_reason,
                        cancel_requested
                    ) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        job_id, now, now, priority, model_requested, endpoint, payload_json,
                        norm_client, task, group_id, norm_key, req_hash,
                        policy_json, resolved_model, model_revision, wait_reason,
                    ),
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                if norm_key is None:
                    raise
                existing = self._conn.execute(
                    "SELECT * FROM jobs WHERE client = ? AND idempotency_key = ?",
                    (norm_client, norm_key),
                ).fetchone()
                if existing is None:
                    raise
                if existing["request_hash"] != req_hash:
                    raise IdempotencyConflictError(existing["id"], norm_client, norm_key)
                return self._row_to_job(existing), False

            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row), True

    def enqueue(
        self,
        endpoint: str,
        payload: dict[str, Any],
        model_requested: str = "auto",
        priority: int = 0,
        *,
        client: str = "legacy",
        task: str | None = None,
        group_id: str | None = None,
        idempotency_key: str | None = None,
        model_policy: dict[str, Any] | None = None,
        resolved_model: str | None = None,
        model_revision: str | None = None,
        wait_reason: str | None = None,
    ) -> QueueJob:
        """Insert a new job (or return existing on idempotent retry)."""
        job, _ = self.enqueue_with_status(
            endpoint=endpoint,
            payload=payload,
            model_requested=model_requested,
            priority=priority,
            client=client,
            task=task,
            group_id=group_id,
            idempotency_key=idempotency_key,
            model_policy=model_policy,
            resolved_model=resolved_model,
            model_revision=model_revision,
            wait_reason=wait_reason,
        )
        return job

    def has_work(self, *, exclude_queued_alias: str | None = None) -> bool:
        """Running jobs always count. Ignore queued jobs pinned to an unavailable profile."""
        with self._lock:
            return self._conn.execute(
                """
                SELECT 1 FROM jobs
                WHERE status = 'running'
                   OR (status = 'queued' AND cancel_requested = 0
                       AND (? IS NULL OR resolved_model IS NULL OR resolved_model != ?))
                LIMIT 1
                """,
                (exclude_queued_alias, exclude_queued_alias),
            ).fetchone() is not None

    def list_queued_jobs(self) -> list[QueueJob]:
        """Return all non-cancelled queued jobs in priority/FIFO dispatch order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued' AND cancel_requested = 0
                ORDER BY priority DESC, created_at ASC
                """
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def claim_job(self, job_id: str) -> QueueJob | None:
        """Atomically transition a specific queued job to running."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    updated_at = ?,
                    started_at = COALESCE(started_at, ?),
                    wait_reason = NULL,
                    attempts = attempts + 1
                WHERE id = ? AND status = 'queued' AND cancel_requested = 0
                """,
                (now, now, job_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(updated) if updated else None

    def dequeue_next(self) -> QueueJob | None:
        """Atomically claim the highest-priority oldest queued job."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued' AND cancel_requested = 0
                ORDER BY priority DESC, created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    updated_at = ?,
                    started_at = COALESCE(started_at, ?),
                    wait_reason = NULL,
                    attempts = attempts + 1
                WHERE id = ? AND status = 'queued' AND cancel_requested = 0
                """,
                (now, now, row["id"]),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
            return self._row_to_job(updated) if updated else None

    def requeue(
        self,
        job_id: str,
        error: str | None = None,
        *,
        wait_reason: str | None = None,
    ) -> bool:
        """Return a running job back to queued (e.g. preempted by gaming).

        Returns False if the job is already terminal or cancel_requested.
        """
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', updated_at = ?, error = ?, wait_reason = ?
                WHERE id = ? AND status = 'running' AND cancel_requested = 0
                """,
                (now, error, wait_reason, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_completed(
        self,
        job_id: str,
        result: dict[str, Any],
        *,
        provenance: dict[str, Any] | None = None,
    ) -> bool:
        """Mark a non-terminal job completed and persist its JSON result."""
        now = time.time()
        prov_json = json.dumps(provenance) if provenance is not None else None
        with self._lock:
            cur = self._conn.execute(
                f"""
                UPDATE jobs
                SET status = 'completed',
                    updated_at = ?,
                    finished_at = ?,
                    result_json = ?,
                    error = NULL,
                    error_code = NULL,
                    error_retryable = NULL,
                    wait_reason = NULL,
                    provenance_json = COALESCE(?, provenance_json)
                WHERE id = ? AND status IN {NON_TERMINAL_SQL}
                """,
                (now, now, json.dumps(result), prov_json, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_failed(
        self,
        job_id: str,
        error: str,
        *,
        error_code: str | None = None,
        error_retryable: bool | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> bool:
        """Mark a non-terminal job failed with an error string."""
        now = time.time()
        retryable_int = None if error_retryable is None else int(error_retryable)
        prov_json = json.dumps(provenance) if provenance is not None else None
        with self._lock:
            cur = self._conn.execute(
                f"""
                UPDATE jobs
                SET status = 'failed',
                    updated_at = ?,
                    finished_at = ?,
                    error = ?,
                    error_code = ?,
                    error_retryable = ?,
                    wait_reason = NULL,
                    provenance_json = COALESCE(?, provenance_json)
                WHERE id = ? AND status IN {NON_TERMINAL_SQL}
                """,
                (now, now, error, error_code, retryable_int, prov_json, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_cancelled(self, job_id: str, reason: str | None = None) -> bool:
        """Mark a non-terminal job cancelled."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                f"""
                UPDATE jobs
                SET status = 'cancelled',
                    updated_at = ?,
                    finished_at = ?,
                    cancel_requested = 1,
                    wait_reason = NULL,
                    error = COALESCE(?, error)
                WHERE id = ? AND status IN {NON_TERMINAL_SQL}
                """,
                (now, now, reason, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued job. Returns True if cancelled."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled',
                    updated_at = ?,
                    finished_at = ?,
                    cancel_requested = 1,
                    wait_reason = NULL
                WHERE id = ? AND status = 'queued'
                """,
                (now, now, job_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def request_cancel(self, job_id: str, reason: str = "cancelled by client") -> tuple[str, str]:
        """Request immediate best-effort cancellation for a job.

        Returns `(outcome, status)` where `outcome` is one of:
        - `'not_found'` (status `''`)
        - `'cancelled'` (transitioned from queued/running/cancel_requested -> cancelled)
        - `'already_terminal'` (status is completed/failed/cancelled)
        """
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return "not_found", ""
            status = row["status"]
            if status in TERMINAL_STATUSES:
                return "already_terminal", status
            cur = self._conn.execute(
                f"""
                UPDATE jobs
                SET status = 'cancelled',
                    updated_at = ?,
                    finished_at = COALESCE(finished_at, ?),
                    cancel_requested = 1,
                    wait_reason = NULL,
                    error = ?
                WHERE id = ? AND status IN {NON_TERMINAL_SQL}
                """,
                (now, now, reason, job_id),
            )
            self._conn.commit()
            if cur.rowcount > 0:
                return "cancelled", "cancelled"
            latest = self._conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return "already_terminal", (latest["status"] if latest else status)

    def cancel_group(self, client: str, group_id: str, reason: str = "cancelled by group") -> list[str]:
        """Cancel all queued/running jobs in `(client, group_id)` and return their IDs."""
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id FROM jobs
                WHERE client = ? AND group_id = ? AND status IN {NON_TERMINAL_SQL}
                """,
                (client, group_id),
            ).fetchall()
            job_ids = [r["id"] for r in rows]
            if job_ids:
                self._conn.execute(
                    f"""
                    UPDATE jobs
                    SET status = 'cancelled',
                        updated_at = ?,
                        finished_at = COALESCE(finished_at, ?),
                        cancel_requested = 1,
                        wait_reason = NULL,
                        error = ?
                    WHERE client = ? AND group_id = ? AND status IN {NON_TERMINAL_SQL}
                    """,
                    (now, now, reason, client, group_id),
                )
                self._conn.commit()
            return job_ids

    def count_failure_attempts(self, job_id: str) -> int:
        """Count non-preemption failed attempts (preemption consumes zero retry budget)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM job_attempts WHERE job_id = ? AND outcome = 'failed'",
                (job_id,),
            ).fetchone()
            return int(row["c"]) if row else 0

    def record_attempt_start(
        self,
        job_id: str,
        attempt_number: int,
        *,
        model_revision: str | None = None,
        artifact_fingerprint: str | None = None,
        runtime_build: str | None = None,
    ) -> int:
        """Insert a new job_attempts row and return its row ID."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO job_attempts (
                    job_id, attempt_number, started_at,
                    model_revision, artifact_fingerprint, runtime_build
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, attempt_number, now, model_revision, artifact_fingerprint, runtime_build),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def record_attempt_end(
        self,
        attempt_id: int,
        outcome: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
        timings: dict[str, Any] | None = None,
        token_counts: dict[str, Any] | None = None,
    ) -> None:
        """Finalize an existing job_attempts row."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE job_attempts
                SET ended_at = ?, outcome = ?, error_code = ?, error_message = ?,
                    timings_json = ?, token_counts_json = ?
                WHERE id = ?
                """,
                (
                    now,
                    outcome,
                    error_code,
                    error_message,
                    json.dumps(timings) if timings is not None else None,
                    json.dumps(token_counts) if token_counts is not None else None,
                    attempt_id,
                ),
            )
            self._conn.commit()

    def get_attempts(self, job_id: str) -> list[dict[str, Any]]:
        """Return ordered attempt history for a job."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM job_attempts WHERE job_id = ? ORDER BY attempt_number ASC, id ASC",
                (job_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "job_id": r["job_id"],
                "attempt_number": r["attempt_number"],
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                "outcome": r["outcome"],
                "error_code": r["error_code"],
                "error_message": r["error_message"],
                "model_revision": r["model_revision"],
                "artifact_fingerprint": r["artifact_fingerprint"],
                "runtime_build": r["runtime_build"],
                "timings": json.loads(r["timings_json"]) if r["timings_json"] else None,
                "token_counts": json.loads(r["token_counts_json"]) if r["token_counts_json"] else None,
            }
            for r in rows
        ]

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
        retryable_raw = row["error_retryable"]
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
            client=row["client"],
            task=row["task"],
            group_id=row["group_id"],
            idempotency_key=row["idempotency_key"],
            request_hash=row["request_hash"],
            model_policy=json.loads(row["model_policy_json"]) if row["model_policy_json"] else None,
            resolved_model=row["resolved_model"],
            model_revision=row["model_revision"],
            wait_reason=row["wait_reason"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            error_code=row["error_code"],
            error_retryable=None if retryable_raw is None else bool(retryable_raw),
            cancel_requested=bool(row["cancel_requested"]),
            provenance=json.loads(row["provenance_json"]) if row["provenance_json"] else None,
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
            "client": job.client,
            "task": job.task,
            "group_id": job.group_id,
            "wait_reason": job.wait_reason,
            "error_code": job.error_code,
        }
