"""T4 tests: additive SQLite migration, idempotency, conflict 409, and terminal-state guards."""

from __future__ import annotations

import os
import shutil
import sqlite3
import unittest

import aiohttp

from queue_db import IdempotencyConflictError, QueueDB
from server import LocalAIProxy
from tests.test_helpers import make_temp_dir, make_test_config, run_proxy_server

PROD_DB_PATH = r"D:\idlellm\data\queue.db"


class QueueMigrationAndIdempotencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_migration_on_copy_of_existing_prod_db(self) -> None:
        """Migrating a temporary copy of data/queue.db preserves all existing rows."""
        if not os.path.exists(PROD_DB_PATH):
            self.skipTest("Production queue.db not present")
        copy_path = os.path.join(self.tmp.name, "queue-copy.db")
        shutil.copy2(PROD_DB_PATH, copy_path)
        for suffix in ("-wal", "-shm"):
            src = PROD_DB_PATH + suffix
            if os.path.exists(src):
                shutil.copy2(src, copy_path + suffix)

        src_conn = sqlite3.connect(f"file:{copy_path}?mode=ro", uri=True)
        before_count = src_conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        # Older databases predate these; the migration backfills them.
        clients: dict[str, str] = {}
        if any(r[1] == "client" for r in src_conn.execute("PRAGMA table_info(jobs)")):
            clients = dict(src_conn.execute("SELECT id, client FROM jobs"))
        attempts: dict[str, int] = {}
        if src_conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'job_attempts'").fetchone():
            attempts = dict(src_conn.execute("SELECT job_id, COUNT(*) FROM job_attempts GROUP BY job_id"))
        src_conn.close()

        db = QueueDB(copy_path)
        try:
            after_jobs = db.list_jobs(limit=10000)
            self.assertEqual(len(after_jobs), before_count)
            for summary in after_jobs:
                job = db.get_job(summary["id"])
                self.assertIsNotNone(job)
                self.assertEqual(job.client, clients.get(job.id, "legacy"))  # type: ignore[union-attr]
                self.assertEqual(len(db.get_attempts(summary["id"])), attempts.get(summary["id"], 0))
        finally:
            db.close()

    def test_list_jobs_reads_only_the_listed_summaries(self) -> None:
        """The dashboard polls this list, so it must not scan or parse whole jobs."""
        db = QueueDB(os.path.join(self.tmp.name, "list.db"))
        try:
            ids = [db.enqueue("/v1/chat/completions", {"model": "auto", "n": n}).id for n in range(6)]
            for age, job_id in enumerate(ids):
                db._conn.execute(
                    "UPDATE jobs SET created_at = ?, status = ?, payload_json = 'unread' WHERE id = ?",
                    (age, "completed" if age % 2 else "failed", job_id),
                )
            db._conn.commit()
            statements: list[str] = []
            db._conn.set_trace_callback(statements.append)
            newest = db.list_jobs(limit=3)
            failed = db.list_jobs(limit=2, status="failed")
            db._conn.set_trace_callback(None)

            self.assertEqual([job["id"] for job in newest], [ids[5], ids[4], ids[3]])
            self.assertEqual([job["id"] for job in failed], [ids[4], ids[2]])
            self.assertEqual(set(newest[0]), {
                "id", "created_at", "updated_at", "status", "priority", "model_requested", "endpoint",
                "attempts", "error", "client", "task", "group_id", "wait_reason", "error_code"})
            for statement in statements:
                plan = [row[3] for row in db._conn.execute("EXPLAIN QUERY PLAN " + statement)]
                reads = [step for step in plan if step.startswith(("SCAN", "SEARCH"))]
                self.assertEqual(len(reads), 2, plan)
                self.assertTrue(any("COVERING INDEX" in step for step in reads), plan)
                self.assertTrue(any("INTEGER PRIMARY KEY" in step for step in reads), plan)
        finally:
            db.close()

    def test_idempotency_and_conflict_and_legacy_no_key(self) -> None:
        db = QueueDB(os.path.join(self.tmp.name, "idem.db"))
        try:
            payload_a = {"model": "auto", "messages": [{"role": "user", "content": "a"}]}
            payload_b = {"model": "auto", "messages": [{"role": "user", "content": "b"}]}

            j1, c1 = db.enqueue_with_status(
                "/v1/chat/completions", payload_a, client="app1", idempotency_key="k1"
            )
            j2, c2 = db.enqueue_with_status(
                "/v1/chat/completions", payload_a, client="app1", idempotency_key="k1"
            )
            self.assertTrue(c1)
            self.assertFalse(c2)
            self.assertEqual(j1.id, j2.id)

            # Same key under a different client is distinct
            j3, c3 = db.enqueue_with_status(
                "/v1/chat/completions", payload_a, client="app2", idempotency_key="k1"
            )
            self.assertTrue(c3)
            self.assertNotEqual(j1.id, j3.id)

            # Same (client, key) with changed payload raises IdempotencyConflictError
            with self.assertRaises(IdempotencyConflictError) as ctx:
                db.enqueue_with_status(
                    "/v1/chat/completions", payload_b, client="app1", idempotency_key="k1"
                )
            self.assertEqual(ctx.exception.job_id, j1.id)

            # Without idempotency_key, always creates a new job
            j4 = db.enqueue("/v1/chat/completions", payload_a)
            j5 = db.enqueue("/v1/chat/completions", payload_a)
            self.assertNotEqual(j4.id, j5.id)
        finally:
            db.close()

    def test_terminal_state_guards_prevent_late_overwrite(self) -> None:
        db = QueueDB(os.path.join(self.tmp.name, "guards.db"))
        try:
            j_cancel = db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []})
            self.assertTrue(db.mark_cancelled(j_cancel.id, "user cancel"))
            self.assertFalse(db.mark_completed(j_cancel.id, {"late": True}))
            self.assertFalse(db.mark_failed(j_cancel.id, "late fail"))
            self.assertEqual(db.get_job(j_cancel.id).status, "cancelled")  # type: ignore[union-attr]
            self.assertIsNone(db.get_job(j_cancel.id).result)  # type: ignore[union-attr]

            j_done = db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []})
            self.assertTrue(db.mark_completed(j_done.id, {"ok": True}))
            self.assertFalse(db.mark_failed(j_done.id, "late error"))
            self.assertFalse(db.mark_cancelled(j_done.id, "late cancel"))
            self.assertEqual(db.get_job(j_done.id).status, "completed")  # type: ignore[union-attr]

            j_fail = db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []})
            self.assertTrue(db.mark_failed(j_fail.id, "boom", error_code="backend_error", error_retryable=False))
            self.assertFalse(db.mark_completed(j_fail.id, {"ok": True}))
            self.assertEqual(db.get_job(j_fail.id).status, "failed")  # type: ignore[union-attr]
        finally:
            db.close()

    def test_job_attempts_history_and_cancel_requested_recovery(self) -> None:
        db_path = os.path.join(self.tmp.name, "attempts.db")
        db = QueueDB(db_path)
        job = db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, client="recipe")
        claimed = db.dequeue_next()
        self.assertIsNotNone(claimed)
        att_id = db.record_attempt_start(
            job.id,
            1,
            model_revision="rev1",
            artifact_fingerprint="sha256:abc",
            runtime_build="13435",
        )
        db.record_attempt_end(att_id, "preempted", error_code="preempted_heavy_gpu")
        # Simulate cancel_requested set right before crash
        db._conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job.id,))
        db._conn.commit()
        db.close()

        db2 = QueueDB(db_path)
        try:
            recovered = db2.get_job(job.id)
            self.assertEqual(recovered.status, "cancelled")  # type: ignore[union-attr]
            attempts = db2.get_attempts(job.id)
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["outcome"], "preempted")
            self.assertEqual(attempts[0]["model_revision"], "rev1")
        finally:
            db2.close()

    async def test_http_submit_409_conflict(self) -> None:
        cfg = make_test_config(self.tmp.name, backend_port=1)
        proxy = LocalAIProxy(cfg)
        proxy.governor.effective_state = "paused"
        async with run_proxy_server(proxy) as base_url:
            body1 = {
                "client": "recipe-app",
                "idempotency_key": "k-http",
                "payload": {"model": "auto", "messages": [{"role": "user", "content": "1"}]},
            }
            body2 = {
                "client": "recipe-app",
                "idempotency_key": "k-http",
                "payload": {"model": "auto", "messages": [{"role": "user", "content": "2"}]},
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{base_url}/queue/submit", json=body1) as r1:
                    self.assertEqual(r1.status, 202)
                    j1 = (await r1.json())["job_id"]
                async with session.post(f"{base_url}/queue/submit", json=body1) as r2:
                    self.assertEqual(r2.status, 200)
                    d2 = await r2.json()
                    self.assertEqual(d2["job_id"], j1)
                    self.assertTrue(d2["deduplicated"])
                async with session.post(f"{base_url}/queue/submit", json=body2) as r3:
                    self.assertEqual(r3.status, 409)
                    d3 = await r3.json()
                    self.assertEqual(d3["error"]["code"], "idempotency_conflict")
                    self.assertEqual(d3["error"]["job_id"], j1)
                # Invalid request shapes return 400 rather than 500
                for bad in (
                    [],
                    {"priority": "high", "payload": {"messages": []}},
                    {"idempotency_key": "   ", "payload": {"messages": []}},
                    {"idempotency_key": 123, "payload": {"messages": []}},
                    {"model_policy": "bad", "payload": {"messages": []}},
                ):
                    async with session.post(f"{base_url}/queue/submit", json=bad) as rb:
                        self.assertEqual(rb.status, 400)

    def test_synthetic_legacy_migration_and_canonical_hash(self) -> None:
        legacy_path = os.path.join(self.tmp.name, "legacy.db")
        conn = sqlite3.connect(legacy_path)
        conn.execute(
            """
            CREATE TABLE jobs (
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
        conn.execute(
            "INSERT INTO jobs VALUES ('old-1', 1.0, 2.0, 'completed', 0, 'auto', '/v1/chat/completions', '{}', '{}', NULL, 1)"
        )
        conn.commit()
        conn.close()

        db = QueueDB(legacy_path)
        try:
            old = db.get_job("old-1")
            self.assertIsNotNone(old)
            self.assertEqual(old.client, "legacy")  # type: ignore[union-attr]
            # Key order invariance in canonical hash
            j1, c1 = db.enqueue_with_status(
                "/v1/chat/completions", {"a": 1, "b": 2}, client="c", idempotency_key="k"
            )
            j2, c2 = db.enqueue_with_status(
                "/v1/chat/completions", {"b": 2, "a": 1}, client="c", idempotency_key="k"
            )
            self.assertTrue(c1)
            self.assertFalse(c2)
            self.assertEqual(j1.id, j2.id)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
