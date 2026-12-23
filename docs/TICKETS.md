# Implementation Tickets (`D:\idlellm`)

Status: **T1–T8 merged**. Remaining: the live GPU benchmark in T3 (see [BACKEND_COMPARISON.md](BACKEND_COMPARISON.md)).  
Companion spec: [SPEC.md](SPEC.md)

## Dependency Order Overview

```mermaid
flowchart TD
  T1["T1: Test harness & baseline bugs"] --> T2["T2: BackendAdapter seam (direct)"]
  T1 --> T4["T4: Queue schema migration & idempotency"]
  T2 --> T3["T3: Router adapter & comparison experiment"]
  T4 --> T5["T5: State machine, preemption & cancel"]
  T5 --> T6["T6: Model policy, pinning & provenance"]
  T6 --> T7["T7: Capabilities & admin token"]
  T7 --> T8["T8: Minimal Python client & WSL verification"]
```

---

## T1 — Test Harness & Baseline Bug Reproduction
- **Depends on:** None
- **Scope:**
  - Add pytest/unittest suite using a temporary SQLite DB, ephemeral ports, and a configurable fake HTTP backend (supports configurable latency, cold-load delay, mid-stream drop, HTTP error).
  - Reproduce current known issues against the baseline code:
    - Sync waiter waking early after preemption requeue (`server.py:189-193`).
    - Backend shutdown starting before `effective_state = "paused"` is published (`governor.py:230-239`).
    - Duplicate job creation on retried `POST /queue/submit`.
    - `DELETE /queue/jobs/{id}` failing on running jobs.
    - Active alias silently overwriting requested model (`server.py:199-200`).
    - Restart recovery of `running` jobs back to `queued`.
- **Acceptance tests:**
  - All tests run isolated from `D:\idlellm\data\queue.db` and port `8080`/`8081`.
  - Baseline reproduction tests clearly document current vs. target behavior.

## T2 — Extract `BackendAdapter` Seam (`direct` Implementation)
- **Depends on:** T1
- **Scope:**
  - Define minimal `BackendAdapter` interface (`ensure_loaded(profile)`, `unload()`, `is_loaded()`, `active_info()`, `abort_hint()`).
  - Move current subprocess launch/health/terminate logic out of `governor.py` into `DirectBackendAdapter`.
  - Add `server.backend_mode: direct` to `config.yaml` (preserving existing config keys as defaults).
  - Publish `paused` intent state *before* stopping the backend so in-flight handlers classify interruption as preemption deterministically.
- **Acceptance tests:**
  - Existing behavior (auto/paused/low/full, tray, dashboard, CLI) works identically with `backend_mode: direct`.
  - Fake backend test verifies `effective_state == "paused"` is visible before shutdown completes.

## T3 — `RouterBackendAdapter` Trial & Comparison Experiment
- **Depends on:** T2
- **Scope:**
  - Implement `RouterBackendAdapter` targeting installed `llama-server.exe` (build 13435) with local preset generation, `--models-max 1`, `--no-models-autoload`, and private `127.0.0.1:8081`.
  - Run the Section 6 experiment from `SPEC.md` comparing `direct` vs. `router` on identical models/settings.
  - Verify Windows process priority (`below_normal` for CPU `low`), explicit unload wait-for-exit, no auto-load while paused, VRAM release timing during cold load and generation, orphan process count, and resume latency.
  - Record findings in `docs/BACKEND_COMPARISON.md` and recommend default `backend_mode`.
- **Acceptance tests:**
  - Report includes measured numbers for cold-load interrupt, generation interrupt, VRAM return-to-baseline time, orphan count (0), lost/duplicate jobs (0), and resume latency.
  - Switching `server.backend_mode` between `direct` and `router` works without schema changes.

## T4 — Additive SQLite Schema Migration & Idempotency
- **Depends on:** T1
- **Scope:**
  - Add additive migrations to `queue_db.py`: columns for `client`, `task`, `group_id`, `idempotency_key`, `request_hash`, `model_policy_json`, `resolved_model`, `model_revision`, `wait_reason`, `started_at`, `finished_at`, `error_code`, `error_retryable`, `cancel_requested`, `provenance_json`.
  - Add `job_attempts` table for per-attempt history.
  - Enforce transactional uniqueness on `(client, idempotency_key)` when `idempotency_key` is non-null.
  - Protect `mark_completed`, `mark_failed`, `mark_cancelled` against overwriting terminal states.
- **Acceptance tests:**
  - Migration tested on a **copy** of existing `D:\idlellm\data\queue.db`; all existing rows load cleanly.
  - Same `(client, idempotency_key)` + same payload returns original `job_id` (no duplicate row).
  - Same `(client, idempotency_key)` + changed payload returns `409 Conflict`.
  - Submitting without `idempotency_key` still creates a new job.
  - Late write after terminal state does not mutate the job.

## T5 — Worker State Machine, Preemption, Cancellation & Waiter Fixes
- **Depends on:** T4
- **Scope:**
  - Distinguish preemption from backend failure: preemption consumes zero retry budget and sets structured `wait_reason`.
  - Separate `queue_wait_timeout_seconds` from `execution_timeout_seconds`.
  - Wake synchronous waiters only on terminal outcomes or caller timeout (never on requeue).
  - On streaming interruption after bytes emitted, send terminal SSE error event and do not retry.
  - Implement best-effort immediate cancel on `DELETE /queue/jobs/{id}` for `queued` and `running` jobs (mark `cancel_requested`, abort in-flight HTTP request, guard terminal write).
  - Add group cancellation `DELETE /queue/groups/{group_id}` scoped to `client`.
  - Handle cancel-during-preemption and startup recovery of `cancel_requested`.
- **Acceptance tests:**
  - Preempting a job 5 times in a row leaves failure retry budget untouched and finishes with 1 terminal result.
  - Sync caller stays waiting across preemption and receives the eventual completed result.
  - Streaming caller receives terminal error event after mid-stream preemption with no duplicated text.
  - Running cancel aborts in-flight fake backend request and never overwrites `cancelled` with a late completion.
  - Group cancel stops all queued and running jobs for that group only.

## T6 — Model Policy (`auto` / `default` / `exact`), Pinning & Provenance
- **Depends on:** T5
- **Scope:**
  - Implement `model_policy` resolution (`auto`, `default`, `exact`).
  - Pin resolved primary (`idle` profile) revision at submission for `default`. Fail with `model_revision_missing` if the model file disappears after a monthly swap (never silently substitute).
  - Never silently fall back for `exact`; return actionable errors for unknown/removed models.
  - Recheck eligibility before every dispatch so jobs waiting on an unavailable profile do not head-of-line block eligible jobs.
  - Cache model artifact fingerprints (size/mtime/SHA-256) outside the request path.
  - Record provenance (model, fingerprint, runtime build, sampling/execution settings, timings, token counts) on job/attempt.
- **Acceptance tests:**
  - Swapping configured primary while a `default` job is queued keeps the job pinned; removing the old file fails it explicitly with `model_revision_missing`.
  - `exact` request for missing/unknown model returns actionable error and never runs on another model.
  - Unloaded/paused submission still resolves and pins the revision cleanly.
  - Provenance fields are populated on completed jobs.

## T7 — `GET /capabilities` & Optional Local Admin Token
- **Depends on:** T6
- **Scope:**
  - Add `GET /capabilities` returning configured profiles/models while unloaded: alias, revision, cached fingerprint, `ctx_size`, supported operations (`structured_generation`, `classification_via_constrained_generation`), native decision inference availability (`false`), and `backend_mode`.
  - Add optional local admin token configuration for `/control/*` (`X-Admin-Token` or `Authorization: Bearer ...`). Preserve default no-token behavior when unconfigured.
  - Keep dashboard (`/`) and tray working with the configured mode.
- **Acceptance tests:**
  - `GET /capabilities` responds with accurate metadata while paused and unloaded.
  - With admin token configured, `/control/mode` rejects missing/wrong token with `401` and accepts valid token.
  - Without admin token configured, existing dashboard and CLI work unchanged.

## T8 — Minimal Zero-Dependency Python Client & WSL Verification
- **Depends on:** T7
- **Scope:**
  - Create installable stdlib-only package at `D:\idlellm\clients\python\` (`pyproject.toml`, no recipe dependencies).
  - Implement `submit`, `get_job`, `cancel_job`, `cancel_group`, `capabilities`, and `wait_for_job` (backoff polling; transient poll errors never resubmit).
  - Verify connectivity from WSL to Windows `127.0.0.1:8080` and confirm `8081` remains unreachable from WSL/external callers.
  - Document client API, errors, compatibility, and cancellation behavior in `clients/python/README.md`.
- **Acceptance tests:**
  - Client installs cleanly in a fresh venv with zero third-party deps.
  - Integration demo: submit while paused, simulate poll drop + service restart, verify single job ID completes after unpause with expected provenance.
  - WSL check recorded in docs.
