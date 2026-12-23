# idlellm Service Spec (`D:\idlellm`)

Status: **Implemented** (T1–T8 merged; live `direct` vs. `router` GPU benchmark pending)  
Date: 18 December 2026  
Scope: Shared Windows desktop inference service (`D:\idlellm`). Recipe-app responsibilities are separated at the end.

## 1. Goals & Non-Goals

- **Goals**
  - Preserve existing public endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, `/queue/*`, `/control/*`), dashboard (`/`), tray controls, manual overrides, and existing rows in `data/queue.db`.
  - Keep desktop responsiveness and gaming as the top priority: one resident model by default, pause can interrupt both cold start and generation.
  - Make background jobs durable across hours of pause, client disconnects, lost acknowledgements, and service restarts.
  - Separate public API, durable job store, and Windows resource policy from backend process management (`direct` vs. `llama.cpp` router).
  - Keep all inference local (no metered or automatic hosted fallback).
- **Non-Goals (for this phase)**
  - Multi-model concurrent residency (`--models-max > 1`).
  - Dedicated `/v1/classify` endpoint (use constrained generation over existing endpoints).
  - Multi-user authentication/RBAC (client labels are metadata, not auth).
  - Recipe-specific logic or dependencies inside `D:\idlellm`.
  - Evaluating `llama-swap`, `Ollama`, `LocalAI`, or `LiteLLM` unless the `direct` vs. `router` trial exposes a concrete gap.

## 2. Original baseline before implementation

| Component | Current file | Verified behavior / gap |
| --- | --- | --- |
| HTTP proxy & worker | `server.py` | Binds `127.0.0.1:8080`. `POST /queue/submit` returns `202` with fresh UUID every call. `DELETE /queue/jobs/{id}` only cancels `queued` jobs (`404` otherwise). Synchronous waiters (`_job_waiters`) wake in `finally:` even after requeue on preemption (`server.py:189-193`). Active alias overwrites `payload["model"]` (`server.py:199-200`). |
| Persistent queue | `queue_db.py` | SQLite WAL (`data/queue.db`). Restores `running -> queued` on startup. Priority DESC, `created_at` ASC. No idempotency key, client/task/group metadata, attempt history table, or terminal-state write guard in `mark_completed`/`mark_failed`. |
| Resource governor | `governor.py` | Windows `GetLastInputInfo` + NVML + process blocklist. Active desktop pauses (`browsing_behavior: paused`). Idle threshold `180s`, hysteresis `15s`, empty-queue grace `120s`. Stops `llama-server.exe` *before* setting `effective_state = "paused"` (`governor.py:230-239`). Falls back between `idle` and `low` profiles if a file is missing (`governor.py:243-247`). |
| Config & models | `config.yaml`, `models/` | `idle`: `qwen3.6-35b-a3b` (`Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, 17.7 GB, GPU `ngl: all`, ctx `32768`, priority `normal`). `low`: `qwen3-4b` (`Qwen3-4B-UD-Q4_K_XL.gguf`, 2.5 GB, CPU `ngl: 0`, ctx `16384`, priority `below_normal`). Backend port `8081`. |
| Git & binary | repo root | Single initial commit (`5907fe6`). `bin\llama-server.exe` present (reported `1.2.0-dev`, build 13435, commit `0c93da0d7`). `data/queue.db` exists. |

## 3. Architecture & Agreed Decisions

### 3.1 Single Authority & Backend Adapter Seam
- One public API, one SQLite job store, and one `ResourceGovernor` own scheduling and desktop policy.
- Introduce a thin `BackendAdapter` interface with two implementations behind a config switch (`server.backend_mode: direct | router`):
  - **`direct`**: current Python subprocess launcher (baseline).
  - **`router`**: installed `llama-server.exe` in router mode with local presets, `--models-max 1`, `--no-models-autoload`, private loopback port (`8081`).
- Keep `direct` as the default rollback switch until the comparison experiment (Section 6) completes and verifies router behavior on this Windows build.

### 3.2 Durable Job Identity & State Machine
- **Idempotency**: Optional `idempotency_key`, scoped to `(client, idempotency_key)` with a transactional uniqueness constraint.
  - Matching retry (same canonical input hash) returns the original job ID and current status.
  - Conflicting retry (different input under same key) returns `409 Conflict`.
  - Deduplication records are retained at least as long as their jobs.
  - Callers omitting `idempotency_key` continue to create a fresh job (backward compatible).
- **Logical Job ID & Attempts**: One job ID spans all attempts. Record per-attempt history (`attempt_number`, `started_at`, `ended_at`, `outcome`, `error_code`, `error_message`, `model_revision`, `artifact_fingerprint`, `runtime_build`, `timings`, `token_counts`).
- **Preemption vs. Failure**: Preemption (gaming, active desktop, manual pause, shutdown) consumes **zero** failure retry budget and transitions `running -> queued` with a structured `wait_reason` (e.g., `preempted_heavy_gpu`, `active_desktop`, `manual_pause`).
- **Terminal-State Protection**: `mark_completed`, `mark_failed`, and `mark_cancelled` must include `WHERE status IN ('queued', 'running', 'cancel_requested')` (never overwrite an already-terminal state).
- **Crash Recovery**: On startup, any `running` job returns to `queued` (or `cancelled` if `cancel_requested`).

### 3.3 Cancellation Semantics (Agreed: Best-Effort Immediate)
- `DELETE /queue/jobs/{job_id}`:
  - `queued` → immediately transitions to `cancelled`.
  - `running` → marks `cancel_requested`, aborts the active backend HTTP request to free the slot promptly, and transitions to `cancelled` (late backend writes are dropped by the terminal-state guard).
  - Already terminal (`completed`, `failed`, `cancelled`) → idempotent response indicating terminal state (`409` or `200` with `cancelled: false` and current `status`; document cleanly).
  - Unknown ID → `404`.
- **Group cancellation**: `DELETE /queue/groups/{group_id}` (or query/body filter) cancels all `queued` and `running` jobs in `(client, group_id)` using the same rules.
- **Cancel during preemption**: If a job is marked `cancel_requested` while winding down or requeueing, it transitions to `cancelled` and is never dispatched again.
- **Completion race**: First terminal write committed to SQLite wins.

### 3.4 Synchronous & Streaming Compatibility
- **Queue wait vs. execution timeout**: Separate `queue_wait_timeout_seconds` (hours allowed for async jobs) from `execution_timeout_seconds`. For streams, `execution_timeout_seconds` limits how long the backend may go without sending data, not total generation time, and the queue limit stops applying once the stream is running.
- **Sync waiters (`/v1/chat/completions`, `stream: false`)**: Wake **only** on a terminal state (`completed`, `failed`, `cancelled`) or the caller's own timeout — never on intermediate requeue after preemption.
- **Streaming (`/v1/chat/completions`, `stream: true`)**: If interrupted after chunks have been emitted, send a clear terminal SSE error event (`error.code = "stream_interrupted_preempted"`) and do **not** silently retry in a way that duplicates emitted text.

### 3.4.1 Coding and background profiles

- The tray, CLI, dashboard and `POST /control/mode` accept `coding`. Auto remains the startup mode. Both modes load on demand and honor heavy-use checks. Manual `full` and `low` remain unconditional.
- Auto uses `models.idle` after the configured idle threshold and hysteresis. Coding overlays `models.idle.coding` on the same model while permitting active desktop input. The two profiles share the alias `muse-glimmer-1.5` and artifact identity. The direct backend reloads on a profile change. The router rebuilds its preset. The CPU profile stays `qwen3-4b`.
- `GET /capabilities` reports the primary model's `ctx_size` (8192) and selected `coding_ctx_size` (131072 by default). The status endpoint returns `override: coding` even when `effective_state` is `paused` between requests. When loaded, the effective state and active profile are both `coding`.
- `POST /control/mode` accepts an optional `coding_context` with `override: coding`. Allowed keys are `32k`, `64k`, `128k`, `128k-q8`, `256k-fp16`, `256k-q8` and `512k`. Both KV caches use FP16 for `32k`, `64k` and `128k`, the named precision for suffixed keys, and Q8_0 at 512K. The startup default is `128k-q8`. Omitting the field preserves the selection until the next restart. Invalid combinations return HTTP 400 without changing the mode.
- `GET /control/status` distinguishes the selected `coding_context` from `active_coding_context` (null while unloaded). A preset change takes effect between jobs. Discard a stale cold start and release the previous backend before loading a new preset. Keep the GPU free until work arrives.
- `models.idle.draft` names a draft model for speculative decoding, applied to every profile of the primary model by both backends. It is skipped when the context exceeds `draft.max_ctx_size`, or with a warning when the file is missing. It never changes the model alias, revision or fingerprint.
- Coding prioritizes live Chat Completions waiters, then asynchronous jobs. Each group preserves descending priority and FIFO. The next eligible job uses the selected profile. Safety pauses still preempt a running request.
- Empty-queue grace is 30 seconds in Auto and 900 seconds in Coding. Jobs pinned to the CPU model do not hold the GPU open. Both modes check GPU use before loading, external VRAM where reported, free VRAM and the process blocklist. The default minimum free VRAM is 1536 MiB.

### 3.5 Model Selection, Pinning & Monthly Swaps
- Three `model_policy.mode` values:
  - `auto`: any permitted profile (preserves legacy behavior).
  - `default`: configured primary model (`idle` profile).
  - `exact`: caller-pinned model alias/revision.
- **Agreed pinning rule**: For `default` jobs, resolve and pin the primary model revision at submission time. If that model file disappears after a monthly swap, fail the job explicitly with an actionable error (`model_revision_missing`) requiring explicit resubmission — **never** silently fall back to another model.
- `exact` requests never fall back to another model and return an actionable error for unknown/removed models.
- Jobs waiting on a temporarily unavailable profile stay queued while other eligible jobs can proceed (recheck eligibility before every dispatch).
- Client requests never override gaming, desktop pause, manual pause, or resource limits.
- **Provenance**: Record resolved model alias/revision, artifact fingerprint (cached outside the request path, e.g., size + mtime + SHA-256 cached in DB/manifest), runtime build string, relevant sampling/execution settings, timings, and token counts when available. `model_profile` is the profile that ran the job (`idle`, `coding` or `low`), and `image_input` says whether that profile was launched with a vision projector. Both are null if the profile is unknown. Jobs completed before `image_input` was added lack it, and their `model_profile` says `idle` even when Coding ran them.

### 3.6 Capabilities & Classification
- Add `GET /capabilities` reporting configured models/profiles even while unloaded: alias, revision, artifact fingerprint (if cached), `ctx_size`, supported operations (`structured_generation`, `classification_via_constrained_generation`), native decision inference availability (`false` unless configured), and current `backend_mode`.
- Each model lists `image_input_profiles`, the profiles that can read images. It is derived from the launch settings and requires the `--mmproj` file to exist. Muse reads images only in `coding`, so its list is `["coding"]`. The profile can change before a queued job runs, so clients must check `provenance.image_input` on the finished job before trusting an answer about an image.
- Keep classification implemented via constrained generation (JSON schema / grammar) on existing `/queue/submit` and `/v1/chat/completions` endpoints.

### 3.7 Connectivity & Admin Isolation (Agreed: Single Port + Optional Token)
- Keep binding to `127.0.0.1:8080` for backward compatibility.
- Verify WSL access (mirrored localhost networking vs. host IP).
- Gate administrative endpoints (`/control/*`) behind an optional local admin token (file path in `config.yaml`, sent via header `X-Admin-Token` or `Authorization: Bearer ...`). When unset, preserve existing local desktop behavior; when set, `/control/*` rejects unauthorized callers with `401`.
- Keep `llama-server` backend (`8081`) bound strictly to `127.0.0.1` and never exposed to WSL/LAN.

## 4. Client Contract

### 4.1 Extended `POST /queue/submit`
Backward-compatible with existing `{ "payload": ..., "priority": 0 }` and raw body forms.

```json
{
  "client": "recipe",
  "task": "verify_ingredients",
  "group_id": "import-42",
  "idempotency_key": "import-42:revision-3:verify:v1",
  "priority": 0,
  "model_policy": { "mode": "default" },
  "payload": {
    "stream": false,
    "messages": [{ "role": "user", "content": "Example bounded classification task" }]
  }
}
```

### 4.2 Job Representation (`GET /queue/jobs/{job_id}`)
Includes: `id`, `client`, `task`, `group_id`, `idempotency_key`, `priority`, `status`, `wait_reason`, `model_policy`, `resolved_model`, `model_revision`, `attempts` (count), `attempt_history`, `created_at`, `updated_at`, `started_at`, `finished_at`, `error` (`code`, `message`, `retryable`), `result`, `provenance`.

### 4.3 Minimal Python Client (`clients/python/`)
- Zero external runtime dependencies (Python stdlib `urllib`/`json`/`time` only).
- `pyproject.toml` installable via `pip install -e D:\idlellm\clients\python`.
- No recipe-specific dependencies.
- Methods: `submit()`, `get_job()`, `cancel_job()`, `cancel_group()`, `capabilities()`, `wait_for_job()` (polling with backoff, transient poll failures never resubmit).
- Returns/exposes `job_id` immediately on submit.

## 5. Direct vs. Router: Expected Code Impact

| Area | `direct` (baseline) | `router` (`llama.cpp`) |
| --- | --- | --- |
| Process spawn / args / health loop | Kept in Python (`governor.py`) | Largely delegated to `llama-server --models-preset` with `--models-max 1 --no-models-autoload` |
| VRAM release on game start | `terminate()` / `kill()` directly on model PID | Explicit unload API + process exit/wait verification (must test on build 13435) |
| Windows process priority (`below_normal` for CPU `low`) | Set via `creationflags` on spawn | Must verify whether router applies per-preset priority or requires governor adjustment via `psutil` |
| Custom code removed | None | Subprocess arg builder, health polling loop, manual restart logic for model switches |
| Custom code kept | Desktop policy, SQLite queue, idempotency, provenance, API, dashboard, tray | Same — only `BackendAdapter` changes |

## 6. Comparison Experiment Plan

Run using a **separate test DB, test ports, and fake backend first**; leave production `data/queue.db` and overrides untouched. Real runs use identical GGUF files, prompts, context, GPU layers, KV cache, and thread counts.

1. **Fake backend harness**: Reproduce (a) sync waiter waking on requeue, (b) pause-state published after shutdown starts, (c) duplicate submission on retry, (d) restart between submit/run/complete, (e) cancel during wind-down.
2. **Router smoke test (build 13435)**: Start with local presets, `--models-max 1`, `--no-models-autoload`. Verify explicit load/unload, wait-for-exit, and that ordinary `/v1/chat/completions` cannot auto-load while paused.
3. **Interruption benchmark (`direct` vs. `router`)**: Simulate game start during cold load and during active generation. Measure:
   - Time to release VRAM back to pre-load baseline.
   - Desktop responsiveness.
   - Orphan processes (must be 0).
   - Lost jobs / duplicated results (must be 0).
   - Resume latency after cooldown.
   - Low CPU profile process priority and empty-queue unload.
4. **Decision gate**: Adopt `router` as default if it removes meaningful lifecycle code, preserves resource policy, and matches or beats `direct` on interruption/reliability. Keep `direct` otherwise. Keep the config switch either way during migration.

## 7. Reversible Migration Strategy

- All SQLite schema changes are **additive** (`ALTER TABLE ... ADD COLUMN` with defaults + new `job_attempts` table + `idempotency_keys` / unique partial index).
- Test migrations on a **copy** of `data/queue.db` before touching production.
- Preserve a config flag (`server.backend_mode: direct`) to roll back backend lifecycle immediately without DB rollback.

## 8. What the Recipe App Owns (Out of Scope Here)

- Non-inference parsing/extraction runs without waiting for AI.
- Persists import revision, task key, and returned `job_id`; polls from backend after browser close/restart; reconciles late suggestions against submitted revision without overwriting manual edits.
- Uses `default` for normal imports and `exact` for controlled monthly-upgrade evaluations (advisory, excluded from approved recipes/learning).
- Enforces loose outlier limits on input size, generated tasks, repeated failures, and active compute (excluding queue delay).
- Owns source snapshots, reviewed results, corrections, and eval data; the AI queue is not the sole archive. Excludes secrets from stored requests.

## 9. Remaining Open Items (Verify During Implementation/Experiment)

- WSL networking mode: confirmed mirrored on 23 December 2026; `127.0.0.1:8080` is reachable from WSL. Still open: whether backend port `8081` is also reachable while a model is loaded (see `clients/python/README.md`).
- Confirm `llama-server` build `13435` router flags, unload wait-for-exit semantics, and Windows process priority behavior in the smoke test.
- Decide exact retention/pruning window for completed jobs and idempotency keys (current default: retain indefinitely). On 23 December 2026, 380 jobs took about 246 MB, nearly all of it stored request payloads.
