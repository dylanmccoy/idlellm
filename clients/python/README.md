# `idlellm-client`

Minimal, zero-dependency (stdlib-only) Python client for the local `idlellm` service.

## Install

```bash
pip install ./clients/python
```

No third-party runtime dependencies are required (`dependencies = []`, Python `>=3.10`).

## Usage

```python
from idlellm_client import IdleLLMClient

client = IdleLLMClient("http://127.0.0.1:8080", client="my-app")

# Check configured models/capabilities (works even while paused/unloaded)
caps = client.capabilities()

# Submit a durable, idempotent job pinned to the configured primary model
sub = client.submit(
    {"messages": [{"role": "user", "content": "Hello"}]},
    idempotency_key="req-001",
    group_id="batch-1",
    model_policy={"mode": "default"},
)
job_id = sub["job_id"]

# Poll with exponential backoff; transient poll errors never resubmit
job = client.wait_for_job(job_id, poll_interval=0.5, max_interval=5.0)
print(job["status"], job["provenance"], job["result"])
```

## API

- `capabilities() -> dict`: Calls `GET /capabilities` (available while unloaded). Each model's `image_input_profiles` lists the profiles that can read images. Check `job["provenance"]["image_input"]` on the finished job to see whether the profile that ran it could.
- `submit(payload, *, priority=0, client=None, task=None, group_id=None, idempotency_key=None, model_policy=None) -> dict`: Calls `POST /queue/submit`. Same `(client, idempotency_key)` and canonical payload returns the existing `job_id` (`deduplicated: True`). Changed payload raises `IdempotencyConflictError` (HTTP `409`).
- `get_job(job_id) -> dict`: Calls `GET /queue/jobs/{job_id}`.
- `cancel_job(job_id) -> dict`: Calls `DELETE /queue/jobs/{job_id}` (best-effort immediate cancel for `queued` and `running` jobs; idempotent on already-terminal jobs).
- `cancel_group(group_id, *, client=None) -> dict`: Calls `DELETE /queue/groups/{group_id}?client=...` to cancel all queued and running jobs in that `(client, group_id)`.
- `wait_for_job(job_id, *, poll_interval=0.5, max_interval=5.0, timeout=None) -> dict`: Retries transient transport and `502`/`503`/`504` poll errors with exponential backoff without ever resubmitting the job.

## Errors

- `IdleLLMError`: Base error for API/transport failures.
- `IdempotencyConflictError`: HTTP `409` (`idempotency_conflict`).
- `ModelPolicyError`: HTTP `400`/`404`/`422` for invalid or missing `model_policy` / `model_revision_missing`.
- `JobNotFoundError`: HTTP `404` on job lookup/cancel.
- `UnauthorizedError`: HTTP `401` when `server.admin_token_file` is configured and token is missing/invalid.
- `PollTimeoutError`: `wait_for_job` exceeded caller `timeout`.

## WSL Connectivity (checked 2026-12-23)

- WSL2 (`Ubuntu`) runs with `networkingMode=mirrored`, and `http://127.0.0.1:8080/health` returns `200` from inside it.
- In WSL's default NAT mode the same request is refused. To enable mirrored mode, set `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.
- Mirrored mode shares the Windows loopback interface, so backend port `8081` is probably reachable from WSL too while a model is loaded. This has not been tested. Always use `8080`: calls to `8081` bypass the queue. Keep `8081` bound strictly to `127.0.0.1`.
