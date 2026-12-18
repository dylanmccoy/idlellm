# Backend Comparison: `direct` vs. `router`

Status: **Adapter & fake-backend tests complete; live GPU benchmark deferred (desktop active)**  
Companion spec: [SPEC.md](file:///d:/idlellm/docs/SPEC.md) (Section 6)

## Environment Verified (Read-Only)
- `llama-server.exe`: present at `D:\idlellm\bin\llama-server.exe` (build 13435).
- Confirmed router flags via `llama-server.exe --help`:
  - `--models-preset PATH`
  - `--models-max N`
  - `--models-autoload, --no-models-autoload`
- Desktop idle check at run time: `idle_s = 36.5s` (`< 180s` idle threshold).
- **No live GPU load was forced**, per desktop/gaming priority policy.

## Code & Fake-Backend Verification
- `RouterBackendAdapter` implemented behind `server.backend_mode: router` in `backend_adapter.py`.
- Generates local INI preset file (`router-models.ini`) with `--models-max 1` and `--no-models-autoload` bound strictly to `127.0.0.1:8081`.
- Calls `/models/unload` on switch/unload and terminates the router subprocess on `unload()` to guarantee wait-for-exit VRAM release.
- Applies Windows process priority (`normal` for `idle`, `below_normal` for `low`) via `psutil` since router spawns a shared process.
- Switching `server.backend_mode` between `direct` and `router` requires no SQLite schema changes.
- Unit tests in `tests/test_router_adapter.py` pass against the fake HTTP backend.

## Live GPU Benchmark (Pending Idle Window)

| Metric | `direct` | `router` | Status |
| --- | --- | --- | --- |
| Cold-load interrupt -> VRAM baseline (s) | TBD | TBD | Pending idle GPU window |
| Generation interrupt -> VRAM baseline (s) | TBD | TBD | Pending idle GPU window |
| Orphan process count | TBD (target: 0) | TBD (target: 0) | Pending idle GPU window |
| Lost / duplicate jobs | 0 (fake backend) | 0 (fake backend) | Live run pending |
| Resume latency after cooldown (s) | TBD | TBD | Pending idle GPU window |
| No auto-load while paused | N/A (process stopped) | TBD (`--no-models-autoload`) | Pending idle GPU window |
| Low profile `below_normal` priority | Verified on spawn (`creationflags`) | Verified via mocked `psutil` | Live check pending |

## Recommended Default
**Keep `server.backend_mode: direct` as default** until the live idle-GPU comparison benchmark completes and confirms `router` matches or beats `direct` on VRAM release timing, orphan count (`0`), and resume latency.

## Rollback
To switch or roll back immediately with no database changes, set `server.backend_mode: direct` in `config.yaml` and restart the service.
