# Agent Rules (`idlellm`)

## Branches, PRs & CI
- Open **one branch and one PR per ticket** (keep multi-ticket work split into sequential PRs).
- Wait for GitHub Actions CI checks (`tests` on `windows-latest`, `client-package` on `ubuntu-latest`) to pass before merging a PR.
- Keep `main` linear and reversible; merge with merge commits or clean per-PR history rather than force-pushing shared branches.

## Verification
- Run the isolated test suite before opening or updating a PR:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- Keep `clients/python/` strictly stdlib-only (`dependencies = []`). Verify fresh-venv installs remain free of third-party runtime packages.

## Data Safety & Local Service
- Always test SQLite schema migrations on a **temporary copy** of `data/queue.db` or a synthetic temp DB; leave production `data/queue.db` untouched.
- Leave any running server on ports `8080`/`8081` untouched unless the user explicitly asks to stop or restart it.
- Keep `server.backend_mode: direct` as the rollback default, keep backend port `8081` bound strictly to `127.0.0.1`, and respect desktop/gaming priority during live GPU runs.

## Docs
- Architecture and contracts live in `docs/SPEC.md` and `docs/TICKETS.md`.
- Direct vs. router benchmark status lives in `docs/BACKEND_COMPARISON.md`.
- Client API and WSL networking notes live in `clients/python/README.md`.
