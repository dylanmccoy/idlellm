# Local AI Queue & Resource Governor (`D:\local-ai`)

Resource-aware OpenAI-compatible proxy (`http://127.0.0.1:8080/v1`) backed by `llama-server.exe` (`llama.cpp` CUDA) and a persistent SQLite queue.

## Modes (`AUTO` by default)

* **Idle (`full`)** — After 180s with no mouse/keyboard input and no heavy GPU apps, loads `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` onto the RTX 3090 (Flash Attention + Q8_0 KV cache + `--load-mode none`) and drains queued jobs sequentially. Keeps the model warm for 120s (`queue_empty_unload_grace_seconds`) after the queue empties so multi-turn agent tool loops don't reload, then unloads VRAM.
* **Browsing (`paused` by default)** — Pauses and holds incoming requests in `D:\local-ai\data\queue.db` while you're active at the desktop. Set `governor.browsing_behavior: low` in `config.yaml` if you instead want `Qwen3-4B` running CPU-only on 4 threads at `BelowNormal` priority while browsing.
* **Gaming / Heavy Use (`paused`)** — Automatically triggers if non-AI processes use >= 25% GPU compute or >= 4500 MB VRAM (or match `process_blocklist`). Immediately stops `llama-server.exe` to free 100% of VRAM and requeues any interrupted job.

## Quick Commands

Start (tray icon + proxy + dashboard):
```bat
D:\local-ai\start.bat
```

### Downloading `Qwen3-30B-A3B` (if not downloaded yet)
`Qwen3-4B-UD-Q4_K_XL.gguf` is already installed (and `governor.py` automatically falls back to it if the 30B model isn't present yet). To download `Qwen3-30B-A3B-UD-Q4_K_XL.gguf` without unauthenticated Hugging Face rate-limiting (~230 KB/s):
```powershell
$env:HF_TOKEN = "hf_your_token_here"
D:\local-ai\.venv\Scripts\hf.exe download unsloth/Qwen3-30B-A3B-GGUF Qwen3-30B-A3B-UD-Q4_K_XL.gguf --local-dir D:\local-ai\models
```

Open live dashboard: `http://127.0.0.1:8080/`

CLI overrides:
```powershell
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py status
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py pause
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py full
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py low
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py auto
D:\local-ai\.venv\Scripts\python.exe D:\local-ai\cli.py queue
```

## Endpoints for Local Apps

* **OpenAI-compatible:** `POST http://127.0.0.1:8080/v1/chat/completions` (holds connection open while paused/queued; supports `tools` and `stream: true/false`)
* **Async Queue Submit:** `POST http://127.0.0.1:8080/queue/submit` (returns `202` with `job_id` immediately)
* **Async Job Status/Result:** `GET http://127.0.0.1:8080/queue/jobs/<job_id>`
* **Cancel Queued Job:** `DELETE http://127.0.0.1:8080/queue/jobs/<job_id>`
