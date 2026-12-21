# idlellm

Resource-aware OpenAI-compatible proxy (`http://127.0.0.1:8080/v1`) backed by `llama-server.exe` (`llama.cpp` CUDA) and a persistent SQLite queue.

## Modes

Choose a mode in the tray, on the dashboard or with `cli.py`. A fresh start selects Auto.

| Mode | Model | Context | When it runs | Unload |
| --- | --- | --- | --- | --- |
| Auto | Muse Glimmer 1.5 30B, low reasoning | 8,192 | After 180 seconds without input and 15 seconds of hysteresis | 30 seconds after work ends or on desktop activity |
| Coding | Muse Glimmer 1.5 30B, high reasoning | 32,768 | On demand, even while typing | 120 seconds after work ends |
| Force Full | Muse with Auto settings | 8,192 | Immediately | Manual |
| Force Low | Qwen3 4B, CPU | 16,384 | Immediately | Manual |
| Pause | None | — | Holds requests in SQLite | Immediately |

Auto and Coding both respect the process blocklist, GPU pressure and cooldown. Force Full and Force Low bypass these checks and the unload timers. Use Pause before gaming if automatic detection misses a game. In Auto, `browsing_behavior: low` enables CPU service during desktop activity.

### Using Muse from another project

Choose **Coding** and set your OpenAI Chat Completions client's base URL to `http://127.0.0.1:8080/v1` and model to `muse-glimmer-1.5`. Use `/v1/chat/completions` with optional streaming and tools. Coding prioritizes live chat over pending `/queue/submit` jobs. Running requests can finish before the profile changes. Priority and FIFO still apply within each group. Return to **Auto** for background work.

Both profiles use the same text GGUF, alias and revision. Only one model runs at a time. Changing context requires a reload. The configuration leaves the optional vision projector and DFlash draft model unloaded. A request pinned to the former Qwen 35B alias needs resubmission with a configured alias.

### Larger coding contexts

Set `models.idle.coding.ctx_size` in `config.yaml` and restart the proxy. Leave `models.idle.ctx_size` alone to keep background jobs at 8K. The context budget includes the prompt, tool definitions, history, reasoning and generated output.

| Context | `ctx_size` | FP16 cache | Q8_0 cache |
| --- | ---: | ---: | ---: |
| 64K | 65536 | 15.3 GiB | 14.9 GiB |
| 128K | 131072 | 16.2 GiB | 15.4 GiB |
| 256K | 262144 | 17.9 GiB | 16.4 GiB |
| 512K | 524288 | 21.2 GiB | 18.5 GiB |

These are total GPU estimates from `llama-fit-params` build 13435 for the Muse Q4_K text model, one slot, full offload and Flash Attention. Allow extra space for the desktop, runtime overhead and the governor's 2 GiB minimum. On a 24 GiB card, try 128K FP16 first. For Q8_0, set both `cache_type_k` and `cache_type_v` under `models.idle.coding` to `q8_0`. Treat 512K as experimental. The estimates do not validate inference speed, output quality or stability at long context.

## Quick Commands

Start (tray icon + proxy + dashboard):
```bat
D:\idlellm\start.bat
```

The server environment needs `aiohttp`, `psutil`, `PyYAML`, `nvidia-ml-py`, `pystray` and `Pillow`. Keep the Python client environment separate. Place [Muse's text GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) and the Qwen3 4B GGUF at the paths in `config.yaml`.

Open live dashboard: `http://127.0.0.1:8080/`

CLI overrides:
```powershell
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py status
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py coding
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py pause
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py full
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py low
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py auto
D:\idlellm\.venv\Scripts\python.exe D:\idlellm\cli.py queue
```

## Endpoints for Local Apps

* **OpenAI-compatible:** `POST http://127.0.0.1:8080/v1/chat/completions` (holds connection open while paused/queued; supports `tools` and `stream: true/false`)
* **Async Queue Submit:** `POST http://127.0.0.1:8080/queue/submit` (returns `202` with `job_id` immediately)
* **Async Job Status/Result:** `GET http://127.0.0.1:8080/queue/jobs/<job_id>`
* **Cancel Queued Job:** `DELETE http://127.0.0.1:8080/queue/jobs/<job_id>`
