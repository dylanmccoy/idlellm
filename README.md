# idlellm

Resource-aware OpenAI-compatible proxy (`http://127.0.0.1:8080/v1`) backed by `llama-server.exe` (`llama.cpp` CUDA) and a persistent SQLite queue.

## Modes

Choose a mode in the tray, on the dashboard or with `cli.py`. A fresh start selects Auto.

| Mode | Model | Context | When it runs | Unload |
| --- | --- | --- | --- | --- |
| Auto | Muse Glimmer 1.5 30B, low reasoning | 8,192 | After 180 seconds without input and 15 seconds of hysteresis | 30 seconds after work ends or on desktop activity |
| Coding | Muse Glimmer 1.5 30B, high reasoning | 128K Q8 by default | On demand, even while typing | 15 minutes after work ends |
| Force Full | Muse with Auto settings | 8,192 | Immediately | Manual |
| Force Low | Qwen3 4B, CPU | 16,384 | Immediately | Manual |
| Pause | None | — | Holds requests in SQLite | Immediately |

Auto starts paused. It waits for 180 seconds without keyboard or mouse input, then another 15 seconds before allowing GPU work. It only loads Muse for eligible requests. The resulting state is called `full` even though Auto still controls unloading. With the default `browsing_behavior: paused`, desktop activity pauses work. Setting it to `low` permits Qwen on CPU while browsing. Auto never selects Coding based on the prompt.

Auto and Coding pause for a blocklisted app immediately, or after two consecutive heavy GPU samples. The thresholds are at least 25% GPU utilization before loading, at least 5,000 MiB of external VRAM, or less than 1,536 MiB free. A busy first sample delays launch. The governor waits 20 seconds after heavy activity clears. Force Full and Force Low bypass these checks and the unload timers. Use Pause before gaming if automatic detection misses a game.

### Using Muse from another project

Choose **Coding** and set your OpenAI Chat Completions client's base URL to `http://127.0.0.1:8080/v1` and model to `muse-glimmer-1.5`. Use `/v1/chat/completions` with optional streaming and tools. Coding prioritizes live chat over pending `/queue/submit` jobs. Running requests can finish before the profile changes. Priority and FIFO still apply within each group. Return to **Auto** for background work.

Both profiles use the same text GGUF, alias and revision. Only one model runs at a time. Changing context requires a reload. Coding also loads the vision projector on the CPU for image input. Auto cannot read images. `GET /capabilities` lists the profiles that can (`image_input_profiles`), and each completed job records whether the one that ran it could (`provenance.image_input`).

Both profiles use the DFlash draft model for speculative decoding (`models.idle.draft` in `config.yaml`). It takes about 1.9 GiB of extra VRAM. Contexts above `max_ctx_size` (128K) run without it, because the pair would leave too little VRAM for a typical desktop. If the draft file is missing, the model runs without it and logs a warning. On an RTX 3090 at 128K Q8 it raised generation from about 37 to 60–105 tokens/s on short prompts and from 30 to 73–89 at a 51K-token context. Remove the `draft` block and restart to turn it off.

A request pinned to the former Qwen 35B alias needs resubmission with a configured alias.

### Selecting the coding context

Select **Coding context** in the tray, or run a command below from the project directory. Either action enables Coding. Plain `cli.py coding` reuses the last selection. Restarting the proxy restores Auto and the configured Coding default of **128K Q8**. Auto keeps its own 8K FP16 settings.

| Tray preset | CLI | Estimated GPU memory |
| --- | --- | ---: |
| 32K FP16 | `.\.venv\Scripts\python.exe cli.py coding 32k` | 14.9 GiB |
| 64K FP16 | `.\.venv\Scripts\python.exe cli.py coding 64k` | 15.3 GiB |
| 128K FP16 | `.\.venv\Scripts\python.exe cli.py coding 128k` | 16.2 GiB |
| 128K Q8 | `.\.venv\Scripts\python.exe cli.py coding 128k-q8` | 15.4 GiB, or 17.2 GiB with DFlash |
| 256K FP16 | `.\.venv\Scripts\python.exe cli.py coding 256k-fp16` | 17.9 GiB |
| 256K Q8 | `.\.venv\Scripts\python.exe cli.py coding 256k-q8` | 16.4 GiB |
| 512K Q8 | `.\.venv\Scripts\python.exe cli.py coding 512k` | 18.5 GiB |

Changing the preset lets a running request finish, releases the old context, then loads the new one when needed. Check `cli.py status` for the selected `coding_context` and the loaded `active_coding_context`. Both K and V caches use the listed precision. The context includes the prompt, tools, history, reasoning and output.

Except for 128K Q8, which was measured on build 13581, these are GPU estimates without DFlash from `llama-fit-params` build 13435 for the Muse Q4_K text model, one slot, full offload and Flash Attention. Allow extra space for the desktop, runtime overhead and the governor's 1.5 GiB minimum. Treat 512K as experimental on a 24 GiB card.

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
* **Cancel Queued or Running Job:** `DELETE http://127.0.0.1:8080/queue/jobs/<job_id>`
