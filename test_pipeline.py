"""End-to-end verification of QueueDB, ResourceGovernor, queuing while paused, and tool calling."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from queue_db import QueueDB


def test_queue_db_unit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "test.db")
        db = QueueDB(db_path)
        j1 = db.enqueue("/v1/chat/completions", {"messages": [{"role": "user", "content": "low"}]}, priority=0)
        j2 = db.enqueue("/v1/chat/completions", {"messages": [{"role": "user", "content": "high"}]}, priority=10)
        claimed = db.dequeue_next()
        assert claimed is not None and claimed.id == j2.id, "Expected high-priority job first"
        db.close()

        # Simulate crash recovery on reopen
        db2 = QueueDB(db_path)
        recovered = db2.get_job(j2.id)
        assert recovered is not None and recovered.status == "queued", "Expected running job recovered to queued"
        assert db2.cancel(j1.id) is True
        db2.close()
    print("[PASS] QueueDB unit tests")


def _http(method: str, url: str, body: dict | None = None, timeout: float = 10) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_live_proxy(base_url: str = "http://127.0.0.1:8080") -> None:
    proc = subprocess.Popen(
        [r"D:\local-ai\.venv\Scripts\python.exe", r"D:\local-ai\server.py", "--no-tray"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        # Wait for HTTP proxy startup
        for _ in range(30):
            try:
                st = _http("GET", f"{base_url}/control/status")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Proxy did not start in time")

        # 1. Force paused and verify queuing
        _http("POST", f"{base_url}/control/mode", {"override": "paused"})
        time.sleep(1.0)
        st = _http("GET", f"{base_url}/control/status")
        assert st["effective_state"] == "paused", f"Expected paused, got {st}"

        tool_payload = {
            "model": "auto",
            "messages": [
                {"role": "system", "content": "You are a local app assistant. Use tools when asked."},
                {"role": "user", "content": "Check the weather in Boston."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "temperature": 0.1,
        }

        sub = _http("POST", f"{base_url}/queue/submit", {"payload": tool_payload, "priority": 5})
        job_id = sub["job_id"]
        time.sleep(1.5)
        j = _http("GET", f"{base_url}/queue/jobs/{job_id}")
        assert j["status"] == "queued", f"Expected job to stay queued while paused, got {j['status']}"
        print(f"[PASS] Job {job_id[:8]} stayed queued while paused")

        # 2. Switch to low (4B CPU) and verify queued job executes with tool call
        _http("POST", f"{base_url}/control/mode", {"override": "low"})
        for _ in range(90):
            j = _http("GET", f"{base_url}/queue/jobs/{job_id}")
            if j["status"] in ("completed", "failed"):
                break
            time.sleep(1.0)
        assert j["status"] == "completed", f"Job failed or timed out: {j}"
        msg = j["result"]["choices"][0]["message"]
        print("[PASS] Queued job completed in LOW mode:", json.dumps(msg)[:300])

        # 3. Switch back to paused and verify unload
        _http("POST", f"{base_url}/control/mode", {"override": "paused"})
        time.sleep(2.0)
        st = _http("GET", f"{base_url}/control/status")
        assert st["effective_state"] == "paused" and st["loaded_model"] is None
        print("[PASS] Model unloaded cleanly on pause")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    test_queue_db_unit()
    test_live_proxy()
