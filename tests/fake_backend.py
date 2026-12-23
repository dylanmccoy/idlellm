"""Configurable fake HTTP backend simulating llama-server on an ephemeral port."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from aiohttp import ContentTypeError, web


@dataclass
class RecordedRequest:
    method: str
    path: str
    payload: dict[str, Any] | None
    headers: dict[str, str]
    started_at: float
    finished_at: float | None = None
    aborted: bool = False


@dataclass
class FakeBackendConfig:
    health_status: int = 200
    cold_load_delay: float = 0.0
    response_delay: float = 0.0
    http_error_status: int | None = None
    http_error_body: str = "simulated backend error"
    stream_chunks: list[str] = field(default_factory=lambda: ["hello", " ", "world"])
    stream_chunk_delay: float = 0.01
    stream_drop_after_chunks: int | None = None
    stream_stall_after_chunks: int | None = None
    stream_final_timings: dict[str, Any] | None = None
    completion_text: str = "ok"
    completion_usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    )


class FakeLlamaBackend:
    """In-process aiohttp server mimicking llama-server endpoints."""

    def __init__(self, config: FakeBackendConfig | None = None) -> None:
        self.config = config or FakeBackendConfig()
        self.requests: list[RecordedRequest] = []
        self.active_requests = 0
        self.max_concurrent_requests = 0
        self.request_started_event = asyncio.Event()
        self.on_request_started: Callable[[RecordedRequest], Awaitable[None]] | None = None
        self.health_checks = 0
        self._start_time = 0.0
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.host = "127.0.0.1"
        self.port = 0
        self.response_queue: asyncio.Queue[FakeBackendConfig] = asyncio.Queue()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def reset_stats(self) -> None:
        self.requests.clear()
        self.active_requests = 0
        self.max_concurrent_requests = 0
        self.health_checks = 0
        self.request_started_event.clear()

    def enqueue_response(self, cfg: FakeBackendConfig) -> None:
        self.response_queue.put_nowait(cfg)

    def _next_config(self) -> FakeBackendConfig:
        if not self.response_queue.empty():
            return self.response_queue.get_nowait()
        return self.config

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/models", self._handle_models)
        app.router.add_post("/models/load", self._handle_models_noop)
        app.router.add_post("/models/unload", self._handle_models_noop)
        app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
        return app

    async def start(self) -> None:
        self._start_time = time.monotonic()
        app = self.build_app()
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, 0)
        await self._site.start()
        sockets = self._site._server.sockets  # type: ignore[union-attr]
        self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _handle_health(self, request: web.Request) -> web.Response:
        self.health_checks += 1
        elapsed = time.monotonic() - self._start_time
        if elapsed < self.config.cold_load_delay:
            return web.json_response({"status": "loading"}, status=503)
        if self.config.health_status != 200:
            return web.json_response({"status": "error"}, status=self.config.health_status)
        return web.json_response({"status": "ok"})

    async def _handle_models(self, request: web.Request) -> web.Response:
        return web.json_response({"data": []})

    async def _handle_models_noop(self, request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ContentTypeError, UnicodeDecodeError):
            payload = None
        self.requests.append(
            RecordedRequest(
                method=request.method,
                path=request.path,
                payload=payload,
                headers=dict(request.headers),
                started_at=time.monotonic(),
                finished_at=time.monotonic(),
            )
        )
        return web.json_response({"status": "ok"})

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        cfg = self._next_config()
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ContentTypeError, UnicodeDecodeError):
            payload = None

        rec = RecordedRequest(
            method=request.method,
            path=request.path,
            payload=payload,
            headers=dict(request.headers),
            started_at=time.monotonic(),
        )
        self.requests.append(rec)
        self.active_requests += 1
        self.max_concurrent_requests = max(self.max_concurrent_requests, self.active_requests)
        self.request_started_event.set()
        if self.on_request_started is not None:
            await self.on_request_started(rec)

        try:
            if cfg.http_error_status is not None:
                if cfg.response_delay > 0:
                    await asyncio.sleep(cfg.response_delay)
                return web.Response(status=cfg.http_error_status, text=cfg.http_error_body)

            is_stream = bool(payload and payload.get("stream"))
            if is_stream:
                resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                )
                await resp.prepare(request)
                for idx, chunk_text in enumerate(cfg.stream_chunks):
                    if cfg.stream_drop_after_chunks is not None and idx >= cfg.stream_drop_after_chunks:
                        transport = request.transport
                        if transport is not None:
                            transport.abort()
                        rec.aborted = True
                        raise ConnectionResetError("fake backend dropped stream mid-flight")
                    if cfg.stream_stall_after_chunks is not None and idx >= cfg.stream_stall_after_chunks:
                        await asyncio.sleep(2.0)
                    if cfg.stream_chunk_delay > 0:
                        await asyncio.sleep(cfg.stream_chunk_delay)
                    event = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "model": (payload or {}).get("model", "fake-model"),
                        "choices": [{"index": 0, "delta": {"content": chunk_text}, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                if cfg.stream_final_timings is not None:
                    # llama-server attaches timings to its last chunk even without include_usage.
                    final = {
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "timings": cfg.stream_final_timings,
                    }
                    await resp.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            if cfg.response_delay > 0:
                await asyncio.sleep(cfg.response_delay)
            body = {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": (payload or {}).get("model", "fake-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": cfg.completion_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": dict(cfg.completion_usage),
            }
            return web.json_response(body)
        except asyncio.CancelledError:
            rec.aborted = True
            raise
        finally:
            rec.finished_at = time.monotonic()
            self.active_requests -= 1
