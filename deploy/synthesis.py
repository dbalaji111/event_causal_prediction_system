"""AI analyst synthesis for the terminal, written by an LLM running on your own machine (e.g. the MSI).

Two ways to reach it; set either or both (the worker wins while it is connected):

  worker (recommended)  The MSI runs deploy/synth_worker.py, which connects OUT to this server, takes requests and
                        answers them with its local Ollama. No open port, no tunnel, works on any Wi-Fi.
                            server env:  SYNTH_WORKER_TOKEN=<long random string>
  direct                This server calls the MSI's LLM itself. Needs an address the server can reach (a Cloudflare
                        Tunnel or Tailscale Funnel URL), ideally behind a token.
                            server env:  SYNTH_URL=https://...  SYNTH_MODEL=qwen2.5:7b-instruct
                                         SYNTH_API=ollama|openai  SYNTH_TOKEN=<sent as Bearer, optional>

Other settings: SYNTH_TIMEOUT (seconds to wait for the first words, default 180), SYNTH_MAX_TOKENS (700),
SYNTH_PER_MINUTE (requests per visitor per minute, default 3).

The browser never sends a prompt: it sends the analysis numbers, the server checks them and writes the prompt, so the
endpoint cannot be used as a free general-purpose chatbot on your machine.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Callable, Dict, Iterator, Optional

import secrets
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from llm_stream import LLMError, ping, stream_chat

SYSTEM = ("You are a commodities (gold/XAU) markets analyst. You write concise analyst notes from the numbers you are "
          "given. Never invent numbers, dates or events that are not in the input. Be direct about uncertainty, thin "
          "data and approximations. Plain prose, no headings, no bullet lists.")
WORKER_SEEN_S = 45          # a worker that has not polled for this long counts as offline
PICKUP_S = 20               # how long a request waits for the worker to take it


class ConeIn(BaseModel):
    median: float = Field(ge=-100, le=1000)
    p5: float = Field(ge=-100, le=1000)
    p95: float = Field(ge=-100, le=1000)
    bimodal: bool = False
    approx: bool = False


class BehaviourIn(BaseModel):
    mode: str = Field(max_length=40)
    over: float = Field(ge=0, le=1)
    under: float = Field(ge=0, le=1)
    agree: float = Field(ge=0, le=1)


class SynthIn(BaseModel):
    headline: str = Field(min_length=5, max_length=1000)
    event_type: Optional[str] = Field(default=None, max_length=80)
    severity: Optional[str] = Field(default=None, max_length=40)
    n_analogues: int = Field(ge=0, le=1000)
    analogue_types: Dict[str, int] = {}
    outcome_counts: Dict[str, int] = {}
    behaviour: Optional[BehaviourIn] = None
    cone: Dict[str, ConeIn] = {}
    score: Optional[float] = Field(default=None, ge=0, le=100)
    label: Optional[str] = Field(default=None, max_length=40)
    recommendation: Optional[str] = Field(default=None, max_length=400)

    @field_validator("analogue_types", "outcome_counts")
    @classmethod
    def _small_counts(cls, v):
        if len(v) > 20 or any(len(k) > 60 or not 0 <= n <= 1000 for k, n in v.items()):
            raise ValueError("at most 20 entries, names up to 60 characters, counts 0-1000")
        return v

    @field_validator("cone")
    @classmethod
    def _horizons(cls, v):
        if not set(v) <= {"7", "15", "30"}:
            raise ValueError("cone horizons must be 7, 15 or 30")
        return v


class ResultIn(BaseModel):
    """One piece of a worker's answer."""
    text: str = Field(default="", max_length=20000)
    done: bool = False
    error: Optional[str] = Field(default=None, max_length=500)


def build_prompt(b: SynthIn) -> str:
    def pct(x):
        return f"{x:+.1f}%"
    cone = []
    for h in ("7", "15", "30"):
        c = b.cone.get(h)
        cone.append(f"{h}d: no estimate (too few analogues at this horizon)" if c is None else
                    f"{h}d: median {pct(c.median)}, P5 {pct(c.p5)}, P95 {pct(c.p95)}"
                    + (" (bimodal: two distinct scenarios)" if c.bimodal else "")
                    + (" [empirical percentiles, not a full KDE posterior]" if c.approx else ""))
    beh = (f"{b.behaviour.mode}: {b.behaviour.over:.0%} of precedents faded (reversed), {b.behaviour.under:.0%} extended, "
           f"{b.behaviour.agree:.0%} agreed on the sign of the 15-day move" if b.behaviour else "not computed")
    return (
        "Write a 250-350 word analyst note on the retrieval-based analysis of one news event below.\n\n"
        f"BASE EVENT:\n\"{b.headline}\"\nType: {b.event_type or '-'} · Severity: {b.severity or '-'}\n\n"
        f"ANALOGUES: {b.n_analogues} historical headlines retrieved by embedding similarity.\n"
        f"By type: {', '.join(f'{t} ({n})' for t, n in b.analogue_types.items()) or '-'}\n"
        f"Behaviour vs these analogues: {beh}\n\n"
        "15-DAY OUTCOMES of those analogues (historical returns, bucketed):\n"
        + ("\n".join(f"{k}: {n}" for k, n in b.outcome_counts.items()) or "-") + "\n\n"
        "FORECAST CONE (KDE posterior over the analogues, or empirical percentiles where noted):\n"
        + "\n".join(cone) + "\n\n"
        f"COMPOSITE DECISION SCORE: {'-' if b.score is None else round(b.score)}/100 ({b.label or '-'}): "
        f"{b.recommendation or '-'}\n\n"
        "Write one flowing narrative: what the event is, what historical precedent it echoes and whether that history "
        "says fade the first reaction or follow it, the realistic range of outcomes at each horizon and how it changes "
        "over time, and what that implies for how a trader should act. Use only the numbers above.")


class _Job:
    def __init__(self, messages: list):
        self.id = uuid.uuid4().hex
        self.messages = messages
        self.out: "queue.Queue[tuple]" = queue.Queue()
        self.picked = threading.Event()
        self.cancelled = threading.Event()


class Synthesizer:
    def __init__(self, url: Optional[str] = None, api: Optional[str] = None, model: Optional[str] = None,
                 token: Optional[str] = None, worker_token: Optional[str] = None, timeout: Optional[float] = None,
                 max_tokens: Optional[int] = None, per_minute: Optional[int] = None):
        env = os.environ.get
        self.url = url if url is not None else env("SYNTH_URL", "")
        self.api = (api or env("SYNTH_API", "ollama")).lower()
        self.model = model or env("SYNTH_MODEL", "qwen2.5:7b-instruct")
        self.token = token if token is not None else env("SYNTH_TOKEN", "")
        self.worker_token = worker_token if worker_token is not None else env("SYNTH_WORKER_TOKEN", "")
        self.timeout = float(timeout or env("SYNTH_TIMEOUT", "180"))
        self.max_tokens = int(max_tokens or env("SYNTH_MAX_TOKENS", "700"))
        self.per_minute = int(per_minute or env("SYNTH_PER_MINUTE", "3"))
        self.slot = threading.BoundedSemaphore(1)       # one note at a time: one GPU
        self.jobs: "queue.Queue[_Job]" = queue.Queue()
        self.active: Dict[str, _Job] = {}
        self.worker_seen = 0.0
        self.worker_model: Optional[str] = None
        self._busy = False
        self._direct = {"online": None, "checked": 0.0, "error": None}
        self._direct_lock = threading.Lock()
        self._hits: dict = defaultdict(deque)
        self._hits_lock = threading.Lock()

    # ── status ──────────────────────────────────────────────────────────────────────────────────────────────────
    @property
    def enabled(self) -> bool:
        return bool(self.url or self.worker_token)

    def worker_online(self) -> bool:
        return bool(self.worker_token) and time.monotonic() - self.worker_seen < WORKER_SEEN_S

    def _check_direct(self):
        try:
            models = ping(self.url, self.api, self.token or None)
            ok, err = True, (None if not models or self.model in models or self.api != "ollama"
                             else f"model {self.model} is not on that server ({', '.join(models[:5])})")
        except LLMError as e:
            ok, err = False, str(e)
        self._direct.update(online=ok and err is None, error=err, checked=time.monotonic())

    def direct_online(self) -> Optional[bool]:
        """Cached; refreshed in the background so /api/health never waits on the MSI."""
        if not self.url:
            return None
        if time.monotonic() - self._direct["checked"] > 30 and self._direct_lock.acquire(blocking=False):
            def run():
                try:
                    self._check_direct()
                finally:
                    self._direct_lock.release()
            threading.Thread(target=run, daemon=True).start()
        return self._direct["online"]

    def status(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        if self.worker_online():
            return {"enabled": True, "online": True, "mode": "worker", "model": self.worker_model, "busy": self._busy}
        direct = self.direct_online()
        return {"enabled": True, "online": bool(direct), "mode": "direct" if self.url else "worker",
                "model": self.model if self.url else self.worker_model, "busy": self._busy,
                "checking": direct is None and bool(self.url),
                "detail": self._direct["error"] if self.url else "the MSI worker is not connected"}

    # ── running a note ──────────────────────────────────────────────────────────────────────────────────────────
    def _allow(self, ip: str) -> bool:
        now = time.monotonic()
        with self._hits_lock:
            q = self._hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True

    def _start_direct(self, messages: list, out: "queue.Queue[tuple]", stop: threading.Event):
        """Streams from the LLM in a thread into `out`, the same queue shape the worker fills."""
        def work():
            gen = stream_chat(self.url, self.model, messages, self.api, self.token or None, self.timeout, self.max_tokens)
            try:
                for piece in gen:
                    if stop.is_set():
                        return
                    out.put(("text", piece))
                out.put(("done", None))
            except LLMError as e:
                out.put(("error", str(e)))
            finally:
                gen.close()                      # closes the connection, so the LLM stops generating
        threading.Thread(target=work, daemon=True, name="synth-direct").start()

    def run(self, body: SynthIn, stop: Optional[threading.Event] = None) -> Iterator[str]:
        """Server-sent events: start, meta, text (many), then done or error. A comment line every 2 s keeps the
        connection open through proxies while the model loads. Setting `stop` (the visitor left) ends it within 2 s
        and tells the worker to stop."""
        stop = stop or threading.Event()

        def ev(**kw):
            return f"data: {json.dumps(kw)}\n\n"
        keep_alive = ": keep-alive\n\n"

        yield ev(type="start")
        t0 = time.monotonic()
        while not self.slot.acquire(timeout=2):
            if stop.is_set():
                return
            if time.monotonic() - t0 > 60:
                yield ev(type="error", code="busy", message="The AI is busy writing another note. Try again in a minute.")
                return
            yield keep_alive
        self._busy, job, n = True, None, 0
        try:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(body)}]
            if self.worker_online():
                job = _Job(messages)
                self.active[job.id] = job
                self.jobs.put(job)
                out = job.out
                yield ev(type="meta", mode="worker", model=self.worker_model)
            elif self.url:
                out = queue.Queue()
                self._start_direct(messages, out, stop)
                yield ev(type="meta", mode="direct", model=self.model)
            else:
                yield ev(type="error", code="offline", message="The MSI is offline (its worker is not connected).")
                return
            start = time.monotonic()
            last = start
            while not stop.is_set():
                now = time.monotonic()
                if job and not job.picked.is_set() and now - start > PICKUP_S:
                    raise LLMError("the MSI did not pick up the request (is synth_worker.py running?)")
                try:
                    kind, value = out.get(timeout=2)
                except queue.Empty:
                    if now - last > (self.timeout if not n else 90):
                        raise LLMError("the model stopped answering") from None
                    yield keep_alive
                    continue
                last = time.monotonic()
                if kind == "text":
                    n += len(value)
                    yield ev(type="text", text=value)
                elif kind == "error":
                    raise LLMError(value)
                else:
                    yield (ev(type="done", elapsed_ms=int((time.monotonic() - t0) * 1000)) if n else
                           ev(type="error", code="empty", message="The model returned an empty answer."))
                    return
        except LLMError as e:
            yield ev(type="error", code="llm", message=f"The AI could not answer: {e}")
        finally:
            stop.set()
            if job:
                job.cancelled.set()
                self.active.pop(job.id, None)
            self._busy = False
            self.slot.release()

    # ── routes ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _worker_auth(self, request: Request):
        if not self.worker_token:
            raise HTTPException(503, "Worker mode is off: set SYNTH_WORKER_TOKEN on the server.")
        auth = request.headers.get("authorization", "")
        if not (auth.lower().startswith("bearer ") and secrets.compare_digest(auth[7:], self.worker_token)):
            raise HTTPException(401, "Wrong worker token.", headers={"WWW-Authenticate": "Bearer"})

    def register(self, app: FastAPI, client_ip: Callable[[Request], str] = lambda r: r.client.host if r.client else "?"):
        @app.get("/api/synthesis/status")
        def synth_status():
            return self.status()

        @app.post("/api/synthesis")
        async def synthesis(body: SynthIn, request: Request):
            if not self.enabled:
                raise HTTPException(503, "AI synthesis is not set up on this server.")
            if not self._allow(client_ip(request)):
                raise HTTPException(429, "Too many AI notes from your address. Try again in a minute.",
                                    headers={"Retry-After": "60"})
            stop = threading.Event()
            events = self.run(body, stop)

            async def stream():
                try:
                    while True:
                        item = await run_in_threadpool(next, events, None)
                        if item is None:
                            return
                        yield item
                        if await request.is_disconnected():
                            return
                finally:
                    stop.set()                   # the visitor left (or the stream ended): free the AI
            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                              "Content-Encoding": "identity"})

        @app.get("/api/synth/worker/next")
        def worker_next(request: Request, model: str = "", wait: float = 25):
            self._worker_auth(request)
            self.worker_seen = time.monotonic()
            self.worker_model = model[:80] or self.worker_model
            deadline = time.monotonic() + max(1.0, min(wait, 30.0))
            while (left := deadline - time.monotonic()) > 0:
                try:
                    job = self.jobs.get(timeout=left)
                except queue.Empty:
                    break
                if job.cancelled.is_set():
                    continue
                job.picked.set()
                self.worker_seen = time.monotonic()
                return {"id": job.id, "messages": job.messages, "max_tokens": self.max_tokens}
            self.worker_seen = time.monotonic()
            return Response(status_code=204)

        @app.post("/api/synth/worker/result/{job_id}")
        def worker_result(job_id: str, body: ResultIn, request: Request):
            self._worker_auth(request)
            self.worker_seen = time.monotonic()
            job = self.active.get(job_id)
            if job is None or job.cancelled.is_set():
                raise HTTPException(410, "This request was cancelled (the visitor left).")
            if body.text:
                job.out.put(("text", body.text))
            if body.error:
                job.out.put(("error", body.error))
            elif body.done:
                job.out.put(("done", None))
            return {"ok": True}
