"""AI analyst synthesis for the terminal, written by an LLM running on your own machine (e.g. the MSI).

Two ways to reach it; set either or both (the worker wins while it is connected):

  worker (recommended)  The MSI runs deploy/synth_worker.py, which connects OUT to this server, takes requests and
                        answers them with its local Ollama. No open port, no tunnel, works on any Wi-Fi.
                            server env:  SYNTH_WORKER_TOKEN=<long random string>
  direct                This server calls the MSI's LLM itself. Needs an address the server can reach (a Cloudflare
                        Tunnel or Tailscale Funnel URL), ideally behind a token.
                            server env:  SYNTH_URL=https://...  SYNTH_MODEL=qwen2.5:7b-instruct
                                         SYNTH_NOTE_MODEL / SYNTH_CHAT_MODEL: a different model per task (optional)
                                         SYNTH_API=ollama|openai  SYNTH_TOKEN=<sent as Bearer, optional>

Other settings: SYNTH_TIMEOUT (seconds to wait for the first words, default 180), SYNTH_MAX_TOKENS (700),
SYNTH_PER_MINUTE (notes per visitor per minute, default 3), SYNTH_NUM_CTX (Ollama context window, default 8192).

Note (POST /api/synthesis): the browser sends the analysis numbers, the server checks them and writes the prompt.

Chat (POST /api/chat): questions about the results on screen. The page sends the conversation and the results JSON
(capped in size); the server adds the instructions and a field guide (synth_prompt.CHAT_SYSTEM). SYNTH_CHAT_PER_MINUTE
(default 8) limits each visitor; SYNTH_CHAT=0 turns chat off.

Fine-tuning data: every chat answer carries a signature; POST /api/chat/feedback stores a rating and optional corrected
answer for it in DATA_DIR/chat_feedback.jsonl (signed answers only, so the file cannot be filled with made-up
conversations). GET /api/chat/dataset?kind=sft|dpo|raw (Bearer SYNTH_ADMIN_TOKEN, else SYNTH_WORKER_TOKEN) downloads it
in the format finetune_chat.py trains on. Review it before training: corrections are whatever visitors typed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

import secrets
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

import synth_prompt
from llm_stream import LLMError, ping, stream_chat
from synth_prompt import SYSTEM

WORKER_SEEN_S = 45          # a worker that has not polled for this long counts as offline
PICKUP_S = 20               # how long a request waits for the worker to take it
CONTEXT_MAX = 24000         # characters of results JSON a chat may send (about 6k tokens)
FEEDBACK_MAX_BYTES = 50_000_000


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


class ChatMsg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


def _context_ok(v: dict) -> dict:
    if len(json.dumps(v, separators=(",", ":"), ensure_ascii=False)) > CONTEXT_MAX:
        raise ValueError(f"the results JSON is larger than {CONTEXT_MAX} characters")
    return v


class ChatIn(BaseModel):
    messages: List[ChatMsg] = Field(min_length=1, max_length=20)
    context: Dict[str, Any] = {}

    @field_validator("messages")
    @classmethod
    def _ends_with_question(cls, v):
        if v[-1].role != "user":
            raise ValueError("the last message must be the user's question")
        if sum(len(m.content) for m in v) > 16000:
            raise ValueError("the conversation is too long: start a new chat")
        return v

    _ctx = field_validator("context")(classmethod(lambda cls, v: _context_ok(v)))


class FeedbackIn(BaseModel):
    messages: List[ChatMsg] = Field(min_length=1, max_length=20)
    context: Dict[str, Any] = {}
    answer: str = Field(min_length=1, max_length=12000)
    sig: str = Field(min_length=10, max_length=128)
    rating: Literal["up", "down"]
    correction: Optional[str] = Field(default=None, max_length=6000)
    note: Optional[str] = Field(default=None, max_length=500)
    model: Optional[str] = Field(default=None, max_length=80)

    _ctx = field_validator("context")(classmethod(lambda cls, v: _context_ok(v)))


def build_prompt(b: SynthIn) -> str:
    return synth_prompt.build_prompt(b.model_dump())


class _Job:
    def __init__(self, messages: list, max_tokens: int = 700, num_ctx: Optional[int] = None, task: str = "note"):
        self.id = uuid.uuid4().hex
        self.task = task
        self.messages = messages
        self.max_tokens, self.num_ctx = max_tokens, num_ctx
        self.out: "queue.Queue[tuple]" = queue.Queue()
        self.picked = threading.Event()
        self.cancelled = threading.Event()


class Synthesizer:
    def __init__(self, url: Optional[str] = None, api: Optional[str] = None, model: Optional[str] = None,
                 token: Optional[str] = None, worker_token: Optional[str] = None, timeout: Optional[float] = None,
                 max_tokens: Optional[int] = None, per_minute: Optional[int] = None,
                 chat_per_minute: Optional[int] = None, data_dir: Optional[Path] = None,
                 admin_token: Optional[str] = None):
        env = os.environ.get
        self.url = url if url is not None else env("SYNTH_URL", "")
        self.api = (api or env("SYNTH_API", "ollama")).lower()
        self.model = model or env("SYNTH_MODEL", "qwen2.5:7b-instruct")
        # one model per task (direct mode); the worker sends its own choice with every poll
        self.task_models = {"note": env("SYNTH_NOTE_MODEL", "") or self.model, "chat": env("SYNTH_CHAT_MODEL", "") or self.model}
        self.token = token if token is not None else env("SYNTH_TOKEN", "")
        self.worker_token = worker_token if worker_token is not None else env("SYNTH_WORKER_TOKEN", "")
        self.timeout = float(timeout or env("SYNTH_TIMEOUT", "180"))
        self.max_tokens = int(max_tokens or env("SYNTH_MAX_TOKENS", "700"))
        self.per_minute = int(per_minute or env("SYNTH_PER_MINUTE", "3"))
        self.chat_per_minute = int(chat_per_minute or env("SYNTH_CHAT_PER_MINUTE", "8"))
        self.chat_on = env("SYNTH_CHAT", "1").lower() not in ("0", "false", "no", "off")
        self.num_ctx = int(env("SYNTH_NUM_CTX", "8192"))
        self.admin_token = admin_token if admin_token is not None else (env("SYNTH_ADMIN_TOKEN", "") or self.worker_token)
        self.secret = (env("SYNTH_FEEDBACK_SECRET", "") or self.worker_token or secrets.token_hex(32)).encode()
        self.data_dir = Path(data_dir or env("DATA_DIR") or Path(__file__).resolve().parent / "runtime")
        self._feedback_lock = threading.Lock()
        self.slot = threading.BoundedSemaphore(1)       # one note at a time: one GPU
        self.jobs: "queue.Queue[_Job]" = queue.Queue()
        self.active: Dict[str, _Job] = {}
        self.worker_seen = 0.0
        self.worker_model: Optional[str] = None
        self.worker_task_models: Dict[str, str] = {}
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
            missing = [m for m in dict.fromkeys(self.task_models.values()) if models and m not in models]
            ok, err = True, (None if not missing or self.api != "ollama"
                             else f"model {', '.join(missing)} is not on that server ({', '.join(models[:5])})")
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
            return {"enabled": True, "online": True, "mode": "worker", "model": self.worker_model, "busy": self._busy,
                    "chat": self.chat_on, "models": self.models_for()}
        direct = self.direct_online()
        return {"enabled": True, "online": bool(direct), "mode": "direct" if self.url else "worker",
                "model": self.model if self.url else self.worker_model, "busy": self._busy,
                "checking": direct is None and bool(self.url), "chat": self.chat_on, "models": self.models_for(),
                "detail": self._direct["error"] if self.url else "the MSI worker is not connected"}

    def models_for(self, task: Optional[str] = None):
        """The model that writes each task: the worker's choice while it is connected, else the server's settings."""
        if self.worker_online():
            m = {t: self.worker_task_models.get(t) or self.worker_model for t in ("note", "chat")}
        elif self.url:
            m = dict(self.task_models)
        else:
            m = {"note": None, "chat": None}
        return m[task] if task else m

    # ── running a note ──────────────────────────────────────────────────────────────────────────────────────────
    def _allow(self, ip: str, kind: str = "note") -> bool:
        limit = {"note": self.per_minute, "chat": self.chat_per_minute, "feedback": 30}[kind]
        now = time.monotonic()
        with self._hits_lock:
            q = self._hits[(kind, ip)]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def sign(self, messages: list, context: dict, answer: str) -> str:
        blob = json.dumps({"m": messages, "c": context, "a": answer}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hmac.new(self.secret, blob.encode("utf-8"), hashlib.sha256).hexdigest()

    def _start_direct(self, messages: list, out: "queue.Queue[tuple]", stop: threading.Event, max_tokens: int,
                      model: str):
        """Streams from the LLM in a thread into `out`, the same queue shape the worker fills."""
        def work():
            gen = stream_chat(self.url, model, messages, self.api, self.token or None, self.timeout, max_tokens,
                              num_ctx=self.num_ctx)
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
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(body)}]
        return self.stream_messages(messages, stop, self.max_tokens, task="note")

    def run_chat(self, body: ChatIn, stop: Optional[threading.Event] = None) -> Iterator[str]:
        history = [m.model_dump() for m in body.messages][-12:]
        messages = synth_prompt.chat_messages(history, body.context)
        return self.stream_messages(messages, stop, min(self.max_tokens, 600),
                                    sign=lambda answer: self.sign(history, body.context, answer), task="chat")

    def stream_messages(self, messages: list, stop: Optional[threading.Event] = None, max_tokens: int = 700,
                        sign: Optional[Callable[[str], str]] = None, task: str = "note") -> Iterator[str]:
        """Server-sent events: start, meta, text (many), then done or error. A comment line every 2 s keeps the
        connection open through proxies while the model loads. Setting `stop` (the visitor left) ends it within 2 s
        and tells the worker to stop. With `sign`, the done event carries a signature of the answer (for feedback)."""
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
        self._busy, job, n, answer = True, None, 0, []
        try:
            if self.worker_online():
                job = _Job(messages, max_tokens, self.num_ctx, task)
                self.active[job.id] = job
                self.jobs.put(job)
                out = job.out
                yield ev(type="meta", mode="worker", model=self.models_for(task))
            elif self.url:
                out = queue.Queue()
                self._start_direct(messages, out, stop, max_tokens, self.task_models[task])
                yield ev(type="meta", mode="direct", model=self.task_models[task])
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
                    answer.append(value)
                    yield ev(type="text", text=value)
                elif kind == "error":
                    raise LLMError(value)
                else:
                    extra = {"sig": sign("".join(answer))} if sign and n else {}
                    yield (ev(type="done", elapsed_ms=int((time.monotonic() - t0) * 1000), **extra) if n else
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

        def sse(events, stop: threading.Event, request: Request):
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

        def gate(request: Request, kind: str):
            if not self.enabled:
                raise HTTPException(503, "AI synthesis is not set up on this server.")
            if kind == "chat" and not self.chat_on:
                raise HTTPException(503, "Chat is switched off on this server.")
            if not self._allow(client_ip(request), kind):
                raise HTTPException(429, f"Too many {'questions' if kind == 'chat' else 'requests'} from your address. "
                                         "Try again in a minute.", headers={"Retry-After": "60"})

        @app.post("/api/synthesis")
        async def synthesis(body: SynthIn, request: Request):
            gate(request, "note")
            stop = threading.Event()
            return sse(self.run(body, stop), stop, request)

        @app.post("/api/chat")
        async def chat(body: ChatIn, request: Request):
            gate(request, "chat")
            stop = threading.Event()
            return sse(self.run_chat(body, stop), stop, request)

        @app.post("/api/chat/feedback")
        def chat_feedback(body: FeedbackIn, request: Request):
            gate(request, "feedback")
            history = [m.model_dump() for m in body.messages][-12:]
            if not hmac.compare_digest(body.sig, self.sign(history, body.context, body.answer)):
                raise HTTPException(403, "This answer was not produced by this server (or it was edited).")
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rating": body.rating,
                   "model": body.model, "messages": history, "context": body.context, "answer": body.answer,
                   "correction": (body.correction or "").strip() or None, "note": (body.note or "").strip() or None,
                   "sig": body.sig}
            path = self.data_dir / "chat_feedback.jsonl"
            with self._feedback_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.stat().st_size > FEEDBACK_MAX_BYTES:
                    raise HTTPException(507, "The feedback file is full. Download and clear it first.")
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return {"ok": True, "saved": "correction" if row["correction"] else body.rating}

        @app.get("/api/chat/dataset")
        def chat_dataset(request: Request, kind: Literal["sft", "dpo", "raw"] = "sft"):
            auth = request.headers.get("authorization", "")
            if not self.admin_token or not (auth.lower().startswith("bearer ")
                                            and secrets.compare_digest(auth[7:], self.admin_token)):
                raise HTTPException(401, "Needs Authorization: Bearer <SYNTH_ADMIN_TOKEN or SYNTH_WORKER_TOKEN>.")
            return PlainTextResponse(feedback_dataset(self.data_dir / "chat_feedback.jsonl", kind),
                                     media_type="application/x-ndjson",
                                     headers={"Content-Disposition": f'attachment; filename="chat_{kind}.jsonl"'})

        @app.get("/api/synth/worker/next")
        def worker_next(request: Request, model: str = "", note_model: str = "", chat_model: str = "", wait: float = 25):
            self._worker_auth(request)
            self.worker_seen = time.monotonic()
            self.worker_model = model[:80] or self.worker_model
            self.worker_task_models = {t: m[:80] for t, m in (("note", note_model), ("chat", chat_model)) if m}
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
                return {"id": job.id, "messages": job.messages, "max_tokens": job.max_tokens, "num_ctx": job.num_ctx,
                        "task": job.task}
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


def feedback_dataset(path: Path, kind: str = "sft") -> str:
    """sft: one chat per line ({"messages": [...]}) ending with the corrected answer, or the original one if it was
    rated up. dpo: {"prompt": [...], "chosen": correction, "rejected": original} for corrected answers.
    raw: the stored rows. Later feedback on the same answer replaces earlier feedback."""
    if not path.exists():
        return ""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        rows[r.get("sig")] = r
    out = []
    for r in rows.values():
        if kind == "raw":
            out.append(r)
            continue
        msgs = synth_prompt.chat_messages(r["messages"], r.get("context") or {})
        if kind == "sft" and (r.get("correction") or r.get("rating") == "up"):
            out.append({"messages": msgs + [{"role": "assistant", "content": r.get("correction") or r["answer"]}]})
        elif kind == "dpo" and r.get("correction"):
            out.append({"prompt": msgs, "chosen": r["correction"], "rejected": r["answer"]})
    return "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
